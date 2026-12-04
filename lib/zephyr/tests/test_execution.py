# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the actor-based execution engine (ZephyrContext)."""

import json
import logging
import os
import re
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import cloudpickle
import pytest
import zephyr.coordinator as coordinator_module
from fray.actor import ActorContext
from fray.local_backend import LocalClient
from fray.types import ActorConfig, EnvironmentConfig, JobTags, ResourceConfig, create_environment
from rigging.filesystem.storage_path import StoragePath
from zephyr import counters
from zephyr import worker as worker_module
from zephyr.context import (
    _NON_RETRYABLE_ERRORS,
    MAX_IRIS_WORKER_REPLICAS,
    ZephyrContext,
    _distributed_worker_limit,
)
from zephyr.coordinator import (
    MAX_SHARD_FAILURES,
    MAX_SHARD_INFRA_FAILURES,
    ZEPHYR_PROGRESS_TIME_METRIC,
    CoordinatorUnreachable,
    PullStatus,
    WorkerState,
    ZephyrCoordinator,
    ZephyrExecutionResult,
    _execution_result_path,
    _read_coordinator_result,
)
from zephyr.dataset import Dataset
from zephyr.plan import compute_plan
from zephyr.shuffle import ListShard
from zephyr.stage_io import (
    PickleDiskChunk,
    ShardTask,
    TaskResult,
    ZephyrWorkerError,
    _ensure_picklable_exception,
)
from zephyr.stats import ZEPHYR_STAGE_BYTES_PROCESSED_KEY, ZEPHYR_STAGE_ITEM_COUNT_KEY
from zephyr.testing.coordinator import (
    TEST_EXECUTION_ID,
    TEST_TASK_COST,
    TEST_WORKER_AVAILABLE,
    make_test_coordinator,
    start_test_stage,
)
from zephyr.worker import ZephyrWorker
from zephyr.worker_context import CounterEntry, CounterKey, CounterSnapshot, zephyr_worker_ctx


class _UnpicklableError(Exception):
    """Mimics rigging's old TransferBudgetExceeded: __init__ args don't match self.args."""

    def __init__(self, a, b, c):
        self.a, self.b, self.c = a, b, c
        super().__init__(f"boom {a}/{b}/{c}")  # self.args = (message,) -> revive needs 3 args


@pytest.mark.parametrize("pool", ["dedicated", "shared"])
@pytest.mark.parametrize(
    ("name", "prefix"),
    [
        (None, ""),
        ("", ""),
        (" /?! ", ""),
        (" RLVR/IfEval__Review! ", "rlvr-ifeval-review-"),
        ("a" * 63 + " /tail", "a" * 63 + "-"),
        ("b" * 80, "b" * 64 + "-"),
    ],
)
def test_execute_names_execution_id(local_client, tmp_path, pool, name, prefix):
    context = ZephyrContext(client=local_client, max_workers=1, chunk_storage_prefix=str(tmp_path))
    if pool == "shared":
        context.start()
    try:
        result = context.execute(Dataset.from_list([1]).map(lambda x: x + 1), name=name)
        assert result.results == [2]
        assert re.fullmatch(prefix + r"\d{8}-\d{6}-[0-9a-f]{8}", result.execution_id)
    finally:
        context.shutdown()


def test_ensure_picklable_exception_passes_through_picklable():
    err = ValueError("plain and picklable")
    assert _ensure_picklable_exception(err) is err


def test_ensure_picklable_exception_wraps_unrevivable_and_preserves_message():
    err = _UnpicklableError(1, 2, 3)
    err.add_note("--- subprocess traceback ---\nsomewhere")
    with pytest.raises(TypeError):
        cloudpickle.loads(cloudpickle.dumps(err))  # confirms the hazard

    safe = _ensure_picklable_exception(err)
    revived = cloudpickle.loads(cloudpickle.dumps(safe))  # must not raise
    assert isinstance(revived, ZephyrWorkerError)
    assert isinstance(revived, _NON_RETRYABLE_ERRORS)  # un-revivable -> fail fast, never retry
    assert "_UnpicklableError" in str(revived) and "boom 1/2/3" in str(revived)
    assert any("subprocess traceback" in n for n in revived.__notes__)


def test_persisted_result_streams_before_serialization_finishes(coordinator, tmp_path, monkeypatch):
    path = tmp_path / "results" / "panel.pkl"
    written_bytes = 0
    original_open = StoragePath.open

    @contextmanager
    def recording_open(storage_path, mode="rb", **kwargs):
        with original_open(storage_path, mode, **kwargs) as stream:

            class RecordingStream:
                def write(self, data):
                    nonlocal written_bytes
                    written_bytes += len(data)
                    return stream.write(data)

            yield RecordingStream()

    class CheckEarlierWrites:
        def __reduce__(self):
            # A whole-result dumps() cannot write the first item before reaching this one.
            assert written_bytes > 0
            return (str, ("serialized",))

    monkeypatch.setattr(StoragePath, "open", recording_open)
    binary = b"x" * 1024**2
    result = ZephyrExecutionResult(
        results=[binary, CheckEarlierWrites()],
        counters={"rows": 2},
        execution_id="archive-panel",
    )

    coordinator._persist_result(str(path), result)
    recovered = cloudpickle.loads(path.read_bytes())

    assert recovered.results == [binary, "serialized"]
    assert recovered.counters == {"rows": 2}


def test_simple_map(zephyr_ctx):
    """Map pipeline produces correct results."""
    ds = Dataset.from_list([1, 2, 3]).map(lambda x: x * 2)
    results = zephyr_ctx.execute(ds).results
    assert sorted(results) == [2, 4, 6]


def test_filter(zephyr_ctx):
    """Filter pipeline produces correct results."""
    ds = Dataset.from_list([1, 2, 3, 4, 5]).filter(lambda x: x > 3)
    results = zephyr_ctx.execute(ds).results
    assert sorted(results) == [4, 5]


def test_propagates_user_counters(zephyr_ctx):
    """User counters from shards are visible in the execution result."""

    def increment_per_item(x: int) -> int:
        counters.pipeline.update_counter("docs", 1)
        counters.pipeline.update_counter("doubled_sum", x * 2)
        return x

    ds = Dataset.from_list([1, 2, 3, 4, 5]).map(increment_per_item)
    outcome = zephyr_ctx.execute(ds)

    assert sorted(outcome.results) == [1, 2, 3, 4, 5]
    assert outcome.counters["docs"] == 5
    assert outcome.counters["doubled_sum"] == 30


def test_exception_preserves_user_frame(zephyr_ctx):
    """Exceptions raised inside a shard surface with the original frame info.

    The worker's ``report_error`` ships a formatted traceback string up to
    the coordinator, which wraps it in ``ZephyrWorkerError``. Verify either
    the user function name or the exception text survives that round-trip
    so failures are debuggable.
    """

    def buggy_index_lookup(x: int) -> int:
        # Recognizable user-frame source line. The parent should surface the
        # function name and the offending statement, not just bare ``IndexError``.
        empty: tuple = ()
        return empty[x]

    ds = Dataset.from_list([0]).map(buggy_index_lookup)

    with pytest.raises(ZephyrWorkerError) as exc_info:
        zephyr_ctx.execute(ds)

    chained = str(exc_info.value) + "".join(getattr(exc_info.value, "__notes__", []))
    cur: BaseException | None = exc_info.value
    while cur is not None:
        chained += str(cur) + "".join(getattr(cur, "__notes__", []))
        cur = cur.__cause__ or cur.__context__

    assert (
        "buggy_index_lookup" in chained or "tuple index out of range" in chained
    ), f"user-frame traceback was not preserved through report_error; got: {chained!r}"


def test_shared_data(local_client, tmp_path):
    """Workers can access shared data via zephyr_worker_ctx().

    Shared data is serialized to disk by put() and loaded lazily by workers.
    """

    def use_shared(x):
        multiplier = zephyr_worker_ctx().get_shared("multiplier")
        return x * multiplier

    zctx = ZephyrContext(
        client=local_client,
        max_workers=1,
        resources=ResourceConfig(cpu=1, ram="512m"),
        chunk_storage_prefix=str(tmp_path / "chunks"),
        name=f"test-execution-{uuid.uuid4().hex[:8]}",
    )
    zctx.put("multiplier", 10)
    ds = Dataset.from_list([1, 2, 3]).map(use_shared)
    results = zctx.execute(ds).results
    assert sorted(results) == [10, 20, 30]
    zctx.shutdown()


def test_multi_stage(zephyr_ctx):
    """Multi-stage pipeline (map + filter) works."""
    ds = Dataset.from_list([1, 2, 3, 4, 5]).map(lambda x: x * 2).filter(lambda x: x > 5)
    results = zephyr_ctx.execute(ds).results
    assert sorted(results) == [6, 8, 10]


def test_context_manager(local_client):
    """A plain context uses a dedicated pool."""
    zctx = ZephyrContext(
        client=local_client,
        max_workers=1,
        resources=ResourceConfig(cpu=1, ram="512m"),
        name=f"test-execution-{uuid.uuid4().hex[:8]}",
    )
    ds = Dataset.from_list([1, 2, 3]).map(lambda x: x + 1)
    results = zctx.execute(ds).results
    assert sorted(results) == [2, 3, 4]


def test_context_manager_reuses_one_pool(local_client, tmp_path):
    """An entered context keeps one pool until exit."""
    chunk_prefix = str(tmp_path / "chunks")
    ctx = ZephyrContext(
        client=local_client,
        max_workers=2,
        resources=ResourceConfig(cpu=2, ram="1g"),
        chunk_storage_prefix=chunk_prefix,
        name="test-shared-context",
    )

    with ctx:
        pool = ctx._pool
        first = ctx.execute(Dataset.from_list([1, 2]).map(lambda value: value + 1))
        second = ctx.execute(Dataset.from_list([3, 4]).map(lambda value: value * 2))
        assert sorted(first.results) == [2, 3]
        assert sorted(second.results) == [6, 8]
        assert ctx._pool is pool
        assert not list(Path(chunk_prefix).rglob("*"))

    assert ctx._pool is None


def test_serialized_context_borrows_pool_and_can_put(local_client, tmp_path):
    """A serialized context can set data and execute but cannot stop the pool."""
    ctx = ZephyrContext(
        client=local_client,
        max_workers=1,
        resources=ResourceConfig(cpu=1, ram="512m"),
        chunk_storage_prefix=str(tmp_path / "chunks"),
        name="test-borrowed-context",
    )

    with ctx:
        ctx.put("value", "owner")
        borrowed = cloudpickle.loads(cloudpickle.dumps(ctx))
        borrowed.put("value", "borrower")
        result = borrowed.execute(Dataset.from_list([None]).map(lambda _: zephyr_worker_ctx().get_shared("value")))
        assert result.results == ["borrower"]
        with pytest.raises(RuntimeError, match="borrowed ZephyrContext"):
            borrowed.shutdown()


def test_shared_data_has_independent_thread_views(local_client, tmp_path):
    """Concurrent callers do not overwrite each other's shared data."""
    ctx = ZephyrContext(
        client=local_client,
        max_workers=2,
        resources=ResourceConfig(cpu=2, ram="1g"),
        chunk_storage_prefix=str(tmp_path / "chunks"),
        name="test-thread-shared-data",
    )

    def execute_with_value(value: str) -> list[str]:
        ctx.put("value", value)
        return ctx.execute(
            Dataset.from_list([None]).map(lambda _: zephyr_worker_ctx().get_shared("value")),
            map_task_resources=ResourceConfig(cpu=1, ram="256m"),
        ).results

    with ctx, ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(execute_with_value, ["first", "second"]))

    assert results == [["first"], ["second"]]


def test_shared_execution_resources_must_fit_worker(local_client, tmp_path):
    """Each shared execution can select CPU and memory task costs."""
    ctx = ZephyrContext(
        client=local_client,
        max_workers=1,
        resources=ResourceConfig(cpu=2, ram="1g"),
        chunk_storage_prefix=str(tmp_path / "chunks"),
        name="test-shared-resources",
    )

    with ctx:
        result = ctx.execute(
            Dataset.from_list([1]).map(lambda value: value),
            map_task_resources=ResourceConfig(cpu=1, ram="256m"),
            reduce_task_resources=ResourceConfig(cpu=1, ram="512m"),
        )
        assert result.results == [1]
        with pytest.raises(ValueError):
            ctx.execute(
                Dataset.from_list([1]).map(lambda value: value),
                map_task_resources=ResourceConfig(cpu=3, ram="256m"),
            )
        with pytest.raises(ValueError, match="must match the worker pool"):
            ctx.execute(
                Dataset.from_list([1]).map(lambda value: value),
                map_task_resources=ResourceConfig(cpu=1, ram="256m", image="another-image"),
            )


def test_failed_shared_execution_does_not_stop_another(local_client, tmp_path):
    """One pipeline error does not stop other work in the shared pool."""

    def fail(value: int) -> int:
        raise ValueError(f"bad value {value}")

    ctx = ZephyrContext(
        client=local_client,
        max_workers=2,
        resources=ResourceConfig(cpu=2, ram="1g"),
        chunk_storage_prefix=str(tmp_path / "chunks"),
        name="test-shared-failure-isolation",
    )

    with ctx, ThreadPoolExecutor(max_workers=2) as executor:
        failed = executor.submit(ctx.execute, Dataset.from_list([1]).map(fail))
        succeeded = executor.submit(ctx.execute, Dataset.from_list([2, 3]).map(lambda value: value * 2))
        assert sorted(succeeded.result().results) == [4, 6]
        with pytest.raises(ZephyrWorkerError, match="ValueError"):
            failed.result()


def test_shared_pool_honors_configured_concurrent_pipeline_limit(local_client, tmp_path):
    """A shared pool rejects a pipeline past ``max_concurrent_pipelines``.

    The limit must reach the coordinator through ``_start_pool``. An argument
    bound to the wrong coordinator parameter leaves the default of 16 in place,
    and the second execute below then succeeds instead of raising.
    """
    holding = threading.Event()
    release = threading.Event()

    def hold(value: int) -> int:
        holding.set()
        assert release.wait(timeout=60.0)
        return value

    ctx = ZephyrContext(
        client=local_client,
        max_workers=2,
        resources=ResourceConfig(cpu=2, ram="1g"),
        chunk_storage_prefix=str(tmp_path / "chunks"),
        name="test-shared-pipeline-limit",
        max_concurrent_pipelines=1,
    )

    with ctx, ThreadPoolExecutor(max_workers=1) as executor:
        held = executor.submit(ctx.execute, Dataset.from_list([1]).map(hold))
        try:
            assert holding.wait(timeout=60.0)
            with pytest.raises(RuntimeError, match="max 1"):
                ctx.execute(Dataset.from_list([2]).map(lambda value: value * 2))
        finally:
            release.set()
        assert held.result().results == [1]

        # The finished pipeline released its slot.
        assert ctx.execute(Dataset.from_list([3]).map(lambda value: value * 2)).results == [6]


def test_pull_task_rotates_between_executions(coordinator):
    tasks = [
        ShardTask(
            shard_idx=shard_idx,
            total_shards=2,
            shard=ListShard(refs=[]),
            operations=[],
            stage_name="test",
            cost=TEST_TASK_COST,
        )
        for shard_idx in range(2)
    ]
    start_test_stage(coordinator, tasks, execution_id="run-1")
    start_test_stage(coordinator, tasks, execution_id="run-2")

    execution_order = []
    for _ in range(4):
        status, work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
        assert status == PullStatus.RUN_TASK
        assert work is not None
        execution_order.append(work.execution_id)

    assert execution_order == ["run-1", "run-2", "run-1", "run-2"]


def test_duplicate_execution_id_joins_terminal_execution(coordinator, tmp_path):
    """A repeated execution ID returns the retained terminal result."""
    result_path = _execution_result_path(str(tmp_path / "chunks"), "same-run")
    expected = ZephyrExecutionResult(results=[], counters={}, execution_id="same-run")

    plan = compute_plan(Dataset.from_list([]))
    coordinator.run_pipeline(plan, "same-run", "test", TEST_TASK_COST, TEST_TASK_COST)
    assert _read_coordinator_result(result_path) == expected

    # The repeat carries a non-empty plan. Joining returns the first run's stored
    # result; running it again would wait for workers this coordinator never gets.
    repeat_plan = compute_plan(Dataset.from_list([1, 2, 3]))
    coordinator.run_pipeline(repeat_plan, "same-run", "test", TEST_TASK_COST, TEST_TASK_COST)
    assert _read_coordinator_result(result_path) == expected


def test_write_jsonl(tmp_path, zephyr_ctx):
    """Pipeline writing to jsonl file."""
    output = str(tmp_path / "out-{shard}.jsonl")
    ds = Dataset.from_list([{"a": 1}, {"a": 2}, {"a": 3}]).write_jsonl(output)
    results = zephyr_ctx.execute(ds).results
    assert len(results) == 3
    # Verify all files were written and contain correct data
    all_records = []
    for path_str in results:
        written = Path(path_str)
        assert written.exists()
        lines = written.read_text().strip().split("\n")
        all_records.extend(json.loads(line) for line in lines)
    assert sorted(all_records, key=lambda r: r["a"]) == [{"a": 1}, {"a": 2}, {"a": 3}]


def test_dry_run(zephyr_ctx):
    """Dry run shows plan without executing."""
    ds = Dataset.from_list([1, 2, 3]).map(lambda x: x * 2)
    results = zephyr_ctx.execute(ds, dry_run=True).results
    assert results == []


def test_flat_map(zephyr_ctx):
    """FlatMap pipeline produces correct results."""
    ds = Dataset.from_list([1, 2, 3]).flat_map(lambda x: [x, x * 10])
    results = zephyr_ctx.execute(ds).results
    assert sorted(results) == [1, 2, 3, 10, 20, 30]


def test_empty_dataset(zephyr_ctx):
    """Empty dataset produces empty results."""
    ds = Dataset.from_list([])
    results = zephyr_ctx.execute(ds).results
    assert results == []


def test_chunk_cleanup(local_client, tmp_path):
    """Verify chunks are cleaned up after execution."""
    chunk_prefix = str(tmp_path / "chunks")
    ctx = ZephyrContext(
        client=local_client,
        max_workers=2,
        resources=ResourceConfig(cpu=1, ram="512m"),
        chunk_storage_prefix=chunk_prefix,
        name=f"test-execution-{uuid.uuid4().hex[:8]}",
    )

    ds = Dataset.from_list([1, 2, 3]).map(lambda x: x * 2)
    results = ctx.execute(ds).results

    assert sorted(results) == [2, 4, 6]

    # Verify chunks directory is cleaned up
    if os.path.exists(chunk_prefix):
        # Should be empty or not exist
        files = list(Path(chunk_prefix).rglob("*"))
        assert len(files) == 0, f"Expected cleanup but found: {files}"


def test_status_reports_alive_workers_not_total(coordinator):
    """After heartbeat timeout, get_status workers dict reflects FAILED state,
    and the status log distinguishes alive from total workers.

    Also verifies that re-registering a worker that had an in-flight task
    requeues that task so it is not silently lost.
    """
    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    run = start_test_stage(coordinator, [task])

    # Register 3 workers
    for i in range(3):
        coordinator.register_worker(f"worker-{i}", MagicMock())

    status = coordinator.get_status()
    assert len(status.workers) == 3
    assert all(w["state"] == "active" for w in status.workers.values())

    # worker-0 pulls the task so it becomes in-flight
    status, _work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
    assert status == PullStatus.RUN_TASK

    # Simulate 2 workers dying via heartbeat timeout
    coordinator._last_seen["worker-0"] = 0.0
    coordinator._last_seen["worker-1"] = 0.0
    coordinator.check_heartbeats(timeout=30.0)

    status = coordinator.get_status()
    assert status.workers["worker-0"]["state"] == "failed"
    assert status.workers["worker-1"]["state"] == "failed"
    assert status.workers["worker-2"]["state"] == "active"

    # Total workers in dict is still 3, but only 1 is alive
    alive = sum(1 for w in status.workers.values() if w["state"] == "active")
    assert alive == 1
    assert len(status.workers) == 3

    # worker-2 picks up the requeued task
    status2, _work2 = coordinator.pull_task("worker-2", TEST_WORKER_AVAILABLE)
    assert status2 == PullStatus.RUN_TASK

    # Simulate worker-0 re-registering while worker-2 holds the task in-flight
    # (race between heartbeat requeue and re-registration).
    # Since worker-0 has no in-flight task anymore, this is a no-op for requeueing.
    coordinator.register_worker("worker-0", MagicMock())
    status = coordinator.get_status()
    assert status.workers["worker-0"]["state"] == "active"
    alive = sum(1 for w in status.workers.values() if w["state"] == "active")
    assert alive == 2  # worker-0 active, worker-1 still failed, worker-2 active (has in-flight)

    # Now test the direct re-registration requeue path:
    # worker-2 dies while holding the task, and before heartbeat fires,
    # it re-registers — the in-flight task should be requeued.
    assert 0 in run.in_flight  # worker-2 holds shard 0
    coordinator.register_worker("worker-2", MagicMock())
    assert 0 not in run.in_flight  # in-flight cleared
    assert len(run.task_queue) == 1  # task was requeued


def _make_task(stage_name: str = "test", shard_idx: int = 0) -> ShardTask:
    return ShardTask(
        shard_idx=shard_idx,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        cost=TEST_TASK_COST,
        stage_name=stage_name,
    )


def test_draining_pool_keeps_one_idle_worker_for_last_shard_retry(tmp_path, actor_context):
    coordinator = make_test_coordinator(tmp_path, drain_idle_workers=True)
    try:
        run = start_test_stage(coordinator, [_make_task("tail")], stage_name="tail", is_last_stage=True)

        coordinator.register_worker("worker-0", MagicMock())
        status, _work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
        assert status == PullStatus.RUN_TASK

        coordinator.register_worker("worker-1", MagicMock())
        status, _work = coordinator.pull_task("worker-1", TEST_WORKER_AVAILABLE)
        assert status == PullStatus.NO_WORK_BACKOFF

        coordinator.register_worker("worker-2", MagicMock())
        status, _work = coordinator.pull_task("worker-2", TEST_WORKER_AVAILABLE)
        assert status == PullStatus.SHUTDOWN

        status, _work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
        assert status == PullStatus.NO_WORK_BACKOFF

        coordinator._last_seen["worker-0"] = 0.0
        coordinator.heartbeat("worker-1")
        coordinator.check_heartbeats(timeout=1.0)

        status, retry = coordinator.pull_task("worker-1", TEST_WORKER_AVAILABLE)
        assert status == PullStatus.RUN_TASK
        assert retry is not None
        assert retry.attempt == 1
        coordinator.report_result(
            "worker-1",
            run.execution_id,
            retry.task.shard_idx,
            retry.attempt,
            TaskResult(shard=ListShard(refs=[])),
            CounterSnapshot.empty(),
            run.stage_generation,
        )
        assert run.completed_shards == run.total_shards
        assert coordinator.pull_task("worker-1", TEST_WORKER_AVAILABLE)[0] == PullStatus.SHUTDOWN
    finally:
        coordinator.shutdown()


def test_draining_pool_keeps_workers_before_the_last_stage(tmp_path, actor_context):
    """Draining must not release workers at an intermediate stage boundary.

    The next stage needs them, and re-acquiring workers costs the startup time
    a pool exists to amortize.
    """
    coordinator = make_test_coordinator(tmp_path, drain_idle_workers=True)
    try:
        start_test_stage(coordinator, [_make_task("mid")], stage_name="mid", is_last_stage=False)

        coordinator.register_worker("worker-0", MagicMock())
        assert coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)[0] == PullStatus.RUN_TASK

        coordinator.register_worker("worker-1", MagicMock())
        status, _work = coordinator.pull_task("worker-1", TEST_WORKER_AVAILABLE)
        assert status == PullStatus.NO_WORK_BACKOFF
    finally:
        coordinator.shutdown()


def test_pull_task_backs_off_instead_of_shutting_a_worker_down(coordinator):
    """Without draining, a drained queue never ends a worker.

    A standing pool keeps its workers for the next pipeline, so even the last
    stage returns NO_WORK_BACKOFF rather than SHUTDOWN.
    """
    start_test_stage(coordinator, [_make_task("mid")], stage_name="mid", is_last_stage=True)

    coordinator.register_worker("worker-0", MagicMock())
    status, _work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
    assert status == PullStatus.RUN_TASK  # drain the queue

    coordinator.register_worker("worker-1", MagicMock())
    status, _work = coordinator.pull_task("worker-1", TEST_WORKER_AVAILABLE)
    assert status == PullStatus.NO_WORK_BACKOFF


def test_pull_task_returns_shutdown_on_coordinator_shutdown(coordinator):
    """When the coordinator's shutdown_event is set, all pull_task calls return
    SHUTDOWN regardless of stage state.
    """
    start_test_stage(coordinator, [_make_task("any")], stage_name="any")
    coordinator._shutdown_event.set()

    coordinator.register_worker("worker-0", MagicMock())
    status, _work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
    assert status == PullStatus.SHUTDOWN


def test_log_status_omits_throughput_when_counters_missing(coordinator, caplog):
    """Map-only stages don't populate item/byte counters, so the coordinator's
    status log should drop the ``items=... bytes_processed=...`` segment rather
    than print misleading zeros. Once either counter is recorded, the segment
    reappears."""

    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="map_only",
        cost=TEST_TASK_COST,
    )
    start_test_stage(coordinator, [task], stage_name="map_only")

    # No counters recorded → throughput segment is suppressed.
    with caplog.at_level(logging.INFO, logger="zephyr.coordinator"):
        caplog.clear()
        coordinator._log_status()
    msgs = [r.getMessage() for r in caplog.records if "complete" in r.getMessage()]
    assert msgs, "expected a status line"
    assert all("items=" not in m and "bytes_processed=" not in m for m in msgs), msgs

    # Once a counter snapshot exists, the throughput segment reappears.
    coordinator._worker_counters[("worker-A", TEST_EXECUTION_ID)] = CounterSnapshot(
        counters={CounterKey("map_only", ZEPHYR_STAGE_ITEM_COUNT_KEY): CounterEntry(7)}, generation=1
    )
    with caplog.at_level(logging.INFO, logger="zephyr.coordinator"):
        caplog.clear()
        coordinator._log_status()
    msgs = [r.getMessage() for r in caplog.records if "complete" in r.getMessage()]
    assert msgs and "items=7" in msgs[-1] and "bytes_processed=0 bytes" in msgs[-1], msgs

    # Same when only the byte counter is present.
    coordinator._worker_counters[("worker-A", TEST_EXECUTION_ID)] = CounterSnapshot(
        counters={CounterKey("map_only", ZEPHYR_STAGE_BYTES_PROCESSED_KEY): CounterEntry(1024)}, generation=2
    )
    with caplog.at_level(logging.INFO, logger="zephyr.coordinator"):
        caplog.clear()
        coordinator._log_status()
    msgs = [r.getMessage() for r in caplog.records if "complete" in r.getMessage()]
    assert msgs and "items=0" in msgs[-1] and "bytes_processed=1 KiB" in msgs[-1], msgs


def test_no_duplicate_results_on_heartbeat_timeout(coordinator):
    """When a task is requeued after heartbeat timeout, the original worker's
    stale result (from a previous attempt) is rejected by the coordinator."""
    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    run = start_test_stage(coordinator, [task])

    # Worker A pulls task (attempt 0)
    status_a, work_a = coordinator.pull_task("worker-A", TEST_WORKER_AVAILABLE)
    assert status_a == PullStatus.RUN_TASK
    assert work_a is not None

    # Simulate heartbeat timeout: mark worker-A stale and requeue
    coordinator._last_seen["worker-A"] = 0.0
    coordinator.check_heartbeats(timeout=0.0)

    # Task should be requeued with incremented attempt
    assert run.task_attempts[0] == 1

    # Worker B picks up the requeued task (attempt 1)
    status_b, work_b = coordinator.pull_task("worker-B", TEST_WORKER_AVAILABLE)
    assert status_b == PullStatus.RUN_TASK
    assert work_b is not None
    assert work_b.attempt == 1

    # Worker B reports success
    coordinator.report_result(
        "worker-B",
        TEST_EXECUTION_ID,
        0,
        work_b.attempt,
        TaskResult(shard=ListShard(refs=[])),
        CounterSnapshot.empty(),
        1,
    )

    # Worker A's stale result (attempt 0) should be ignored
    coordinator.report_result(
        "worker-A",
        TEST_EXECUTION_ID,
        0,
        work_a.attempt,
        TaskResult(shard=ListShard(refs=[])),
        CounterSnapshot.empty(),
        1,
    )

    # Only one completion should be counted
    assert run.completed_shards == 1


def test_progress_metric_resets_at_stage_start_and_advances_after_a_shard(coordinator, monkeypatch):
    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    timestamps = iter((1_000.0, 1_010.0))
    monkeypatch.setattr(time, "time", lambda: next(timestamps, 1_010.0))

    emitted = []

    class Gauge:
        def __init__(self, name):
            self.name = name

        def set(self, value, *, attributes=None):
            if self.name == ZEPHYR_PROGRESS_TIME_METRIC:
                emitted.append((value, attributes))

    monkeypatch.setattr(coordinator_module.telemetry, "gauge", lambda name, **_kwargs: Gauge(name))
    start_test_stage(coordinator, [task])
    coordinator._publish_telemetry()
    assert emitted[-1][0] == 1_000.0
    assert emitted[-1][1]["run"] == TEST_EXECUTION_ID

    coordinator.register_worker("worker-0", MagicMock())
    status, work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
    assert status == PullStatus.RUN_TASK
    assert work is not None
    coordinator.report_result(
        "worker-0",
        TEST_EXECUTION_ID,
        task.shard_idx,
        work.attempt,
        TaskResult(shard=ListShard(refs=[])),
        CounterSnapshot.empty(),
        1,
    )
    coordinator._publish_telemetry()
    assert emitted[-1][0] == 1_010.0


def test_progress_metric_isolated_between_executions(coordinator, monkeypatch):
    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    timestamps = iter((1_000.0, 2_000.0))
    monkeypatch.setattr(time, "time", lambda: next(timestamps))
    first = start_test_stage(coordinator, [task], execution_id="run-1")
    start_test_stage(coordinator, [task], execution_id="run-2")
    emitted: list[tuple[str, float, dict]] = []

    class Gauge:
        def __init__(self, name):
            self.name = name

        def set(self, value, *, attributes=None):
            emitted.append((self.name, value, attributes))

    monkeypatch.setattr(coordinator_module.telemetry, "gauge", lambda name, **_kwargs: Gauge(name))
    coordinator._publish_telemetry()
    progress = {attributes["run"]: value for name, value, attributes in emitted if name == ZEPHYR_PROGRESS_TIME_METRIC}
    assert progress == {"run-1": 1_000.0, "run-2": 2_000.0}

    first.done = True
    emitted.clear()
    coordinator._publish_telemetry()
    assert {attributes["run"] for _, _, attributes in emitted} == {"run-2"}


def test_disk_chunk_write_uses_unique_paths(tmp_path):
    """Each PickleDiskChunk.write() writes to a unique location, avoiding collisions."""
    base_path = str(tmp_path / "chunk.pkl")
    refs = [PickleDiskChunk.write(base_path, [i]) for i in range(3)]

    # Each written to a distinct UUID path (no rename needed)
    paths = [r.path for r in refs]
    assert len(set(paths)) == 3
    for p in paths:
        assert ".tmp." in p
        assert Path(p).exists()

    # Each chunk is directly readable
    for i, ref in enumerate(refs):
        assert ref.read() == [i]


def test_coordinator_accepts_winner_ignores_stale(coordinator, tmp_path):
    """Coordinator accepts the winning result and ignores stale ones.

    Stale chunk files are left for context-dir cleanup (no per-chunk deletion).
    """
    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    run = start_test_stage(coordinator, [task])

    # Worker A pulls task (attempt 0)
    status_a, work_a = coordinator.pull_task("worker-A", TEST_WORKER_AVAILABLE)
    assert status_a == PullStatus.RUN_TASK
    assert work_a is not None

    # Worker A writes a chunk (simulating slow completion)
    stale_ref = PickleDiskChunk.write(str(tmp_path / "stale-chunk.pkl"), [1, 2, 3])
    assert Path(stale_ref.path).exists()

    # Heartbeat timeout re-queues the task
    coordinator._last_seen["worker-A"] = 0.0
    coordinator.check_heartbeats(timeout=0.0)

    # Worker B pulls and completes the re-queued task (attempt 1)
    status_b, work_b = coordinator.pull_task("worker-B", TEST_WORKER_AVAILABLE)
    assert status_b == PullStatus.RUN_TASK
    assert work_b is not None

    winner_ref = PickleDiskChunk.write(str(tmp_path / "winner-chunk.pkl"), [4, 5, 6])

    coordinator.report_result(
        "worker-B",
        TEST_EXECUTION_ID,
        0,
        work_b.attempt,
        TaskResult(shard=ListShard(refs=[winner_ref])),
        CounterSnapshot.empty(),
        1,
    )

    # Worker A's stale result is rejected
    coordinator.report_result(
        "worker-A",
        TEST_EXECUTION_ID,
        0,
        work_a.attempt,
        TaskResult(shard=ListShard(refs=[stale_ref])),
        CounterSnapshot.empty(),
        1,
    )

    # Winner's data is directly readable (no rename needed)
    assert Path(winner_ref.path).exists()
    assert winner_ref.read() == [4, 5, 6]

    # Stale file still exists (cleaned up by context-dir cleanup, not coordinator)
    assert Path(stale_ref.path).exists()
    assert run.completed_shards == 1


def test_stale_result_ignored_while_reassigned_worker_in_flight(coordinator):
    """A slow worker's stale result must be dropped even when another worker
    still holds the shard in ``run.in_flight`` (shard_idx-keyed tracking)."""
    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    run = start_test_stage(coordinator, [task])

    status_a, work_a = coordinator.pull_task("worker-A", TEST_WORKER_AVAILABLE)
    assert status_a == PullStatus.RUN_TASK
    assert work_a is not None

    coordinator._last_seen["worker-A"] = 0.0
    coordinator.check_heartbeats(timeout=0.0)

    status_b, work_b = coordinator.pull_task("worker-B", TEST_WORKER_AVAILABLE)
    assert status_b == PullStatus.RUN_TASK
    assert work_b is not None
    assert run.in_flight[0].worker_id == "worker-B"

    coordinator.report_result(
        "worker-A",
        TEST_EXECUTION_ID,
        0,
        work_a.attempt,
        TaskResult(shard=ListShard(refs=[])),
        CounterSnapshot.empty(),
        1,
    )

    assert run.completed_shards == 0
    assert 0 in run.in_flight
    assert run.in_flight[0].worker_id == "worker-B"


def test_list_shard_iterates_disk_chunks_in_order_and_can_repeat(tmp_path):
    refs = []
    for i in range(3):
        path = str(tmp_path / f"chunk-{i}.pkl")
        chunk = PickleDiskChunk.write(path, [i * 10 + j for j in range(5)])
        refs.append(chunk)

    shard = ListShard(refs=refs)

    assert list(shard) == [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 20, 21, 22, 23, 24]
    assert list(shard) == [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 20, 21, 22, 23, 24]


def test_report_error_requeues_until_max_shard_failures(coordinator):
    """report_error re-queues a task until MAX_SHARD_FAILURES, then aborts."""
    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    run = start_test_stage(coordinator, [task])
    coordinator.register_worker("worker-0", MagicMock())

    # Each failure should re-queue until the limit
    for i in range(MAX_SHARD_FAILURES - 1):
        status, work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
        assert status == PullStatus.RUN_TASK
        coordinator.report_error("worker-0", TEST_EXECUTION_ID, 0, work.attempt, f"error-{i}", 1)
        assert run.fatal_error is None, f"Should not abort on failure {i + 1}"
        assert coordinator._worker_states["worker-0"] == WorkerState.ACTIVE

    # The final failure should set fatal_error
    status, work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
    assert status == PullStatus.RUN_TASK
    coordinator.report_error("worker-0", TEST_EXECUTION_ID, 0, work.attempt, "final-error", 1)
    assert run.fatal_error is not None
    assert "Shard 0" in run.fatal_error
    assert "final-error" in run.fatal_error


def test_heartbeat_timeouts_do_not_count_toward_shard_failures(coordinator):
    """Heartbeat-timeout requeues (preemption) must not consume MAX_SHARD_FAILURES."""
    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    run = start_test_stage(coordinator, [task])
    coordinator.register_worker("worker-0", MagicMock())

    # Far more heartbeat timeouts than MAX_SHARD_FAILURES — must not abort.
    for _ in range(MAX_SHARD_FAILURES * 5):
        status, work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
        assert status == PullStatus.RUN_TASK
        coordinator._last_seen["worker-0"] = 0.0
        coordinator.check_heartbeats(timeout=0.0)
        assert run.fatal_error is None

    # Task-error budget is untouched; a successful completion closes the shard.
    assert run.task_error_attempts[0] == 0
    status, work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
    assert status == PullStatus.RUN_TASK
    assert work is not None
    coordinator.report_result(
        "worker-0",
        TEST_EXECUTION_ID,
        0,
        work.attempt,
        TaskResult(shard=ListShard(refs=[])),
        CounterSnapshot.empty(),
        1,
    )
    assert run.completed_shards == 1
    assert run.fatal_error is None


def test_repeated_infra_failures_on_same_shard_eventually_abort(coordinator):
    """A shard that consistently crashes its worker must eventually abort the pipeline.

    With in-process shard execution, a native SIGSEGV / OOM in shard code
    takes down the whole worker actor. The coordinator sees that as an
    INFRA failure (heartbeat timeout / re-registration). If the same shard
    causes this repeatedly, it's deterministic — keep retrying forever and
    the pipeline never converges. ``MAX_SHARD_INFRA_FAILURES`` bounds it.
    """
    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    run = start_test_stage(coordinator, [task])
    coordinator.register_worker("worker-0", MagicMock())

    # One short of the cap: still re-queues, no abort yet.
    for _ in range(MAX_SHARD_INFRA_FAILURES - 1):
        status, _work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
        assert status == PullStatus.RUN_TASK
        coordinator._last_seen["worker-0"] = 0.0
        coordinator.check_heartbeats(timeout=0.0)
        assert run.fatal_error is None

    # The next failure crosses the cap and aborts.
    status, _work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
    assert status == PullStatus.RUN_TASK
    coordinator._last_seen["worker-0"] = 0.0
    coordinator.check_heartbeats(timeout=0.0)

    assert run.fatal_error is not None
    assert "Shard 0" in run.fatal_error
    assert "crashed its worker" in run.fatal_error


def test_max_shard_failures_override_via_constructor(coordinator):
    """``max_shard_failures=N`` makes the coordinator abort after N task errors.

    Sets the per-shard task-error cap to 2 (vs. the default ``MAX_SHARD_FAILURES=3``);
    a fresh shard must survive 1 failure and abort on the 2nd.
    """
    coordinator._max_shard_failures = 2

    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    run = start_test_stage(coordinator, [task])
    coordinator.register_worker("worker-0", MagicMock())

    # First failure: re-queues, no abort.
    status, work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
    assert status == PullStatus.RUN_TASK
    coordinator.report_error("worker-0", TEST_EXECUTION_ID, 0, work.attempt, "error-1", 1)
    assert run.fatal_error is None

    # Second failure: hits the custom cap of 2 → abort.
    status, work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
    assert status == PullStatus.RUN_TASK
    coordinator.report_error("worker-0", TEST_EXECUTION_ID, 0, work.attempt, "error-2", 1)
    assert run.fatal_error is not None
    assert "Shard 0" in run.fatal_error
    assert "error-2" in run.fatal_error


def test_max_shard_infra_failures_override_via_constructor(coordinator):
    """``max_shard_infra_failures=N`` makes the coordinator abort after N
    infra failures on the same shard.

    Sets the per-shard infra-failure cap to 2 (vs. the default ``MAX_SHARD_INFRA_FAILURES=20``).
    """
    coordinator._max_shard_infra_failures = 2

    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    run = start_test_stage(coordinator, [task])
    coordinator.register_worker("worker-0", MagicMock())

    # First infra failure: re-queues, no abort.
    status, _work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
    assert status == PullStatus.RUN_TASK
    coordinator._last_seen["worker-0"] = 0.0
    coordinator.check_heartbeats(timeout=0.0)
    assert run.fatal_error is None

    # Second infra failure: hits the custom cap of 2 → abort.
    status, _work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
    assert status == PullStatus.RUN_TASK
    coordinator._last_seen["worker-0"] = 0.0
    coordinator.check_heartbeats(timeout=0.0)
    assert run.fatal_error is not None
    assert "Shard 0" in run.fatal_error
    assert "crashed its worker" in run.fatal_error


def test_worker_reregistration_does_not_count_toward_shard_failures(coordinator):
    """Preemption-driven worker re-registration requeues without burning MAX_SHARD_FAILURES."""
    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    run = start_test_stage(coordinator, [task])
    coordinator.register_worker("worker-0", MagicMock())

    for _ in range(MAX_SHARD_FAILURES * 5):
        status, _work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
        assert status == PullStatus.RUN_TASK
        # Simulate preemption + Iris reconstruction: worker re-registers while
        # a task is still recorded as in-flight on the old handle.
        coordinator.register_worker("worker-0", MagicMock())
        assert 0 not in run.in_flight
        assert run.fatal_error is None

    assert run.task_error_attempts[0] == 0


def _worker_for_attempt(monkeypatch, attempt_id: int) -> ZephyrWorker:
    """Construct worker 6 of a group as Iris attempt ``attempt_id``, without its background loops."""
    actor = MagicMock(group_name="workers", index=6, shutdown_event=None)
    job_info = MagicMock(job_id="job", attempt_id=attempt_id)
    monkeypatch.setattr(worker_module, "current_actor", lambda: actor)
    monkeypatch.setattr(worker_module, "get_job_info", lambda: job_info)
    monkeypatch.setattr(ZephyrWorker, "_heartbeat_loop", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(ZephyrWorker, "_poll_loop", lambda *_args, **_kwargs: None)
    return ZephyrWorker(MagicMock(), MagicMock(), TEST_WORKER_AVAILABLE)


def test_shard_of_a_dead_replaced_attempt_is_requeued_while_its_successor_lives(coordinator, monkeypatch):
    """Iris can start attempt 1 of a worker task while attempt 0 still runs.

    When both used one worker_id, attempt 0 could pull a shard and die while attempt 1's
    heartbeats kept that worker_id alive, so the shard stayed in flight forever.
    """
    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    run = start_test_stage(coordinator, [task])
    old = _worker_for_attempt(monkeypatch, 0)._worker_id
    new = _worker_for_attempt(monkeypatch, 1)._worker_id
    coordinator.register_worker(old, MagicMock())
    coordinator.register_worker(new, MagicMock())

    status, _work = coordinator.pull_task(old, TEST_WORKER_AVAILABLE)
    assert status == PullStatus.RUN_TASK

    coordinator._last_seen[old] = 0.0
    coordinator.heartbeat(new)
    coordinator.check_heartbeats(timeout=1.0)

    assert 0 not in run.in_flight
    status, work = coordinator.pull_task(new, TEST_WORKER_AVAILABLE)
    assert status == PullStatus.RUN_TASK
    assert work.task.shard_idx == 0


def test_report_error_still_aborts_at_max_shard_failures_after_preemptions(coordinator):
    """Task errors still abort at MAX_SHARD_FAILURES even after many survived preemptions."""
    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    run = start_test_stage(coordinator, [task])
    coordinator.register_worker("worker-0", MagicMock())

    # Several preemption cycles first — these must not count.
    for _ in range(5):
        status, work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
        assert status == PullStatus.RUN_TASK
        coordinator._last_seen["worker-0"] = 0.0
        coordinator.check_heartbeats(timeout=0.0)

    assert run.fatal_error is None

    # Now MAX_SHARD_FAILURES explicit task errors should abort.
    for i in range(MAX_SHARD_FAILURES):
        status, work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
        assert status == PullStatus.RUN_TASK
        coordinator.report_error("worker-0", TEST_EXECUTION_ID, 0, work.attempt, f"boom-{i}", 1)

    assert run.fatal_error is not None
    assert "Shard 0" in run.fatal_error


def test_wait_for_stage_fails_when_all_workers_die(coordinator):
    """When all registered workers become dead/failed, _wait_for_stage raises
    after the no_workers_timeout instead of waiting forever."""
    coordinator._no_workers_timeout = 0.5  # short timeout for test

    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    run = start_test_stage(coordinator, [task])

    # Register 2 workers
    coordinator.register_worker("worker-0", MagicMock())
    coordinator.register_worker("worker-1", MagicMock())

    # Kill all workers via heartbeat timeout
    coordinator._last_seen["worker-0"] = 0.0
    coordinator._last_seen["worker-1"] = 0.0
    coordinator.check_heartbeats(timeout=0.0)

    assert coordinator._worker_states["worker-0"] == WorkerState.FAILED
    assert coordinator._worker_states["worker-1"] == WorkerState.FAILED

    # _wait_for_stage should raise after the dead timer expires
    with pytest.raises(ZephyrWorkerError, match="No alive workers"):
        coordinator._wait_for_stage(run)


def test_wait_for_stage_resets_dead_timer_on_recovery(coordinator):
    """When a worker recovers (re-registers) after all workers died,
    the dead timer resets and execution can continue."""
    coordinator._no_workers_timeout = 2.0

    task = ShardTask(
        shard_idx=0,
        total_shards=1,
        shard=ListShard(refs=[]),
        operations=[],
        stage_name="test",
        cost=TEST_TASK_COST,
    )
    run = start_test_stage(coordinator, [task])

    # Register and kill a worker
    coordinator.register_worker("worker-0", MagicMock())
    coordinator._last_seen["worker-0"] = 0.0
    coordinator.check_heartbeats(timeout=0.0)
    assert coordinator._worker_states["worker-0"] == WorkerState.FAILED

    # In a background thread, re-register the worker and complete the task
    # after a short delay (simulating recovery before timeout expires)
    def recover_and_complete():
        time.sleep(0.1)
        coordinator.register_worker("worker-0", MagicMock())
        status, work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
        assert status == PullStatus.RUN_TASK
        assert work is not None
        coordinator.report_result(
            "worker-0",
            TEST_EXECUTION_ID,
            0,
            work.attempt,
            TaskResult(shard=ListShard(refs=[])),
            CounterSnapshot.empty(),
            1,
        )

    t = threading.Thread(target=recover_and_complete)
    t.start()

    # _wait_for_stage should succeed (worker recovers before timeout)
    coordinator._wait_for_stage(run)
    t.join(timeout=5.0)

    assert run.completed_shards == 1


def test_dedicated_context_can_execute_multiple_pipelines(local_client, tmp_path):
    """A dedicated context can execute more than one pipeline."""
    chunk_prefix = str(tmp_path / "chunks")

    zctx = ZephyrContext(
        client=local_client,
        max_workers=2,
        resources=ResourceConfig(cpu=1, ram="512m"),
        chunk_storage_prefix=chunk_prefix,
        name=f"test-execution-{uuid.uuid4().hex[:8]}",
    )
    ds = Dataset.from_list([1, 2, 3]).map(lambda x: x + 1)
    results = zctx.execute(ds).results
    assert sorted(results) == [2, 3, 4]

    ds2 = Dataset.from_list([10, 20]).map(lambda x: x * 2)
    results2 = zctx.execute(ds2).results
    assert sorted(results2) == [20, 40]


def test_fatal_errors_fail_fast(local_client, tmp_path):
    """Application errors (e.g. ValueError) cause immediate failure, no retries."""
    chunk_prefix = str(tmp_path / "chunks")

    def exploding_map(x):
        raise ValueError(f"bad value: {x}")

    zctx = ZephyrContext(
        client=local_client,
        max_workers=1,
        resources=ResourceConfig(cpu=1, ram="512m"),
        chunk_storage_prefix=chunk_prefix,
        name=f"test-execution-{uuid.uuid4().hex[:8]}",
    )
    ds = Dataset.from_list([1, 2, 3]).map(exploding_map)

    start = time.monotonic()
    with pytest.raises(ZephyrWorkerError, match="ValueError"):
        zctx.execute(ds)
    elapsed = time.monotonic() - start

    # Should fail fast — well under the 30s heartbeat timeout
    assert elapsed < 15.0, f"Took {elapsed:.1f}s, expected fast failure"


def test_chunk_storage_with_join(local_client, tmp_path):
    """Verify chunk storage works with join operations."""
    chunk_prefix = str(tmp_path / "chunks")
    ctx = ZephyrContext(
        client=local_client,
        max_workers=2,
        resources=ResourceConfig(cpu=1, ram="512m"),
        chunk_storage_prefix=chunk_prefix,
        name=f"test-execution-{uuid.uuid4().hex[:8]}",
    )

    # Create datasets for join
    left = Dataset.from_list([{"id": 1, "a": "x"}, {"id": 2, "a": "y"}])
    right = Dataset.from_list([{"id": 1, "b": "p"}, {"id": 2, "b": "q"}])

    joined = left.sorted_merge_join(
        right,
        left_key=lambda x: x["id"],
        right_key=lambda x: x["id"],
        combiner=lambda left, right: {**left, **right},
    )

    results = sorted(ctx.execute(joined).results, key=lambda x: x["id"])
    assert len(results) == 2
    assert results[0] == {"id": 1, "a": "x", "b": "p"}
    assert results[1] == {"id": 2, "a": "y", "b": "q"}


def test_last_stage_deadlock_detected_when_worker_job_dies(coordinator):
    """Coordinator aborts if the worker job dies while last-stage work is outstanding."""
    tasks = [
        ShardTask(
            shard_idx=i,
            total_shards=2,
            shard=ListShard(refs=[]),
            operations=[],
            cost=TEST_TASK_COST,
            stage_name="test",
        )
        for i in range(2)
    ]
    run = start_test_stage(coordinator, tasks, stage_name="last-stage")

    # Set up a mock worker group so _check_worker_group can query it.
    mock_group = MagicMock()
    mock_group.is_done.return_value = False
    coordinator._worker_group = mock_group

    # Two workers pull both tasks.
    coordinator.heartbeat("worker-A")
    coordinator.heartbeat("worker-B")
    status_a, work_a = coordinator.pull_task("worker-A", TEST_WORKER_AVAILABLE)
    status_b, _work_b = coordinator.pull_task("worker-B", TEST_WORKER_AVAILABLE)
    assert status_a == PullStatus.RUN_TASK
    assert status_b == PullStatus.RUN_TASK

    # Worker A finishes its task.
    assert work_a is not None
    coordinator.report_result(
        "worker-A",
        TEST_EXECUTION_ID,
        work_a.task.shard_idx,
        work_a.attempt,
        TaskResult(shard=ListShard(refs=[])),
        CounterSnapshot.empty(),
        1,
    )

    # Worker B crashes → heartbeat timeout → shard 1 requeued.
    coordinator._last_seen["worker-B"] = coordinator._last_seen["worker-B"] - 200
    coordinator.check_heartbeats(timeout=10)
    assert len(run.task_queue) == 1

    # Worker job is still running — no abort yet.
    coordinator._check_worker_group()
    assert run.fatal_error is None

    # Worker job dies permanently (Iris exhausted retries).
    mock_group.is_done.return_value = True
    coordinator._check_worker_group()

    # Coordinator should detect the deadlock and abort.
    assert run.fatal_error is not None
    assert "terminated permanently" in run.fatal_error


def test_coordinator_loop_crash_aborts_pipeline(coordinator):
    """Coordinator loop crash sets _fatal_error instead of dying silently. #3996."""
    if coordinator._coordinator_thread is not None:
        coordinator._shutdown_event.set()
        coordinator._coordinator_thread.join(timeout=5.0)
        coordinator._coordinator_thread = None
    coordinator._shutdown_event = threading.Event()

    crashed = threading.Event()
    original = coordinator.check_heartbeats

    def crashing_heartbeats(*a, **kw):
        if not crashed.is_set():
            crashed.set()
            raise RuntimeError("dictionary changed size during iteration")
        return original(*a, **kw)

    coordinator.check_heartbeats = crashing_heartbeats

    t = threading.Thread(target=coordinator._coordinator_loop, daemon=True, name="zephyr-coordinator-loop")
    t.start()
    assert crashed.wait(timeout=5.0)
    t.join(timeout=2.0)
    assert coordinator.get_fatal_error() is not None


def test_execute_stops_coordinator_thread(local_client, tmp_path):
    """execute() tears down the hosted coordinator loop before returning."""
    chunk_prefix = str(tmp_path / "chunks")
    baseline = sum(t.is_alive() and t.name == "zephyr-coordinator-loop" for t in threading.enumerate())

    ctx = ZephyrContext(
        client=local_client,
        max_workers=1,
        resources=ResourceConfig(cpu=1, ram="512m"),
        chunk_storage_prefix=chunk_prefix,
        name=f"test-execution-{uuid.uuid4().hex[:8]}",
    )

    results = ctx.execute(Dataset.from_list([1, 2, 3]).map(lambda x: x + 1)).results
    assert sorted(results) == [2, 3, 4]

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        alive = sum(t.is_alive() and t.name == "zephyr-coordinator-loop" for t in threading.enumerate())
        if alive == baseline:
            break
        time.sleep(0.05)
    else:
        pytest.fail("zephyr-coordinator-loop thread remained alive after execute() returned")

    ctx.shutdown()


def test_execute_retries_on_coordinator_death(tmp_path):
    """When the coordinator job fails, execute() retries with a fresh job
    and eventually succeeds.

    Patches client.submit so the first coordinator job submission raises,
    then the retry submits a real job that succeeds.
    """
    client = LocalClient()
    chunk_prefix = str(tmp_path / "chunks")

    ctx = ZephyrContext(
        client=client,
        max_workers=2,
        resources=ResourceConfig(cpu=1, ram="512m"),
        chunk_storage_prefix=chunk_prefix,
        max_execution_retries=2,
        name=f"test-execution-{uuid.uuid4().hex[:8]}",
    )

    # First execute() succeeds normally
    results = ctx.execute(Dataset.from_list([1, 2, 3]).map(lambda x: x * 2)).results
    assert sorted(results) == [2, 4, 6]

    # Fail the first coordinator group creation, then succeed on retry.
    original_create_actor_group = client.create_actor_group
    submit_count = [0]

    def flaky_create_actor_group(actor_class, *args, **kwargs):
        if actor_class is ZephyrCoordinator:
            submit_count[0] += 1
            if submit_count[0] == 1:
                raise RuntimeError("Simulated coordinator job submission failure")
        return original_create_actor_group(actor_class, *args, **kwargs)

    client.create_actor_group = flaky_create_actor_group

    # Next execute() should: fail on attempt 0 (submit raises),
    # then succeed on attempt 1 with a fresh coordinator job.
    results = ctx.execute(Dataset.from_list([10, 20]).map(lambda x: x + 1)).results
    assert sorted(results) == [11, 21]
    assert submit_count[0] >= 2, "Expected at least 2 submit attempts (1 failed + 1 succeeded)"

    ctx.shutdown()
    client.shutdown(wait=True)


def test_shared_pool_start_retries_a_failed_coordinator(tmp_path):
    """A shared pool whose first coordinator fails to start comes up on a retry.

    A dedicated pipeline already retries a failed pool start. The shared pool
    must too, or one slow coordinator host fails every step that shares it.
    """
    client = LocalClient()
    ctx = ZephyrContext(
        client=client,
        max_workers=2,
        resources=ResourceConfig(cpu=1, ram="512m"),
        chunk_storage_prefix=str(tmp_path / "chunks"),
        max_execution_retries=2,
        name=f"test-shared-start-{uuid.uuid4().hex[:8]}",
    )
    original_create_actor_group = client.create_actor_group
    coordinator_starts = [0]

    def flaky_create_actor_group(actor_class, *args, **kwargs):
        if actor_class is ZephyrCoordinator:
            coordinator_starts[0] += 1
            if coordinator_starts[0] == 1:
                raise TimeoutError("Only 0/1 actors ready after 900.0s")
        return original_create_actor_group(actor_class, *args, **kwargs)

    client.create_actor_group = flaky_create_actor_group
    try:
        with ctx:
            results = ctx.execute(Dataset.from_list([1, 2, 3]).map(lambda x: x * 2)).results
        assert sorted(results) == [2, 4, 6]
        assert coordinator_starts[0] == 2
    finally:
        client.shutdown(wait=True)


def test_shared_pool_start_does_not_retry_when_cancellation_fails(local_client, tmp_path, monkeypatch):
    class UnreachableGroup:
        def wait_ready(self, **kwargs):
            raise TimeoutError("coordinator never registered")

        def shutdown(self):
            raise ConnectionError("cancel request was not acknowledged")

    submissions = []

    def create_actor_group(*args, **kwargs):
        submissions.append(kwargs["name"])
        return UnreachableGroup()

    monkeypatch.setattr(local_client, "create_actor_group", create_actor_group)
    context = ZephyrContext(client=local_client, max_execution_retries=1, chunk_storage_prefix=str(tmp_path))
    with pytest.raises(RuntimeError) as error:
        context.start()
    assert isinstance(error.value.__cause__, ConnectionError)
    assert len(submissions) == 1


def test_completed_pipeline_keeps_its_result_when_cancellation_fails(local_client, tmp_path, monkeypatch):
    create_actor_group = local_client.create_actor_group

    def create_group(actor_class, *args, **kwargs):
        group = create_actor_group(actor_class, *args, **kwargs)
        if actor_class is ZephyrCoordinator:
            shutdown = group.shutdown

            def shutdown_then_lose_acknowledgement():
                shutdown()
                raise ConnectionError("cancel request was not acknowledged")

            monkeypatch.setattr(group, "shutdown", shutdown_then_lose_acknowledgement)
        return group

    monkeypatch.setattr(local_client, "create_actor_group", create_group)
    context = ZephyrContext(client=local_client, max_workers=1, chunk_storage_prefix=str(tmp_path))
    result = context.execute(Dataset.from_list([7]).map(lambda n: n + 1))
    assert result.results == [8]


def test_stage_index_correct_with_join(local_client, tmp_path):
    """current_stage_index is set correctly for main and join-right stages.

    The right-side sub-plan must carry the parent's stage_idx so the arrow
    indicator in _report_task_stats stays on the parent stage while the
    right side executes. If _compute_join_aux passes a different index,
    the highlighted stage would be wrong.
    """
    # (stage_name, current_stage_index) recorded at each _start_stage call.
    stage_calls: list[tuple[str, int]] = []
    original_start_stage = ZephyrCoordinator._start_stage

    def recording_start_stage(self, run, stage_name, current_stage_index, tasks, is_last_stage=False):
        original_start_stage(self, run, stage_name, current_stage_index, tasks, is_last_stage=is_last_stage)
        stage_calls.append((stage_name, run.current_stage_index))

    ctx = ZephyrContext(
        client=local_client,
        max_workers=2,
        resources=ResourceConfig(cpu=1, ram="512m"),
        chunk_storage_prefix=str(tmp_path / "chunks"),
        name=f"test-join-index-{uuid.uuid4().hex[:8]}",
    )

    # The right side needs a worker stage so _compute_join_aux calls _start_stage.
    left = Dataset.from_list([{"id": 1}, {"id": 2}])
    right = Dataset.from_list([{"id": 1}, {"id": 2}]).map(lambda x: x)
    joined = left.sorted_merge_join(
        right,
        left_key=lambda x: x["id"],
        right_key=lambda x: x["id"],
        combiner=lambda l, r: {**l, **r},
    )

    ZephyrCoordinator._start_stage = recording_start_stage
    try:
        ctx.execute(joined)
    finally:
        ZephyrCoordinator._start_stage = original_start_stage
        ctx.shutdown()

    main_calls = [(n, i) for n, i in stage_calls if not n.startswith("join-right")]
    join_right_calls = [(n, i) for n, i in stage_calls if n.startswith("join-right")]

    assert join_right_calls, f"Expected join-right stages; got: {stage_calls}"
    assert main_calls, f"Expected main stages; got: {stage_calls}"

    # Each join-right stage must carry the same current_stage_index as the
    # main stage that follows it (the parent stage).
    for right_name, right_idx in join_right_calls:
        # The parent stage_idx is encoded in the join-right label: join-right-{parent}-...
        parent_idx = int(right_name.split("-")[2])
        assert right_idx == parent_idx, f"{right_name!r} has current_stage_index={right_idx}, expected {parent_idx}"

    # The main stage immediately following the join-right stages must have its
    # own stage_idx, not the join-right stages' index.
    for main_name, main_idx in main_calls:
        # Verify each main stage's recorded index matches what run_pipeline passed.
        # stage_label format: "stage{stage_idx}-{stage_name}"
        expected_idx = int(main_name.split("-")[0].replace("stage", ""))
        assert main_idx == expected_idx, f"{main_name!r} has current_stage_index={main_idx}, expected {expected_idx}"


@pytest.mark.parametrize("stalled", [False, True])
def test_heartbeat_failures_fail_actor_context(stalled):
    pending: Future = Future()
    actor_failure: Future = Future()

    class Heartbeat:
        def remote(self, *args, **kwargs):
            if stalled:
                return pending
            failure: Future = Future()
            failure.set_exception(ConnectionError("simulated coordinator unreachable"))
            return failure

    worker = ZephyrWorker.__new__(ZephyrWorker)
    worker._actor_ctx = MagicMock(spec=ActorContext, fail=actor_failure.set_exception)
    worker._shutdown_event = threading.Event()
    worker._active_shards = []
    worker._resources_lock = threading.Lock()
    worker._last_reported_counters = {}
    worker._counter_generation = 0
    worker._worker_id = "test-worker-0"

    thread = threading.Thread(
        target=worker._heartbeat_loop,
        kwargs={
            "coordinator": MagicMock(heartbeat=Heartbeat()),
            "interval": 1.0 if stalled else 0.01,
            "max_consecutive_failures": 3,
            "heartbeat_timeout": 0.05,
        },
    )
    thread.start()
    try:
        with pytest.raises(CoordinatorUnreachable):
            actor_failure.result(timeout=2.0)
    finally:
        worker._shutdown_event.set()
        pending.set_exception(ConnectionError("test finished"))
        thread.join(timeout=2.0)


def test_registration_retries_a_failed_rpc_and_waits_out_a_slow_one():
    """Registration keeps trying until it lands, and a late answer is not a new attempt.

    ``register_worker`` requeues a worker's in-flight tasks whenever it sees a known
    worker_id, so a duplicate registration from a live worker would hand a shard it is
    still running to somebody else.
    """

    class _RegistrationRpc:
        """Fails the first call. Answers the second one after two poll timeouts.

        Doubles as the future it returns, so the test drives the outcome of each poll
        instead of waiting on a clock.
        """

        def __init__(self):
            self.calls = 0
            self._timeouts = 2

        def remote(self, *_args):
            self.calls += 1
            return self

        def result(self, timeout=None):
            if self.calls == 1:
                raise ConnectionError("simulated coordinator overload")
            if self._timeouts > 0:
                self._timeouts -= 1
                raise TimeoutError
            return None

    rpc = _RegistrationRpc()
    worker = ZephyrWorker.__new__(ZephyrWorker)
    worker._coordinator = MagicMock(register_worker=rpc)
    worker._task_id = ""
    worker._worker_id = "test-worker-0"
    worker._actor_handle = MagicMock()
    worker._shutdown_event = threading.Event()
    worker._host_shutdown_event = None

    assert worker._register() is True
    assert rpc.calls == 2, "one retry for the failed RPC, none for the slow answer"


def test_zephyr_context_custom_map_and_reduce_resources_executes_successfully(local_client):
    ctx = ZephyrContext(
        client=local_client,
        max_workers=2,
        resources=ResourceConfig(cpu=4, ram="8g", disk="8g"),
        name="test-resources-exec",
    )
    ds = Dataset.from_list([1, 2, 3]).map(lambda x: x * 2)
    result = ctx.execute(
        ds,
        map_task_resources=ResourceConfig(cpu=1, ram="2g", disk="2g"),
        reduce_task_resources=ResourceConfig(cpu=2, ram="4g", disk="4g"),
    )
    assert sorted(result.results) == [2, 4, 6]


def test_telemetry_includes_live_progress_without_recounting_completed_tasks(coordinator, monkeypatch):
    run = start_test_stage(coordinator, [_make_task("review")], stage_name="review")
    emitted = {}

    class Gauge:
        def __init__(self, name):
            self.name = name

        def set(self, value, *, attributes=None):
            emitted[(attributes["run"], self.name)] = value

    monkeypatch.setattr(coordinator_module.telemetry, "gauge", lambda name, **_kwargs: Gauge(name))
    live = CounterSnapshot(counters={CounterKey(None, "review/completed"): CounterEntry(7)}, generation=1)
    coordinator.heartbeat("worker-0", {TEST_EXECUTION_ID: live})
    coordinator._publish_telemetry()
    assert emitted[(TEST_EXECUTION_ID, "review_completed")] == 7

    coordinator.report_result(
        "worker-0",
        TEST_EXECUTION_ID,
        0,
        0,
        TaskResult(shard=ListShard(refs=[])),
        CounterSnapshot(counters={CounterKey(None, "review/completed"): CounterEntry(10)}, generation=2),
        run.stage_generation,
    )
    coordinator.heartbeat("worker-0", {TEST_EXECUTION_ID: live})
    coordinator._publish_telemetry()
    assert emitted[(TEST_EXECUTION_ID, "review_completed")] == 10


def test_dedicated_execution_exports_final_counters_without_periodic_snapshot(local_client, tmp_path, monkeypatch):
    emitted = []

    class Gauge:
        def __init__(self, name):
            self.name = name

        def set(self, value, *, attributes=None):
            emitted.append((self.name, value, attributes))

    monkeypatch.setattr(coordinator_module.telemetry, "gauge", lambda name, **_kwargs: Gauge(name))
    monkeypatch.setattr(ZephyrCoordinator, "_publish_telemetry", lambda _self: None)
    context = ZephyrContext(
        client=local_client,
        max_workers=1,
        resources=ResourceConfig(cpu=1, ram="512m"),
        chunk_storage_prefix=str(tmp_path / "chunks"),
        name=f"test-final-counters-{uuid.uuid4().hex[:8]}",
    )

    def count_item(value):
        counters.pipeline.update_counter("review/cache_hits", 1)
        return value

    result = context.execute(Dataset.from_list([1, 2]).map(count_item))
    assert sorted(result.results) == [1, 2]
    assert (
        "review_cache_hits",
        2,
        {"run": result.execution_id, "source_kind": "gauge", "source_temporality": "current_snapshot"},
    ) in emitted


def test_report_from_a_previous_stage_is_rejected(coordinator):
    """A late report cannot be mistaken for the same shard's work in the next stage.

    Attempt numbers restart at each stage, so shard 0 / attempt 0 exists in every
    stage. Without a stage generation the coordinator would accept stage N's
    delayed result as stage N+1's output.
    """
    run = start_test_stage(coordinator, [_make_task("first")], stage_name="first")
    stale_generation = run.stage_generation

    coordinator._start_stage(run, "second", 1, [_make_task("second")])
    assert run.stage_generation != stale_generation
    assert run.completed_shards == 0

    coordinator.report_result(
        "worker-0",
        TEST_EXECUTION_ID,
        0,
        0,
        TaskResult(shard=ListShard(refs=[])),
        CounterSnapshot.empty(),
        stale_generation,
    )
    assert run.completed_shards == 0, "a previous stage's result was counted as this stage's"
    assert 0 not in run.results

    # The current stage's own report still lands.
    coordinator.report_result(
        "worker-0",
        TEST_EXECUTION_ID,
        0,
        0,
        TaskResult(shard=ListShard(refs=[])),
        CounterSnapshot.empty(),
        run.stage_generation,
    )
    assert run.completed_shards == 1


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        (None, MAX_IRIS_WORKER_REPLICAS),
        (512, 512),
        (4096, MAX_IRIS_WORKER_REPLICAS),
    ],
)
def test_distributed_worker_limit_caps_iris_replicas(configured: int | None, expected: int):
    assert _distributed_worker_limit(configured) == expected


def test_failed_execution_drains_in_flight_tasks_before_teardown(coordinator):
    """Teardown waits for dispatched tasks, because the driver deletes storage next.

    A task still running when the execution directory disappears loses its
    shared data or writes chunks nothing will clean up.
    """
    run = start_test_stage(coordinator, [_make_task("drain-me")])
    coordinator.register_worker("worker-0", MagicMock())
    status, work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
    assert status == PullStatus.RUN_TASK
    assert run.in_flight, "expected a dispatched task to drain"

    run.fatal_error = "boom"
    drained = threading.Event()

    def _drain() -> None:
        coordinator._drain_execution(run, timeout=10.0)
        drained.set()

    t = threading.Thread(target=_drain, daemon=True)
    t.start()
    assert not drained.wait(timeout=0.5), "drain returned while a task was still in flight"

    coordinator.report_result(
        "worker-0",
        TEST_EXECUTION_ID,
        0,
        work.attempt,
        TaskResult(shard=ListShard(refs=[])),
        CounterSnapshot.empty(),
        run.stage_generation,
    )
    assert drained.wait(timeout=10.0), "drain did not return after the task retired"
    t.join(timeout=5.0)


def test_coordinator_shutdown_does_not_end_the_drain(coordinator):
    """A task writing during teardown is no safer than one writing at any other time."""
    run = start_test_stage(coordinator, [_make_task("drain-me")])
    coordinator.register_worker("worker-0", MagicMock())
    status, work = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
    assert status == PullStatus.RUN_TASK

    coordinator._shutdown_event.set()
    drained: list[bool] = []

    t = threading.Thread(target=lambda: drained.append(coordinator._drain_execution(run, timeout=10.0)), daemon=True)
    t.start()
    time.sleep(0.5)
    assert not drained, "drain returned because the coordinator was shutting down"

    coordinator.report_result(
        "worker-0",
        TEST_EXECUTION_ID,
        0,
        work.attempt,
        TaskResult(shard=ListShard(refs=[])),
        CounterSnapshot.empty(),
        run.stage_generation,
    )
    t.join(timeout=10.0)
    assert drained == [True]


def test_undrained_execution_keeps_storage(coordinator, tmp_path):
    """Release keeps storage when an active task does not drain."""
    run = start_test_stage(coordinator, [_make_task("still-running")])
    coordinator.register_worker("worker-0", MagicMock())
    status, _ = coordinator.pull_task("worker-0", TEST_WORKER_AVAILABLE)
    assert status == PullStatus.RUN_TASK

    exec_dir = tmp_path / "chunks" / TEST_EXECUTION_ID
    exec_dir.mkdir(parents=True)
    shared_data = exec_dir / "shared.pkl"
    shared_data.write_text("payload a task may still read")

    storage_cleanup_safe = coordinator._drain_execution(run, timeout=0.0)
    with coordinator._lock:
        run.finish(storage_cleanup_safe=storage_cleanup_safe)
        run.finished.set()

    coordinator.release_execution(TEST_EXECUTION_ID)
    assert shared_data.exists()


def test_zephyr_tags_its_coordinator_and_workers_data_processing(tmp_path, monkeypatch):
    created: list[tuple[str, JobTags | None]] = []
    create_actor_group = LocalClient.create_actor_group

    def recording_create_actor_group(self, actor_class, *args, actor_config=ActorConfig(), **kwargs):
        created.append((actor_class.__name__, actor_config.tags))
        return create_actor_group(self, actor_class, *args, actor_config=actor_config, **kwargs)

    monkeypatch.setattr(LocalClient, "create_actor_group", recording_create_actor_group)
    client = LocalClient()
    context = ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path))
    try:
        assert context.execute(Dataset.from_list([1]).map(lambda x: x + 1)).results == [2]
    finally:
        context.shutdown()
        client.shutdown(wait=True)

    tags = JobTags(category="data-processing")
    assert created == [("ZephyrCoordinator", tags), ("ZephyrWorker", tags)]


def test_zephyr_passes_worker_environment_only_to_workers(tmp_path, monkeypatch):
    created: list[tuple[str, EnvironmentConfig | None]] = []
    create_actor_group = LocalClient.create_actor_group

    def recording_create_actor_group(self, actor_class, *args, environment=None, **kwargs):
        created.append((actor_class.__name__, environment))
        return create_actor_group(self, actor_class, *args, environment=environment, **kwargs)

    monkeypatch.setattr(LocalClient, "create_actor_group", recording_create_actor_group)
    worker_env = create_environment(extras=["gpu"])
    client = LocalClient()
    context = ZephyrContext(
        client=client, max_workers=1, worker_environment=worker_env, chunk_storage_prefix=str(tmp_path)
    )
    try:
        assert context.execute(Dataset.from_list([1]).map(lambda x: x + 1)).results == [2]
    finally:
        context.shutdown()
        client.shutdown(wait=True)

    assert created == [("ZephyrCoordinator", None), ("ZephyrWorker", worker_env)]
