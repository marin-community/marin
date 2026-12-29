# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock, patch

import finestore.fileset as fileset_module
import numpy as np
import pytest
import rigging.timing as timing
from finestore.fileset import FileSetFetchLimits, FineStoreDirectory, fetch_file_set
from finestore.reader import BlobCorruptionError
from rigging.provenance import LAUNCH_PROVENANCE_ENV, Provenance

pytest.importorskip("jax")

import iris.jax.compile_cache as jax_cache_module
import iris.jax.init as jax_init_module
import jax
from iris.actor.resolver import ResolvedEndpoint, ResolveResult
from iris.client.workload import TaskStatus
from iris.client.workload_codec import task_status_from_proto
from iris.cluster.client.job_info import JobInfo
from iris.cluster.node_agent.cache_reclaim import reclaim_cache
from iris.cluster.types import JobName
from iris.env_resources import _read_iris_resource_proto
from iris.jax.compile_cache import configure_jax_compilation_cache
from iris.jax.init import initialize_jax
from iris.rpc import job_pb2

_DEFAULT_JOB_ID = "/testuser/testjob"
_JOB_TOKEN = JobName.from_string(_DEFAULT_JOB_ID).to_safe_token()
SCOPED_ENDPOINT_NAME = f"jax_coordinator-{_JOB_TOKEN}"
COORDINATOR_UID = "coordinator-7"
_DISABLED_AUTOTUNE_FLAG = "--xla_gpu_autotune_level=0"
_AUTOTUNE_TEST_NOW = timing.Timestamp.from_ms(1796212800000)  # 2026-12-02 12:00 UTC
_AUTOTUNE_TEST_DAY = "2026-12-02"


@dataclass
class FakeRegistry:
    registered: list[tuple[str, str]] = field(default_factory=list)
    unregistered: list[str] = field(default_factory=list)
    next_id: str = "endpoint-1"
    metadata: dict[str, str] = field(default_factory=dict)

    def register(self, name: str, address: str, metadata: dict[str, str] | None = None) -> str:
        self.registered.append((name, address))
        self.metadata = metadata or {}
        return self.next_id

    def unregister(self, endpoint_id: str) -> None:
        self.unregistered.append(endpoint_id)


@dataclass
class FakeResolver:
    results: list[ResolveResult] = field(default_factory=list)
    results_by_name: dict[str, ResolveResult] = field(default_factory=dict)
    resolved_names: list[str] = field(default_factory=list)
    call_count: int = 0

    def resolve(self, name: str) -> ResolveResult:
        self.resolved_names.append(name)
        if self.results_by_name:
            return self.results_by_name.get(name, ResolveResult(name=name))
        idx = min(self.call_count, len(self.results) - 1)
        result = self.results[idx]
        self.call_count += 1
        return result


@dataclass
class FakeTaskClient:
    state: int = job_pb2.TASK_STATE_RUNNING
    current_attempts: list[int] = field(default_factory=lambda: [7])

    def task_status(self, task_name: JobName, *, deadline: timing.Deadline | None = None) -> TaskStatus:
        assert task_name.task_index == 0
        attempt = self.current_attempts.pop(0) if len(self.current_attempts) > 1 else self.current_attempts[0]
        return task_status_from_proto(
            job_pb2.TaskStatus(
                task_id=task_name.to_wire(),
                state=self.state,
                current_attempt_id=attempt,
                attempts=[
                    job_pb2.TaskAttempt(attempt_id=attempt, attempt_uid=f"coordinator-{attempt}", state=self.state)
                ],
            )
        )


@dataclass
class FakeContext:
    registry: FakeRegistry = field(default_factory=FakeRegistry)
    resolver: FakeResolver = field(default_factory=FakeResolver)
    client: FakeTaskClient = field(default_factory=FakeTaskClient)


class FakeClock:
    def __init__(self) -> None:
        self.current = 0.0

    def monotonic(self) -> float:
        return self.current

    def sleep(self, interval: float) -> None:
        self.current += interval


@dataclass
class FakeExitHooks:
    callbacks: list[tuple[Callable[..., Any], tuple[Any, ...]]] = field(default_factory=list)

    def register(self, callback: Callable[..., Any], *args: Any) -> None:
        self.callbacks.append((callback, args))

    def run(self) -> None:
        for callback, args in self.callbacks:
            callback(*args)


@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    clock = FakeClock()
    monkeypatch.setattr(jax_init_module, "time", clock)
    monkeypatch.setattr(timing, "time", clock)
    return clock


@pytest.fixture(autouse=True)
def exit_hooks(monkeypatch: pytest.MonkeyPatch) -> FakeExitHooks:
    hooks = FakeExitHooks()
    monkeypatch.setattr(jax_init_module, "atexit", hooks)
    return hooks


def _make_job_info(
    task_index: int = 0,
    num_tasks: int = 1,
    attempt_id: int = 0,
    job_id: str = _DEFAULT_JOB_ID,
) -> JobInfo:
    job_name = JobName.from_string(f"{job_id}/{task_index}")
    return JobInfo(
        task_id=job_name,
        num_tasks=num_tasks,
        attempt_id=attempt_id,
        attempt_uid=COORDINATOR_UID if task_index == 0 else f"peer-{task_index}-{attempt_id}",
        advertise_host="10.0.0.1",
        controller_address="controller:8080",
        ports={},
    )


@pytest.fixture(autouse=True)
def _mock_compilation_cache_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """initialize_jax() always calls configure_jax_compilation_cache() first.

    Unmocked, that call resolves the real marin_prefix() on whatever host runs
    the test; on a host where it resolves a remote gs:// path, it permanently
    flips jax_persistent_cache_enable_xla_caches to "none" for the rest of the
    process (no test here restores it), breaking later compilation-cache
    tests. The tests below that exercise configure_jax_compilation_cache()
    directly call it through their own imported reference, which this
    module-attribute patch does not touch.
    """
    monkeypatch.setattr("iris.jax.init.configure_jax_compilation_cache", MagicMock())


@patch("jax.distributed.initialize")
@patch("iris.jax.init.iris_ctx")
@patch("iris.jax.init.get_job_info")
def test_initialize_jax_supervised_world_requires_job_context(
    mock_get_job_info: MagicMock,
    _mock_iris_ctx: MagicMock,
    mock_jax_init: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_get_job_info.return_value = None
    monkeypatch.setenv("IRIS_MULTIGPU_PROCESS_COUNT", "8")
    monkeypatch.setenv("IRIS_MULTIGPU_PROCESS_INDEX", "0")
    monkeypatch.setenv("IRIS_MULTIGPU_LOCAL_DEVICE_IDS", "0")

    with pytest.raises(RuntimeError, match="requires an Iris job context"):
        initialize_jax()

    mock_jax_init.assert_not_called()


@patch("jax.distributed.initialize")
@patch("iris.jax.init.iris_ctx")
@patch("iris.jax.init.get_job_info")
def test_initialize_jax_supervised_peer_times_out_without_coordinator(
    mock_get_job_info: MagicMock,
    mock_iris_ctx: MagicMock,
    mock_jax_init: MagicMock,
    fake_clock: FakeClock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_get_job_info.return_value = _make_job_info(task_index=0, num_tasks=1)
    monkeypatch.setenv("IRIS_MULTIGPU_PROCESS_COUNT", "8")
    monkeypatch.setenv("IRIS_MULTIGPU_PROCESS_INDEX", "3")
    monkeypatch.setenv("IRIS_MULTIGPU_LOCAL_DEVICE_IDS", "3")

    empty = ResolveResult(name=SCOPED_ENDPOINT_NAME, endpoints=[])
    fake_ctx = FakeContext(resolver=FakeResolver(results=[empty]))
    mock_iris_ctx.return_value = fake_ctx

    with pytest.raises(TimeoutError, match="Timed out"):
        initialize_jax(poll_timeout=0.1, poll_interval=0.01)

    mock_jax_init.assert_not_called()
    assert fake_clock.current == 0.1


@patch("jax.distributed.initialize")
@patch("iris.jax.init.iris_ctx")
@patch("iris.jax.init.get_job_info")
def test_initialize_jax_maps_supervised_global_rank_zero(
    mock_get_job_info: MagicMock,
    mock_iris_ctx: MagicMock,
    mock_jax_init: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    exit_hooks: FakeExitHooks,
) -> None:
    info = _make_job_info(
        task_index=0,
        num_tasks=2,
        attempt_id=3,
        job_id="/testuser/testroot/train-a",
    )
    info.ports = {"jax": 12345}
    mock_get_job_info.return_value = info
    fake_ctx = FakeContext()
    mock_iris_ctx.return_value = fake_ctx
    monkeypatch.setenv("IRIS_MULTIGPU_PROCESS_COUNT", "16")
    monkeypatch.setenv("IRIS_MULTIGPU_PROCESS_INDEX", "0")
    monkeypatch.setenv("IRIS_MULTIGPU_LOCAL_DEVICE_IDS", "0")

    initialize_jax(port=9999)

    expected_endpoint = f"jax_coordinator-{info.job_id.to_safe_token()}"
    assert fake_ctx.registry.registered == [(expected_endpoint, "10.0.0.1:12345")]
    assert fake_ctx.registry.metadata == {"jax_coordinator_attempt_uid": COORDINATOR_UID}
    jax_args, jax_options = mock_jax_init.call_args
    assert jax_args == ("10.0.0.1:12345", 16, 0)
    assert jax_options["local_device_ids"] == [0]
    assert jax_options["shutdown_timeout_seconds"] == 120
    exit_hooks.run()
    assert fake_ctx.registry.unregistered == ["endpoint-1"]


@patch("jax.distributed.initialize")
@patch("iris.jax.init.iris_ctx")
@patch("iris.jax.init.get_job_info")
def test_initialize_jax_multitask_rank_zero_registers_job_scoped_coordinator(
    mock_get_job_info: MagicMock,
    mock_iris_ctx: MagicMock,
    mock_jax_init: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info = _make_job_info(task_index=0, num_tasks=2, attempt_id=2, job_id="/testuser/testroot/train-a")
    info.ports = {"jax": 12345}
    mock_get_job_info.return_value = info
    fake_ctx = FakeContext()
    mock_iris_ctx.return_value = fake_ctx
    for name in (
        jax_init_module.IRIS_MULTIGPU_PROCESS_COUNT_ENV,
        jax_init_module.IRIS_MULTIGPU_PROCESS_INDEX_ENV,
        jax_init_module.IRIS_MULTIGPU_LOCAL_DEVICE_IDS_ENV,
    ):
        monkeypatch.delenv(name, raising=False)

    initialize_jax()

    expected_endpoint = f"jax_coordinator-{info.job_id.to_safe_token()}"
    assert (expected_endpoint, "10.0.0.1:12345") in fake_ctx.registry.registered
    assert all(name != "jax_coordinator" for name, _address in fake_ctx.registry.registered)
    jax_args, _jax_options = mock_jax_init.call_args
    assert jax_args == ("10.0.0.1:12345", 2, 0)


@patch("jax.distributed.initialize")
@patch("iris.jax.init.iris_ctx")
@patch("iris.jax.init.get_job_info")
def test_initialize_jax_maps_supervised_peer_global_rank_and_device(
    mock_get_job_info: MagicMock,
    mock_iris_ctx: MagicMock,
    mock_jax_init: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_get_job_info.return_value = _make_job_info(task_index=1, num_tasks=2, attempt_id=3)
    current = ResolveResult(
        name=SCOPED_ENDPOINT_NAME,
        endpoints=[
            ResolvedEndpoint(
                url="10.0.0.9:8476", actor_id="attempt-3", metadata={"jax_coordinator_attempt_uid": COORDINATOR_UID}
            )
        ],
    )
    fake_ctx = FakeContext(
        resolver=FakeResolver(
            results_by_name={
                SCOPED_ENDPOINT_NAME: current,
            }
        )
    )
    mock_iris_ctx.return_value = fake_ctx
    monkeypatch.setenv("IRIS_MULTIGPU_PROCESS_COUNT", "16")
    monkeypatch.setenv("IRIS_MULTIGPU_PROCESS_INDEX", "9")
    monkeypatch.setenv("IRIS_MULTIGPU_LOCAL_DEVICE_IDS", "1")

    initialize_jax()

    jax_args, jax_options = mock_jax_init.call_args
    assert jax_args == ("10.0.0.9:8476", 16, 9)
    assert jax_options["local_device_ids"] == [1]
    assert fake_ctx.registry.registered == []
    assert "jax_coordinator" not in fake_ctx.resolver.resolved_names


@patch("jax.distributed.initialize")
@patch("iris.jax.init.iris_ctx")
@patch("iris.jax.init.get_job_info")
def test_initialize_jax_peer_ignores_sibling_job_coordinator(
    mock_get_job_info: MagicMock,
    mock_iris_ctx: MagicMock,
    mock_jax_init: MagicMock,
) -> None:
    current_job = JobName.from_string("/testuser/testroot/train-a")
    sibling_job = JobName.from_string("/testuser/testroot/train-b")
    current_endpoint = f"jax_coordinator-{current_job.to_safe_token()}"
    sibling_endpoint = f"jax_coordinator-{sibling_job.to_safe_token()}"
    attempt_scoped_endpoint = f"{current_endpoint}-attempt-2"
    mock_get_job_info.return_value = _make_job_info(
        task_index=1,
        num_tasks=2,
        attempt_id=3,
        job_id=str(current_job),
    )
    fake_ctx = FakeContext(
        resolver=FakeResolver(
            results_by_name={
                current_endpoint: ResolveResult(
                    name=current_endpoint,
                    endpoints=[
                        ResolvedEndpoint(
                            url="10.0.0.1:8476",
                            actor_id="train-a",
                            metadata={"jax_coordinator_attempt_uid": COORDINATOR_UID},
                        )
                    ],
                ),
                sibling_endpoint: ResolveResult(
                    name=sibling_endpoint,
                    endpoints=[ResolvedEndpoint(url="10.0.0.2:8476", actor_id="train-b")],
                ),
                attempt_scoped_endpoint: ResolveResult(
                    name=attempt_scoped_endpoint,
                    endpoints=[ResolvedEndpoint(url="10.0.0.3:8476", actor_id="attempt-2")],
                ),
                "jax_coordinator": ResolveResult(
                    name="jax_coordinator",
                    endpoints=[ResolvedEndpoint(url="10.0.0.4:8476", actor_id="root")],
                ),
            }
        )
    )
    mock_iris_ctx.return_value = fake_ctx

    initialize_jax(poll_timeout=0)

    assert current_endpoint in fake_ctx.resolver.resolved_names
    assert sibling_endpoint not in fake_ctx.resolver.resolved_names
    assert attempt_scoped_endpoint not in fake_ctx.resolver.resolved_names
    assert "jax_coordinator" not in fake_ctx.resolver.resolved_names
    jax_args, _jax_options = mock_jax_init.call_args
    assert jax_args == ("10.0.0.1:8476", 2, 1)


@pytest.mark.parametrize("supervised", [False, True])
@patch("jax.distributed.initialize")
@patch("iris.jax.init.iris_ctx")
@patch("iris.jax.init.get_job_info")
def test_initialize_jax_retry_rejects_stale_coordinator(
    mock_get_job_info,
    mock_iris_ctx,
    mock_jax_init,
    monkeypatch,
    fake_clock,
    supervised,
) -> None:
    # Peer and coordinator attempt numbers differ after asymmetric failures.
    mock_get_job_info.return_value = _make_job_info(task_index=1, num_tasks=2, attempt_id=3)
    if supervised:
        monkeypatch.setenv("IRIS_MULTIGPU_PROCESS_COUNT", "8")
        monkeypatch.setenv("IRIS_MULTIGPU_PROCESS_INDEX", "5")
        monkeypatch.setenv("IRIS_MULTIGPU_LOCAL_DEVICE_IDS", "1")
    stale = ResolvedEndpoint(
        url="10.0.0.9:60119", actor_id="old", metadata={"jax_coordinator_attempt_uid": "coordinator-old"}
    )
    current = ResolvedEndpoint(
        url="10.0.0.9:54639", actor_id="new", metadata={"jax_coordinator_attempt_uid": COORDINATOR_UID}
    )
    mock_iris_ctx.return_value = FakeContext(
        resolver=FakeResolver(
            results=[
                ResolveResult(name=SCOPED_ENDPOINT_NAME, endpoints=[stale]),
                ResolveResult(name=SCOPED_ENDPOINT_NAME, endpoints=[stale, current]),
            ]
        )
    )

    initialize_jax(poll_timeout=1, poll_interval=0.01)

    args, _options = mock_jax_init.call_args
    assert args == ("10.0.0.9:54639", 8 if supervised else 2, 5 if supervised else 1)
    assert fake_clock.current > 0


@pytest.mark.parametrize("state", [job_pb2.TASK_STATE_PENDING, job_pb2.TASK_STATE_FAILED])
@patch("jax.distributed.initialize")
@patch("iris.jax.init.iris_ctx")
@patch("iris.jax.init.get_job_info")
def test_initialize_jax_does_not_join_inactive_coordinator(
    mock_get_job_info,
    mock_iris_ctx,
    mock_jax_init,
    fake_clock,
    state,
) -> None:
    mock_get_job_info.return_value = _make_job_info(task_index=1, num_tasks=2)
    endpoint = ResolvedEndpoint(
        url="10.0.0.9:60119", actor_id="old", metadata={"jax_coordinator_attempt_uid": COORDINATOR_UID}
    )
    mock_iris_ctx.return_value = FakeContext(
        resolver=FakeResolver(results=[ResolveResult(name=SCOPED_ENDPOINT_NAME, endpoints=[endpoint])]),
        client=FakeTaskClient(state=state),
    )
    with pytest.raises(TimeoutError):
        initialize_jax(poll_timeout=0.1, poll_interval=0.01)
    mock_jax_init.assert_not_called()
    assert fake_clock.current == 0.1


@patch("jax.distributed.initialize")
@patch("iris.jax.init.iris_ctx")
@patch("iris.jax.init.get_job_info")
def test_initialize_jax_peer_tracks_coordinator_retry(
    mock_get_job_info: MagicMock,
    mock_iris_ctx: MagicMock,
    mock_jax_init: MagicMock,
    fake_clock: FakeClock,
) -> None:
    mock_get_job_info.return_value = _make_job_info(task_index=1, num_tasks=2, attempt_id=3)
    current = ResolveResult(
        name=SCOPED_ENDPOINT_NAME,
        endpoints=[
            ResolvedEndpoint(
                url="10.0.0.9:8476", actor_id="attempt-5", metadata={"jax_coordinator_attempt_uid": "coordinator-5"}
            )
        ],
    )
    fake_ctx = FakeContext(
        client=FakeTaskClient(current_attempts=[4, 5]),
        resolver=FakeResolver(results_by_name={SCOPED_ENDPOINT_NAME: current}),
    )
    mock_iris_ctx.return_value = fake_ctx

    initialize_jax(poll_timeout=1, poll_interval=0.01)

    assert mock_jax_init.call_args.args == ("10.0.0.9:8476", 2, 1)
    assert fake_clock.current > 0


@contextmanager
def _isolated_jax_cache_config():
    """Restore ``jax.config`` and cache-related env vars around a test."""
    original_cache_dir = jax.config.jax_compilation_cache_dir
    original_enable_xla_caches = jax.config.jax_persistent_cache_enable_xla_caches
    jax.config.update("jax_compilation_cache_dir", None)
    try:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)
            os.environ.pop("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", None)
            os.environ.pop("XLA_FLAGS", None)
            os.environ.pop("IRIS_TASK_RESOURCES", None)
            # Off a real launch by default, so the autotune cache stays node-local
            # and never reaches for object storage.
            os.environ.pop(LAUNCH_PROVENANCE_ENV, None)
            _read_iris_resource_proto.cache_clear()
            yield
    finally:
        _read_iris_resource_proto.cache_clear()
        jax.config.update("jax_compilation_cache_dir", original_cache_dir)
        jax.config.update("jax_persistent_cache_enable_xla_caches", original_enable_xla_caches)


@contextmanager
def _gpu_task(tmp_path):
    """Present this process as an Iris GPU task with the scratch cache mount in place."""
    scratch_cache_dir = tmp_path / "scratch-cache"
    scratch_cache_dir.mkdir()
    os.environ["IRIS_TASK_RESOURCES"] = '{"device": {"gpu": {"count": 4, "variant": "GB200"}}}'
    _read_iris_resource_proto.cache_clear()
    with patch.object(jax_cache_module, "SCRATCH_CACHE_PATH", str(scratch_cache_dir)):
        yield scratch_cache_dir


def test_configure_compilation_cache_derives_from_marin_prefix() -> None:
    """With nothing set, the cache dir is ``marin_prefix()`` + subdir, written to env and jax.config."""
    with _isolated_jax_cache_config():
        with patch("iris.jax.compile_cache.marin_prefix", return_value="gs://marin-eu/marin/"):
            configure_jax_compilation_cache()

        assert os.environ["JAX_COMPILATION_CACHE_DIR"] == "gs://marin-eu/marin/compilation-cache"
        assert jax.config.jax_compilation_cache_dir == "gs://marin-eu/marin/compilation-cache"


@pytest.mark.parametrize("source", ["env", "jax_config"])
def test_configure_compilation_cache_keeps_explicit_dir(source: str) -> None:
    """An explicit cache dir (env var or jax.config) is preserved; the prefix default is not derived."""
    with _isolated_jax_cache_config():
        if source == "env":
            os.environ["JAX_COMPILATION_CACHE_DIR"] = "gs://explicit/cache"
        else:
            jax.config.update("jax_compilation_cache_dir", "gs://explicit/cache")

        configure_jax_compilation_cache()
        if source == "env":
            assert os.environ["JAX_COMPILATION_CACHE_DIR"] == "gs://explicit/cache"
        else:
            assert jax.config.jax_compilation_cache_dir == "gs://explicit/cache"
            assert "JAX_COMPILATION_CACHE_DIR" not in os.environ


@pytest.mark.parametrize("scheme", ["gs://", "s3://"])
def test_configure_compilation_cache_clears_xla_autotune_compile_option(scheme: str) -> None:
    """A remote cache dir clears the XLA compile option that would otherwise crash.

    Without the guard, JAX hands XLA's C++ debug_options a raw
    ``xla_gpu_per_fusion_autotune_cache_dir`` built from the remote URL, which
    XLA's `tsl::Env` cannot open (UNIMPLEMENTED: file system scheme not
    implemented). This drives JAX's own compile-options builder to confirm the
    field is empty after ``configure_jax_compilation_cache`` runs.
    """
    from jax._src import compiler as jax_compiler  # noqa: PLC0415

    with _isolated_jax_cache_config():
        with patch("iris.jax.compile_cache.marin_prefix", return_value=f"{scheme}marin-eu/marin/"):
            configure_jax_compilation_cache()

        options = jax_compiler.get_compile_options(num_replicas=1, num_partitions=1)
        assert options.executable_build_options.debug_options.xla_gpu_per_fusion_autotune_cache_dir == ""


def test_configure_compilation_cache_keeps_xla_autotune_for_local_dir() -> None:
    """A local cache dir leaves XLA's autotune sub-cache derivation untouched."""
    from jax._src import compiler as jax_compiler  # noqa: PLC0415

    with _isolated_jax_cache_config():
        with patch("iris.jax.compile_cache.marin_prefix", return_value="/mnt/local/marin/"):
            configure_jax_compilation_cache()

        options = jax_compiler.get_compile_options(num_replicas=1, num_partitions=1)
        assert options.executable_build_options.debug_options.xla_gpu_per_fusion_autotune_cache_dir != ""


def test_configure_compilation_cache_keeps_explicit_xla_autotune_setting() -> None:
    """An explicit JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES env var is not overridden."""
    with _isolated_jax_cache_config():
        original = jax.config.jax_persistent_cache_enable_xla_caches
        os.environ["JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"] = "all"
        with patch("iris.jax.compile_cache.marin_prefix", return_value="s3://marin-eu/marin/"):
            configure_jax_compilation_cache()

        # We never call jax.config.update for this setting when the env var is
        # already present, so jax.config keeps whatever it already had; the env
        # var itself (which JAX reads directly) is left as the caller set it.
        assert jax.config.jax_persistent_cache_enable_xla_caches == original
        assert os.environ["JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"] == "all"


def test_remote_cache_points_xla_autotune_at_the_node_mount(tmp_path) -> None:
    """A GPU task with a remote JAX cache autotunes into the node-local mount."""
    with _isolated_jax_cache_config(), _gpu_task(tmp_path) as scratch_cache_dir:
        os.environ["XLA_FLAGS"] = "--xla_gpu_enable_command_buffer="
        with patch("iris.jax.compile_cache.marin_prefix", return_value="s3://marin-eu/marin/"):
            configure_jax_compilation_cache()

        autotune_dir = f"{scratch_cache_dir}/xla/per-fusion-autotune"
        assert f"--xla_gpu_per_fusion_autotune_cache_dir={autotune_dir}" in os.environ["XLA_FLAGS"].split()
        # The pre-existing flag survives; XLA_FLAGS is additive, not replaced.
        assert "--xla_gpu_enable_command_buffer=" in os.environ["XLA_FLAGS"].split()
        assert os.path.isdir(autotune_dir)


def test_remote_cache_leaves_xla_flags_alone_without_gpus(tmp_path) -> None:
    """A TPU or CPU jaxlib aborts on an unknown --xla_gpu flag, so never set one there."""
    with _isolated_jax_cache_config(), _gpu_task(tmp_path):
        os.environ["IRIS_TASK_RESOURCES"] = '{"device": {"tpu": {"count": 4, "variant": "v5p-8"}}}'
        _read_iris_resource_proto.cache_clear()
        with patch("iris.jax.compile_cache.marin_prefix", return_value="s3://marin-eu/marin/"):
            configure_jax_compilation_cache()

        assert "XLA_FLAGS" not in os.environ


@pytest.mark.parametrize("mount", ["missing", "file-shadowed"])
def test_remote_cache_skips_the_autotune_flag_when_the_mount_is_unusable(tmp_path, mount) -> None:
    """No mount, or a file where the autotune dir belongs: skip the flag, don't abort JAX init."""
    with _isolated_jax_cache_config(), _gpu_task(tmp_path) as scratch_cache_dir:
        if mount == "missing":
            scratch_cache_path = str(tmp_path / "never-mounted")
        else:
            (scratch_cache_dir / "xla").write_bytes(b"")
            scratch_cache_path = str(scratch_cache_dir)
        with patch.object(jax_cache_module, "SCRATCH_CACHE_PATH", scratch_cache_path):
            with patch("iris.jax.compile_cache.marin_prefix", return_value="s3://marin-eu/marin/"):
                configure_jax_compilation_cache()

        assert "XLA_FLAGS" not in os.environ


@pytest.mark.parametrize(
    "xla_flags",
    ["--xla_gpu_per_fusion_autotune_cache_dir=/mnt/elsewhere", "--xla_gpu_per_fusion_autotune_cache_dir /mnt/elsewhere"],
)
def test_remote_cache_keeps_an_explicit_xla_autotune_dir(tmp_path, xla_flags) -> None:
    """An operator-chosen autotune directory wins over the node mount."""
    with _isolated_jax_cache_config(), _gpu_task(tmp_path):
        os.environ["XLA_FLAGS"] = f'--xla_dump_hlo_module_re="a  b" {xla_flags}'
        with patch("iris.jax.compile_cache.marin_prefix", return_value="s3://marin-eu/marin/"):
            configure_jax_compilation_cache()

        assert os.environ["XLA_FLAGS"] == f'--xla_dump_hlo_module_re="a  b" {xla_flags}'


def test_launch_provenance_mirrors_the_autotune_cache_to_object_storage(tmp_path) -> None:
    """Task 0 hands its node-local autotune directory to the remote uploader."""
    calls: list[tuple[str, str]] = []
    root = "gs://cache/worker-day"

    with (
        _isolated_jax_cache_config(),
        _gpu_task(tmp_path) as scratch_cache_dir,
        patch.object(jax_cache_module.Timestamp, "now", return_value=_AUTOTUNE_TEST_NOW),
    ):
        os.environ[LAUNCH_PROVENANCE_ENV] = "{}"
        with (
            patch.object(
                jax_cache_module,
                "sync_file_set_cache",
                lambda selected_root, local: calls.append((selected_root, local)),
            ),
            patch.object(jax_cache_module, "_file_set_cache_root", return_value=root),
            patch.object(jax_cache_module, "get_job_info", return_value=_make_job_info(task_index=0, num_tasks=8)),
            patch("iris.jax.compile_cache.marin_prefix", return_value="s3://marin-eu/marin/"),
        ):
            configure_jax_compilation_cache()

    autotune_dir = f"{scratch_cache_dir}/xla-per-fusion-autotune-{_AUTOTUNE_TEST_DAY}"
    assert calls == [(root, autotune_dir)]


@pytest.mark.parametrize("xla_flags", [_DISABLED_AUTOTUNE_FLAG, "--xla_gpu_autotune_level 0"])
def test_disabled_autotuning_fetches_without_publishing_host_leftovers(tmp_path, xla_flags) -> None:
    root = str(tmp_path / "remote")
    seed = tmp_path / "seed"
    writer = FineStoreDirectory(root, str(seed))
    (seed / "cached.textproto").write_bytes(b"tuned")
    writer.close()

    with (
        _isolated_jax_cache_config(),
        _gpu_task(tmp_path) as scratch_cache_dir,
        patch.object(jax_cache_module.Timestamp, "now", return_value=_AUTOTUNE_TEST_NOW),
    ):
        os.environ[LAUNCH_PROVENANCE_ENV] = "{}"
        os.environ["XLA_FLAGS"] = xla_flags
        autotune_dir = scratch_cache_dir / f"xla-per-fusion-autotune-{_AUTOTUNE_TEST_DAY}"
        autotune_dir.mkdir(parents=True)
        (autotune_dir / "leftover.textproto").write_bytes(b"old")
        with (
            patch.object(jax_cache_module, "_file_set_cache_root", return_value=root),
            patch.object(jax_cache_module, "FineStoreDirectory", side_effect=AssertionError("uploader started")),
            patch("iris.jax.compile_cache.marin_prefix", return_value="s3://marin-eu/marin/"),
        ):
            configure_jax_compilation_cache()
        assert (autotune_dir / "cached.textproto").read_bytes() == b"tuned"

    assert fetch_file_set(root, str(tmp_path / "reloaded")) == {"cached.textproto"}


def test_non_primary_task_fetches_without_uploading_autotune_cache(tmp_path) -> None:
    """Each task warms its node-local cache, while only task 0 uploads changes."""
    fetches: list[tuple[str, str]] = []
    uploads: list[tuple[str, str]] = []
    root = "gs://cache/worker-day"

    with (
        _isolated_jax_cache_config(),
        _gpu_task(tmp_path) as scratch_cache_dir,
        patch.object(jax_cache_module.Timestamp, "now", return_value=_AUTOTUNE_TEST_NOW),
    ):
        os.environ[LAUNCH_PROVENANCE_ENV] = "{}"
        with (
            patch.object(
                jax_cache_module,
                "fetch_file_set_cache",
                lambda selected_root, local: fetches.append((selected_root, local)),
            ),
            patch.object(
                jax_cache_module,
                "sync_file_set_cache",
                lambda selected_root, local: uploads.append((selected_root, local)),
            ),
            patch.object(jax_cache_module, "_file_set_cache_root", return_value=root),
            patch.object(jax_cache_module, "get_job_info", return_value=_make_job_info(task_index=3, num_tasks=8)),
            patch("iris.jax.compile_cache.marin_prefix", return_value="s3://marin-eu/marin/"),
        ):
            configure_jax_compilation_cache()

    autotune_dir = f"{scratch_cache_dir}/xla-per-fusion-autotune-{_AUTOTUNE_TEST_DAY}"
    assert fetches == [(root, autotune_dir)]
    assert uploads == []


@pytest.mark.parametrize(
    ("process_index", "expected_fetches"),
    [(8, 1), (9, 0)],
    ids=["local-leader", "other-local-rank"],
)
def test_multigpu_task_fetches_autotune_cache_once_per_node(tmp_path, process_index, expected_fetches) -> None:
    fetches: list[tuple[str, str]] = []
    uploads: list[tuple[str, str]] = []

    with (
        _isolated_jax_cache_config(),
        _gpu_task(tmp_path) as scratch_cache_dir,
        patch.object(jax_cache_module.Timestamp, "now", return_value=_AUTOTUNE_TEST_NOW),
    ):
        os.environ[LAUNCH_PROVENANCE_ENV] = "{}"
        os.environ[jax_cache_module.IRIS_MULTIGPU_PROCESS_COUNT_ENV] = "16"
        os.environ[jax_cache_module.IRIS_MULTIGPU_PROCESS_INDEX_ENV] = str(process_index)
        with (
            patch.object(jax_cache_module, "fetch_file_set_cache", lambda root, local: fetches.append((root, local))),
            patch.object(jax_cache_module, "sync_file_set_cache", lambda root, local: uploads.append((root, local))),
            patch.object(jax_cache_module, "_file_set_cache_root", return_value="gs://cache/worker-day"),
            patch.object(jax_cache_module, "get_job_info", return_value=_make_job_info(task_index=1, num_tasks=2)),
            patch("iris.jax.compile_cache.marin_prefix", return_value="s3://marin-eu/marin/"),
        ):
            configure_jax_compilation_cache()
            configured_xla_flags = os.environ["XLA_FLAGS"]

    autotune_dir = f"{scratch_cache_dir}/xla-per-fusion-autotune-{_AUTOTUNE_TEST_DAY}/process-{process_index}"
    assert f"--xla_gpu_per_fusion_autotune_cache_dir={autotune_dir}" in configured_xla_flags.split()
    assert len(fetches) == expected_fetches
    assert uploads == []


def test_autotune_cache_stays_node_local_without_a_launch_provenance(tmp_path) -> None:
    """Off a real launch (no MARIN_PROVENANCE), the autotune cache never reaches object storage."""
    calls: list = []

    with _isolated_jax_cache_config(), _gpu_task(tmp_path):
        with (
            patch.object(jax_cache_module, "sync_file_set_cache", lambda *args: calls.append(args)),
            patch("iris.jax.compile_cache.marin_prefix", return_value="s3://marin-eu/marin/"),
        ):
            configure_jax_compilation_cache()

    assert calls == []


@pytest.mark.parametrize("xla_flags", ["", _DISABLED_AUTOTUNE_FLAG])
@pytest.mark.parametrize("cache_error", [OSError("unavailable"), BlobCorruptionError("corrupt")])
def test_autotune_file_set_fetch_failure_does_not_block_startup(tmp_path, caplog, xla_flags, cache_error) -> None:
    root = str(tmp_path / "remote")
    seed = tmp_path / "seed"
    writer = FineStoreDirectory(root, str(seed))
    (seed / "cached.textproto").write_bytes(b"tuned")
    writer.close()

    with (
        _isolated_jax_cache_config(),
        _gpu_task(tmp_path) as scratch_cache_dir,
        patch.object(jax_cache_module.Timestamp, "now", return_value=_AUTOTUNE_TEST_NOW),
    ):
        os.environ[LAUNCH_PROVENANCE_ENV] = "{}"
        os.environ["XLA_FLAGS"] = xla_flags
        with (
            patch.object(jax_cache_module, "_file_set_cache_root", return_value=root),
            patch.object(fileset_module, "ReadView", side_effect=cache_error),
            patch("iris.jax.compile_cache.marin_prefix", return_value="s3://marin-eu/marin/"),
            caplog.at_level("WARNING", logger="iris.jax.compile_cache"),
        ):
            configure_jax_compilation_cache()
        assert "--xla_gpu_per_fusion_autotune_cache_dir=" in os.environ["XLA_FLAGS"]
        assert (scratch_cache_dir / f"xla-per-fusion-autotune-{_AUTOTUNE_TEST_DAY}").is_dir()
        assert any(
            record.name == "iris.jax.compile_cache" and record.levelno == logging.WARNING for record in caplog.records
        )


@pytest.mark.parametrize("xla_flags", ["", _DISABLED_AUTOTUNE_FLAG])
def test_oversized_autotune_snapshot_does_not_block_startup(tmp_path, caplog, xla_flags) -> None:
    root = str(tmp_path / "remote")
    seed = tmp_path / "seed"
    writer = FineStoreDirectory(root, str(seed))
    (seed / "a.textproto").write_bytes(b"one")
    (seed / "b.textproto").write_bytes(b"two")
    writer.close()

    with (
        _isolated_jax_cache_config(),
        _gpu_task(tmp_path) as scratch_cache_dir,
        patch.object(jax_cache_module.Timestamp, "now", return_value=_AUTOTUNE_TEST_NOW),
    ):
        os.environ[LAUNCH_PROVENANCE_ENV] = "{}"
        os.environ["XLA_FLAGS"] = xla_flags
        with (
            patch.object(jax_cache_module, "_file_set_cache_root", return_value=root),
            patch.object(
                jax_cache_module,
                "_XLA_AUTOTUNE_FETCH_LIMITS",
                FileSetFetchLimits(max_files=1, max_bytes=100, timeout=60),
            ),
            patch("iris.jax.compile_cache.marin_prefix", return_value="s3://marin-eu/marin/"),
            caplog.at_level("WARNING", logger="finestore.fileset"),
        ):
            configure_jax_compilation_cache()

        local = scratch_cache_dir / f"xla-per-fusion-autotune-{_AUTOTUNE_TEST_DAY}"
        assert len(list(local.glob("*.textproto"))) == 1
        assert any(
            record.name == "finestore.fileset" and record.levelno == logging.WARNING and root in record.getMessage()
            for record in caplog.records
        )

    assert fetch_file_set(root, str(tmp_path / "reloaded")) == {"a.textproto", "b.textproto"}


def test_autotune_local_directory_is_shared_by_builds_and_old_days_reclaimed(tmp_path) -> None:
    with (
        _isolated_jax_cache_config(),
        _gpu_task(tmp_path) as scratch_cache_dir,
        patch.object(jax_cache_module.Timestamp, "now", return_value=_AUTOTUNE_TEST_NOW),
    ):
        with (
            patch.object(jax_cache_module, "_file_set_cache_root", return_value=None),
            patch("iris.jax.compile_cache.marin_prefix", return_value="s3://marin-eu/marin/"),
        ):
            for tree_hash in ("build-a", "build-b"):
                os.environ[LAUNCH_PROVENANCE_ENV] = Provenance(
                    tree_hash=tree_hash, base_commit="base", dirty=False, branch=None, built_by=None
                ).to_json()
                os.environ["XLA_FLAGS"] = _DISABLED_AUTOTUNE_FLAG
                configure_jax_compilation_cache()
                expected = scratch_cache_dir / f"xla-per-fusion-autotune-{_AUTOTUNE_TEST_DAY}"
                assert f"--xla_gpu_per_fusion_autotune_cache_dir={expected}" in os.environ["XLA_FLAGS"].split()

        local = scratch_cache_dir / f"xla-per-fusion-autotune-{_AUTOTUNE_TEST_DAY}"
        assert local.is_dir()

        old = scratch_cache_dir / "xla-per-fusion-autotune-2026-11-24"
        old.mkdir()
        old_file = old / "stale.textproto"
        old_file.write_bytes(b"old")
        active_file = local / "active.textproto"
        active_file.write_bytes(b"active")
        os.utime(old_file, (100, 100))
        os.utime(old, (100, 100))
        os.utime(active_file, (950, 950))

        assert (
            reclaim_cache(tmp_path, max_age=timing.Duration.from_seconds(500), now=timing.Timestamp.from_seconds(1_000))
            == 1
        )
        assert not old.exists()
        assert active_file.read_bytes() == b"active"


@pytest.mark.parametrize(
    ("minutes_from_midnight", "cache_day"),
    [(-1, "2026-12-01"), (14, "2026-12-01"), (15, _AUTOTUNE_TEST_DAY)],
)
def test_autotune_cache_day_rolls_over_after_grace(minutes_from_midnight, cache_day) -> None:
    midnight = timing.Timestamp.from_ms(1796169600000)
    now = midnight.add_ms(minutes_from_midnight * 60_000)

    assert jax_cache_module._autotune_cache_day(now) == cache_day


def test_autotune_cache_fetches_only_the_worker_day(tmp_path) -> None:
    remote_parent = tmp_path / "remote"
    cache_day = _AUTOTUNE_TEST_DAY
    for day, name in (("2026-12-01", "old.textproto"), (cache_day, "recent.textproto")):
        seed = tmp_path / f"seed-{day}"
        writer = FineStoreDirectory(str(remote_parent / day), str(seed))
        (seed / name).write_bytes(day.encode())
        writer.close()

    with patch.object(jax_cache_module, "marin_temp_bucket", return_value=str(remote_parent)):
        root = jax_cache_module._file_set_cache_root(jax_cache_module._XLA_AUTOTUNE_REMOTE_PREFIX, cache_day)
        assert root is not None
        jax_cache_module.fetch_file_set_cache(root, str(tmp_path / "local"))

    assert (tmp_path / "local" / "recent.textproto").read_bytes() == cache_day.encode()
    assert not (tmp_path / "local" / "old.textproto").exists()


def test_explicit_remote_cache_dir_still_gets_the_xla_guard(tmp_path) -> None:
    """The remote-URL guard follows the cache dir, not who set it.

    An explicitly configured ``gs://``/``s3://`` cache dir used to skip the
    guard entirely, so JAX handed XLA a URL and the first compile died with
    "UNIMPLEMENTED: File system scheme not implemented".
    """
    from jax._src import compiler as jax_compiler  # noqa: PLC0415

    with _isolated_jax_cache_config(), _gpu_task(tmp_path) as scratch_cache_dir:
        os.environ["JAX_COMPILATION_CACHE_DIR"] = "s3://explicit/cache"
        configure_jax_compilation_cache()

        options = jax_compiler.get_compile_options(num_replicas=1, num_partitions=1)
        # Not `== ""`: jaxlib folds XLA_FLAGS into the same field, and whether it
        # has already parsed them depends on what ran earlier in the process. The
        # invariant is that XLA is never handed a URL.
        assert "://" not in options.executable_build_options.debug_options.xla_gpu_per_fusion_autotune_cache_dir
        autotune_dir = f"{scratch_cache_dir}/xla/per-fusion-autotune"
        assert f"--xla_gpu_per_fusion_autotune_cache_dir={autotune_dir}" in os.environ["XLA_FLAGS"]


def test_xla_autotune_directory_does_not_change_the_compilation_cache_key() -> None:
    """Node-local autotune paths must share the remote compilation cache."""
    from jax._src import cache_key, compiler  # noqa: PLC0415

    lowered = jax.jit(lambda value: value + 1).lower(1)
    module = lowered.compiler_ir(dialect="stablehlo")
    devices = np.asarray(jax.devices(), dtype=object)
    backend = jax.devices()[0].client

    def compilation_cache_key(autotune_dir: str) -> str:
        options = compiler.get_compile_options(num_replicas=1, num_partitions=1)
        options.executable_build_options.debug_options.xla_gpu_per_fusion_autotune_cache_dir = autotune_dir
        xla_flags = f"{jax_cache_module._XLA_AUTOTUNE_CACHE_DIR_FLAG}={autotune_dir}"
        with patch.dict(os.environ, {"XLA_FLAGS": xla_flags}):
            return cache_key.get(module, devices, options, backend)

    assert compilation_cache_key("/cache/node-a") == compilation_cache_key("/cache/node-b")
