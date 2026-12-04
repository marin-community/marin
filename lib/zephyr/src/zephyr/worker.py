# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Worker actor for Zephyr pipelines."""

import logging
import threading
import time
import traceback
import uuid
from collections import defaultdict
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime

from fray.actor import ActorFuture, ActorHandle, current_actor
from iris.cluster.client.job_info import get_job_info
from rigging.timing import ExponentialBackoff, RateLimiter

from zephyr import counters as stage_counters
from zephyr.coordinator import DEFAULT_HEARTBEAT_TIMEOUT, CoordinatorUnreachable, PullStatus, PullTask
from zephyr.stage_io import ShardTask, StageRunner, TaskResult, ZephyrTaskResources
from zephyr.stats import (
    WORKER_STATS_INTERVAL,
    ZEPHYR_WORKER_MEM_CURRENT_KEY,
    StatsConfig,
    StatsWriter,
    ZephyrShuffleStat,
    ZephyrWorkerStatStatus,
    _push_iris_task_status,
)
from zephyr.worker_context import (
    CounterEntry,
    CounterKey,
    CounterSnapshot,
    RunnerSnapshot,
    ShardProgress,
    counters_by_name,
    merge_counter_entries,
)

logger = logging.getLogger(__name__)

# Slice for polling a pending coordinator RPC: short enough to stay responsive to
# shutdown, long enough not to spin. The warn thresholds bound how long a coordinator
# can stay silent before the worker says so.
RPC_POLL_INTERVAL = 0.5
REGISTER_WARN_AFTER = 60.0
PULL_TASK_WARN_AFTER = 30.0


@dataclass
class _ActiveShard:
    runner: StageRunner
    task: ShardTask
    execution_id: str
    start_time: float
    attempt: int
    stage_generation: int
    attempt_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    last_counters: dict[CounterKey, CounterEntry] = field(default_factory=dict)


def _counter_values(counters: dict[CounterKey, CounterEntry]) -> dict[str, int | float]:
    return {name: entry.value for name, entry in counters_by_name(counters.items()).items()}


def _shard_progress(active: _ActiveShard, snapshot: RunnerSnapshot, now: float) -> ShardProgress:
    progress = snapshot.input_progress
    return ShardProgress(
        stage_generation=active.stage_generation,
        attempt=active.attempt,
        elapsed_seconds=max(0, now - active.start_time),
        records_in=int(
            snapshot.counters.get(
                CounterKey(None, stage_counters.RECORDS_IN),
                CounterEntry(progress.completed if progress is not None else 0),
            ).value
        ),
        input_rows_completed=progress.completed if progress is not None else None,
        input_rows_total=progress.total if progress is not None else None,
    )


def _format_worker_status_md(active_tasks: int, stage: str) -> tuple[str, str]:
    """Return worker status text, or two idle values when no task is active."""
    if active_tasks == 0 or not stage:
        return "idle", "idle"
    summary = f"**{stage}** — {active_tasks} task(s)"
    detail = "  \n".join([f"**Stage**: {stage}", f"**Active tasks**: {active_tasks}"])
    return detail, summary


def attempt_worker_id(group_name: str, index: int, attempt_id: int) -> str:
    """Iris can start a new attempt of a lost worker task while the old attempt
    still runs. The attempt number keeps their IDs apart, so each process has
    its own liveness and the coordinator requeues a dead attempt's shards.
    """
    return f"{group_name}-{index}-a{attempt_id}"


class ZephyrWorker:
    """Long-lived worker actor with a single poll loop and per-task threads.

    The worker registers once with the coordinator, then loops: polls with its
    current available ``ZephyrTaskResources``, spins off a thread per dispatched task,
    and immediately polls again. The coordinator dispatches when the worker's
    available resources can fit the next task's cost; otherwise it returns
    NO_WORK_BACKOFF.
    """

    def __init__(
        self,
        coordinator_handle: ActorHandle,
        stage_runner_factory: Callable[[], StageRunner],
        total_resources: ZephyrTaskResources,
        stats_config: StatsConfig | None = None,
        *,
        heartbeat_timeout: float = DEFAULT_HEARTBEAT_TIMEOUT,
    ):
        self._coordinator = coordinator_handle
        self._stage_runner_factory = stage_runner_factory
        self._shutdown_event = threading.Event()
        self._counter_generation = 0
        self._last_reported_counters: dict[str, dict[CounterKey, CounterEntry]] = {}
        self._active_shards: list[_ActiveShard] = []

        # Resource pool: each accepted task deducts its cost and restores it on
        # completion. The coordinator gates dispatch on the available amount,
        # so the pool implicitly limits concurrency.
        self._available: ZephyrTaskResources = total_resources
        self._resources_lock = threading.Lock()
        # Set by task threads on completion so the poll loop wakes early.
        self._task_completed_event = threading.Event()

        # Throttle Iris status pushes; the heartbeat loop ticks faster than
        # the UI needs to refresh.
        self._iris_status_limiter = RateLimiter(interval_seconds=10.0)

        # Capture actor context while ContextVar is still set (child threads
        # in Python <3.12 don't inherit it).
        self._actor_ctx = current_actor()
        self._host_shutdown_event = self._actor_ctx.shutdown_event
        job_info = get_job_info()
        self._job_id = str(job_info.job_id) if job_info is not None else ""
        self._task_id = job_info.task_id.to_wire() if job_info is not None else ""
        self._worker_id = attempt_worker_id(
            self._actor_ctx.group_name, self._actor_ctx.index, job_info.attempt_id if job_info is not None else 0
        )
        self._actor_handle = self._actor_ctx.handle
        self._stats_writer = StatsWriter.connect(stats_config)

        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            args=(coordinator_handle, WORKER_STATS_INTERVAL),
            kwargs={"heartbeat_timeout": heartbeat_timeout},
            daemon=True,
            name=f"zephyr-hb-{self._worker_id}",
        )
        self._heartbeat_thread.start()

        self._poll_thread = threading.Thread(
            target=self._poll_loop,
            daemon=True,
            name=f"zephyr-poll-{self._worker_id}",
        )
        self._poll_thread.start()

    def _stopping(self) -> bool:
        """True once this worker, or the actor hosting it, has been told to stop."""
        if self._shutdown_event.is_set():
            return True
        return self._host_shutdown_event is not None and self._host_shutdown_event.is_set()

    def _register(self) -> bool:
        """Register with the coordinator.

        Returns True once registration lands, False if this worker is told to stop
        first. Blocks for as long as registration takes.
        """
        # Wait on the outstanding request rather than re-send it. A busy coordinator
        # answers late, and a client-side deadline would turn that delay into a second
        # registration -- register_worker requeues a worker's in-flight tasks whenever
        # it sees a known worker_id, so a duplicate from a live worker would hand a
        # shard it is still running to somebody else. Only a failed RPC starts a new
        # request.
        #
        # Unbounded on purpose: returning exits the poll loop, and iris records that
        # clean exit as a successful task and never replaces the worker.
        backoff = ExponentialBackoff(initial=1.0, maximum=30.0)
        future: ActorFuture | None = None
        request_start = 0.0
        warned = False

        while not self._stopping():
            try:
                if future is None:
                    future = self._coordinator.register_worker.remote(self._worker_id, self._actor_handle, self._task_id)
                    request_start = time.monotonic()
                    warned = False
                future.result(timeout=RPC_POLL_INTERVAL)
            except TimeoutError:
                elapsed = time.monotonic() - request_start
                if elapsed > REGISTER_WARN_AFTER and not warned:
                    logger.warning("[%s] Waiting to register with the coordinator (%.0fs)", self._worker_id, elapsed)
                    warned = True
                continue
            except Exception as e:
                logger.warning("[%s] register_worker failed (%s), retrying", self._worker_id, e)
                future = None
                self._shutdown_event.wait(timeout=backoff.next_interval())
                continue

            return True

        logger.info("[%s] Told to stop before registration completed", self._worker_id)
        return False

    def _poll_loop(self) -> None:
        """Single poll loop: requests tasks from the coordinator using current available resources.

        Registers once with the coordinator, then loops: polls with available CPU and
        memory, spins off a thread per dispatched task, and immediately polls again.
        At stage boundaries, the loop sleeps briefly and then polls again.
        """
        logger.info("[%s] Poll loop starting", self._worker_id)
        if not self._register():
            self._stats_writer.close()
            return

        backoff = ExponentialBackoff(initial=0.1, maximum=5.0)
        in_flight_threads: list[threading.Thread] = []
        future: ActorFuture | None = None
        future_start = 0.0
        warned = False

        while not self._shutdown_event.is_set():
            # Prune finished threads to avoid unbounded growth.
            in_flight_threads = [t for t in in_flight_threads if t.is_alive()]

            with self._resources_lock:
                avail = self._available

            # If no resources are available, skip the coordinator round-trip and
            # wait for a task to finish freeing capacity.
            if avail.cpu == 0 and avail.memory == 0:
                self._task_completed_event.wait(timeout=backoff.next_interval())
                self._task_completed_event.clear()
                continue

            # Short timeout keeps the thread responsive to shutdown without
            # killing it on slow coordinator deserialization.
            try:
                if future is None:
                    future = self._coordinator.pull_task.remote(self._worker_id, avail)
                    future_start = time.monotonic()
                    warned = False
                response = future.result(timeout=RPC_POLL_INTERVAL)
            except TimeoutError:
                elapsed = time.monotonic() - future_start
                if elapsed > PULL_TASK_WARN_AFTER and not warned:
                    logger.warning("[%s] Waiting for pull_task response (%.0fs)", self._worker_id, elapsed)
                    warned = True
                continue
            except Exception as e:
                logger.info("[%s] pull_task failed (coordinator may be dead): %s", self._worker_id, e)
                break

            future = None
            status, work = response

            if status == PullStatus.SHUTDOWN:
                logger.info("[%s] Received SHUTDOWN from coordinator", self._worker_id)
                break

            if status != PullStatus.RUN_TASK:
                # Sleep until resources become free or new tasks arrive.
                wait = backoff.next_interval()
                self._task_completed_event.wait(timeout=wait)
                self._task_completed_event.clear()
                continue

            backoff.reset()
            assert work is not None

            runner = self._stage_runner_factory()
            active_shard = _ActiveShard(
                runner=runner,
                task=work.task,
                execution_id=work.execution_id,
                start_time=time.monotonic(),
                attempt=work.attempt,
                stage_generation=work.stage_generation,
            )
            with self._resources_lock:
                self._available = self._available - work.task.cost
                self._active_shards.append(active_shard)
                self._stats_writer.emit_worker_stat(
                    work.task.stage_name,
                    work.task.shard_idx,
                    work.execution_id,
                    ZephyrWorkerStatStatus.START,
                    active_shard.start_time,
                    {},
                    active_shard.attempt_id,
                )
            t = threading.Thread(
                target=self._task_thread,
                args=(work, active_shard),
                daemon=True,
                name=f"zephyr-task-{self._worker_id}-s{work.task.shard_idx}",
            )
            in_flight_threads.append(t)
            t.start()

        # Drain in-flight tasks before deregistering.
        for t in in_flight_threads:
            t.join()
        self._stats_writer.close()

        logger.info("[%s] Poll loop exiting", self._worker_id)
        with suppress(Exception):
            self._coordinator.deregister_worker.remote(self._worker_id).result(timeout=10.0)

        self._shutdown_event.set()
        if self._host_shutdown_event is not None:
            self._host_shutdown_event.set()

    def _task_thread(
        self,
        work: PullTask,
        active_shard: _ActiveShard,
    ) -> None:
        """Execute one shard task, report the result, and restore task.cost to the pool."""
        task_start = active_shard.start_time
        task = work.task
        runner = active_shard.runner
        try:
            try:
                result, task_counters = self._execute_shard(task, work.chunk_prefix, work.execution_id, runner)
            except Exception:
                self._finish_active_shard(active_shard, ZephyrWorkerStatStatus.FAILED, runner.live_snapshot().counters)
                raise
            self._finish_active_shard(active_shard, ZephyrWorkerStatStatus.END, task_counters)
            logger.info("[%s] Shard %d done in %.2fs", self._worker_id, task.shard_idx, time.monotonic() - task_start)
            # Block until coordinator records result — prevents _in_flight races.
            with self._resources_lock:
                counter_generation = self._next_counter_generation_locked()
            self._coordinator.report_result.remote(
                self._worker_id,
                work.execution_id,
                task.shard_idx,
                work.attempt,
                result,
                CounterSnapshot(counters=dict(task_counters), generation=counter_generation),
                work.stage_generation,
            ).result()
        except Exception:
            logger.error("Worker %s error on shard %d", self._worker_id, task.shard_idx, exc_info=True)
            self._coordinator.report_error.remote(
                self._worker_id,
                work.execution_id,
                task.shard_idx,
                work.attempt,
                traceback.format_exc(),
                work.stage_generation,
            ).result()
        finally:
            with self._resources_lock:
                self._available = self._available + task.cost
            self._task_completed_event.set()

    def _finish_active_shard(
        self,
        active_shard: _ActiveShard,
        status: ZephyrWorkerStatStatus,
        counters: dict[CounterKey, CounterEntry],
    ) -> None:
        with self._resources_lock:
            if not counters:
                counters = active_shard.last_counters
            self._report_shuffle_sizes(active_shard, counters)
            self._stats_writer.emit_worker_stat(
                active_shard.task.stage_name,
                active_shard.task.shard_idx,
                active_shard.execution_id,
                status,
                active_shard.start_time,
                _counter_values(counters),
                active_shard.attempt_id,
            )
            self._active_shards.remove(active_shard)

    def _report_worker_iris_status(self) -> None:
        """Push worker status text to Iris for UI display. Called on each heartbeat."""
        _push_iris_task_status(self._iris_status_limiter, self._worker_status_md)

    def _worker_status_md(self) -> tuple[str, str]:
        """Render the live ``_active_shards`` list as ``(detail, summary)`` markdown."""
        with self._resources_lock:
            active = list(self._active_shards)
        stage = active[-1].task.stage_name if active else ""
        return _format_worker_status_md(len(active), stage)

    def _report_shuffle_sizes(self, active: _ActiveShard, counters: dict[CounterKey, CounterEntry]) -> None:
        stage = active.task.stage_name
        keys = (
            CounterKey(stage, stage_counters.SHUFFLE_INPUT_ROWS),
            CounterKey(stage, stage_counters.SHUFFLE_PAYLOAD_BYTES),
            CounterKey(stage, stage_counters.SHUFFLE_NUM_SOURCES),
        )
        if not all(key in counters for key in keys):
            return
        input_rows, payload_bytes, num_sources = (int(counters[key].value) for key in keys)
        record = ZephyrShuffleStat(
            execution_id=active.execution_id,
            stage_name=active.task.stage_name,
            target_shard=active.task.shard_idx,
            num_targets=active.task.total_shards,
            attempt=active.attempt,
            input_rows=input_rows,
            payload_bytes=payload_bytes,
            num_sources=num_sources,
            ts=datetime.now(UTC).replace(tzinfo=None),
            job_id=self._job_id,
        )
        logger.info(
            "[%s] Shuffle %s target=%d/%d attempt=%d: input_rows=%d payload_bytes=%d num_sources=%d",
            record.execution_id,
            record.stage_name,
            record.target_shard,
            record.num_targets,
            record.attempt,
            record.input_rows,
            record.payload_bytes,
            record.num_sources,
        )
        self._stats_writer.emit_shuffle_stats([record])

    def _next_counter_generation_locked(self) -> int:
        self._counter_generation += 1
        return self._counter_generation

    def _heartbeat_counter_snapshots(self) -> dict[str, CounterSnapshot] | None:
        """Return live shard progress and counters, grouped by pipeline execution."""
        entries_by_execution: dict[str, list[tuple[CounterKey, CounterEntry]]] = defaultdict(list)
        shards_by_execution: dict[str, dict[int, ShardProgress]] = defaultdict(dict)
        with self._resources_lock:
            for active_shard in self._active_shards:
                snapshot = active_shard.runner.live_snapshot()
                counters = snapshot.counters
                active_shard.last_counters = dict(counters)
                if CounterKey(active_shard.task.stage_name, ZEPHYR_WORKER_MEM_CURRENT_KEY) in counters:
                    self._stats_writer.emit_worker_stat(
                        active_shard.task.stage_name,
                        active_shard.task.shard_idx,
                        active_shard.execution_id,
                        ZephyrWorkerStatStatus.RUNNING,
                        active_shard.start_time,
                        _counter_values(counters),
                        active_shard.attempt_id,
                    )
                entries_by_execution[active_shard.execution_id].extend(counters.items())
                shards_by_execution[active_shard.execution_id][active_shard.task.shard_idx] = _shard_progress(
                    active_shard, snapshot, time.monotonic()
                )
            snapshots: dict[str, CounterSnapshot] = {}
            execution_ids = entries_by_execution.keys() | self._last_reported_counters.keys()
            for execution_id in execution_ids:
                current, _ = merge_counter_entries(entries_by_execution.get(execution_id, []))
                if not shards_by_execution[execution_id] and current == self._last_reported_counters.get(
                    execution_id, {}
                ):
                    continue
                if current:
                    self._last_reported_counters[execution_id] = current
                else:
                    self._last_reported_counters.pop(execution_id, None)
                snapshots[execution_id] = CounterSnapshot(
                    counters=current,
                    generation=self._next_counter_generation_locked(),
                    shards=shards_by_execution[execution_id],
                )
        return snapshots or None

    def _heartbeat_loop(
        self,
        coordinator: ActorHandle,
        interval: float = 5.0,
        max_consecutive_failures: int = 5,
        *,
        heartbeat_timeout: float,
    ) -> None:
        logger.debug("[%s] Heartbeat loop starting", self._worker_id)
        heartbeat_count = 0
        consecutive_failures = 0
        while not self._shutdown_event.is_set():
            try:
                snapshots = self._heartbeat_counter_snapshots()
                coordinator.heartbeat.remote(self._worker_id, snapshots).result(
                    timeout=interval * max_consecutive_failures
                )
                heartbeat_count += 1
                consecutive_failures = 0
                if heartbeat_count % 10 == 1:
                    logger.debug("[%s] Sent heartbeat #%d", self._worker_id, heartbeat_count)
                self._report_worker_iris_status()
            except TimeoutError as exc:
                logger.warning("[%s] Heartbeat timed out, shutting down: %s", self._worker_id, exc)
                self._actor_ctx.fail(CoordinatorUnreachable("Coordinator heartbeat timed out"))
                self._shutdown_event.set()
                break
            except Exception as e:
                consecutive_failures += 1
                logger.warning(
                    "[%s] Heartbeat failed (%d/%d): %s",
                    self._worker_id,
                    consecutive_failures,
                    max_consecutive_failures,
                    e,
                )
                if consecutive_failures >= max_consecutive_failures:
                    logger.error(
                        "[%s] %d consecutive heartbeat failures — coordinator unreachable, shutting down",
                        self._worker_id,
                        consecutive_failures,
                    )
                    self._actor_ctx.fail(
                        CoordinatorUnreachable(f"{consecutive_failures} consecutive heartbeat failures")
                    )
                    self._shutdown_event.set()
                    break
            self._shutdown_event.wait(timeout=interval)
        logger.debug("[%s] Heartbeat loop exiting after %d beats", self._worker_id, heartbeat_count)

    def _execute_shard(
        self,
        task: ShardTask,
        chunk_prefix: str,
        execution_id: str,
        stage_runner: StageRunner,
    ) -> tuple[TaskResult, dict[CounterKey, CounterEntry]]:
        logger.info(
            "[%s] [shard %d/%d] stage=%s, %d ops",
            execution_id,
            task.shard_idx,
            task.total_shards,
            task.stage_name,
            len(task.operations),
        )
        result, counters = stage_runner.execute(task, chunk_prefix, execution_id)
        logger.info("[shard %d] Complete: %d refs produced", task.shard_idx, len(result.shard.refs))
        return result, counters

    def __repr__(self) -> str:
        return f"ZephyrWorker(id={self._worker_id})"

    def shutdown(self) -> None:
        """Signal the worker to stop accepting new tasks."""
        self._shutdown_event.set()
        self._task_completed_event.set()
        for thread in (self._poll_thread, self._heartbeat_thread):
            if thread is not threading.current_thread():
                thread.join(timeout=10.0)
        if self._host_shutdown_event is not None:
            self._host_shutdown_event.set()
