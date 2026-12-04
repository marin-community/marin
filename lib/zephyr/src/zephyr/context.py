# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""ZephyrContext lifecycle for dedicated and shared worker pools."""

import enum
import logging
import math
import os
import re
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import cloudpickle
import humanfriendly
from fray.actor import ActorGroup, ActorHandle
from fray.client import Client
from fray.current_client import current_client
from fray.local_backend import LocalClient
from fray.types import ActorConfig, EnvironmentConfig, JobTags, ResourceConfig
from iris.cluster.types import JobCategory
from rigging.filesystem.cluster_config import marin_temp_bucket
from rigging.filesystem.cross_region import TransferBudgetExceeded
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import ExponentialBackoff

from zephyr.coordinator import (
    DEFAULT_HEARTBEAT_TIMEOUT,
    MAX_CONCURRENT_PIPELINES,
    MAX_SHARD_FAILURES,
    MAX_SHARD_INFRA_FAILURES,
    ZephyrCoordinator,
    ZephyrExecutionResult,
    _cleanup_execution,
    _execution_result_path,
    _get_stage_description,
    _read_coordinator_result,
    _try_read_coordinator_result,
)
from zephyr.dataset import Dataset
from zephyr.plan import PhysicalPlan, compute_plan
from zephyr.runners import InlineRunner, SubprocessRunner
from zephyr.stage_io import (
    StageRunner,
    ZephyrTaskResources,
    ZephyrWorkerError,
    _shared_data_path,
)
from zephyr.stats import StatsConfig
from zephyr.worker import ZephyrWorker
from zephyr.writers import ensure_parent_dir

logger = logging.getLogger(__name__)

# Keep a Zephyr worker actor group below the practical Iris/Kubernetes control-plane
# ceiling. Additional shards are pulled by these long-lived replicas.
MAX_IRIS_WORKER_REPLICAS = 1_000
MAX_EXECUTION_NAME_LENGTH = 64
# Iris job tags of a pipeline's coordinator job and its worker job.
PIPELINE_JOB_TAGS = JobTags(category=JobCategory.DATA_PROCESSING)


class IntraShardExecution(enum.StrEnum):
    """Whether independent row transforms can use multiple tasks within a shard."""

    OFF = "off"
    AUTO = "auto"


def _generate_execution_id(name: str | None = None) -> str:
    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    suffix = f"{ts}-{uuid.uuid4().hex[:8]}"
    prefix = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")[:MAX_EXECUTION_NAME_LENGTH].rstrip("-")
    return f"{prefix}-{suffix}" if prefix else suffix


class _PoolCancellationError(RuntimeError):
    """The backend did not acknowledge cancellation of the old pool."""


# The cross-region transfer budget persists across attempts.
_NON_RETRYABLE_ERRORS = (
    ZephyrWorkerError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    MemoryError,
    TransferBudgetExceeded,
    _PoolCancellationError,
)


def _default_stage_runner_factory_for(client: Client) -> Callable[[], StageRunner]:
    """Pick the default ``stage_runner_factory`` based on the client type.

    ``LocalClient`` is the dev/test backend — workers are threads in a
    single process, so per-shard subprocess isolation adds latency without
    delivering meaningful isolation. Distributed clients run each worker
    actor as its own VM where subprocess-per-shard gives real protection
    against native crashes and per-shard memory growth. Callers that want
    the other behavior pass ``stage_runner_factory=...`` explicitly.
    """
    if isinstance(client, LocalClient):
        return lambda: InlineRunner()

    return lambda: SubprocessRunner()


def _tasks_per_worker(worker_resources: ResourceConfig, task_resources: ResourceConfig) -> int:
    """Return how many concurrent copies of *task_resources* fit in *worker_resources*.

    Packing uses cpu and ram only. Zephyr does not track disk in runtime
    admission (``ZephyrTaskResources`` is cpu+memory), so disk is ignored here
    even though it still applies to Iris worker sizing.
    """
    ratios = [worker_resources.cpu / task_resources.cpu]
    worker_ram = humanfriendly.parse_size(worker_resources.ram, binary=True)
    task_ram = humanfriendly.parse_size(task_resources.ram, binary=True)
    if task_ram > 0:
        ratios.append(worker_ram / task_ram)
    return max(1, math.floor(min(ratios)))


def _validate_task_resources(
    worker_resources: ResourceConfig,
    task_resources: ResourceConfig,
    task_name: str,
) -> None:
    """Make sure that one task fits the fixed worker pool."""
    fields = (
        "device",
        "preemptible",
        "regions",
        "zone",
        "target_cluster",
        "replicas",
        "device_alternatives",
        "image",
    )
    for field_name in fields:
        worker_value = getattr(worker_resources, field_name)
        task_value = getattr(task_resources, field_name)
        if task_value != worker_value:
            raise ValueError(
                f"Task resource field '{field_name}' must match the worker pool ({task_value!r} != {worker_value!r})"
            )

    worker_ram = humanfriendly.parse_size(worker_resources.ram, binary=True)
    worker_disk = humanfriendly.parse_size(worker_resources.disk, binary=True)
    task_ram = humanfriendly.parse_size(task_resources.ram, binary=True)
    task_disk = humanfriendly.parse_size(task_resources.disk, binary=True)
    if worker_resources.cpu < task_resources.cpu or worker_ram < task_ram or worker_disk < task_disk:
        raise ValueError(
            f"{task_name} task resources exceed one Zephyr worker: task={task_resources}, worker={worker_resources}"
        )


def _resolve_task_resources(
    worker_resources: ResourceConfig,
    map_task_resources: ResourceConfig | None,
    reduce_task_resources: ResourceConfig | None,
) -> tuple[ResourceConfig, ResourceConfig]:
    """Resolve and validate the map and reduce task resources."""
    resolved_map = map_task_resources or worker_resources
    resolved_reduce = reduce_task_resources or resolved_map
    _validate_task_resources(worker_resources, resolved_map, "map")
    _validate_task_resources(worker_resources, resolved_reduce, "reduce")
    return resolved_map, resolved_reduce


class _ContextState(enum.StrEnum):
    NEW = enum.auto()
    OWNER = enum.auto()
    BORROWED = enum.auto()
    CLOSED = enum.auto()


class _IdleWorkerPolicy(enum.StrEnum):
    DRAIN = enum.auto()
    RETAIN = enum.auto()


@dataclass(frozen=True)
class _OwnedPool:
    """Actor groups that one context owns."""

    coordinator_group: ActorGroup
    coordinator: ActorHandle
    worker_count: int

    def shutdown(self, *, require_cancellation: bool = False) -> None:
        """Stop the workers, then the coordinator that owns them."""
        with suppress(Exception):
            self.coordinator.stop_workers.remote().result(timeout=30.0)
        with suppress(Exception):
            self.coordinator.shutdown.remote().result(timeout=10.0)
        _cancel_coordinator_group(self.coordinator_group, required=require_cancellation)


def _cancel_coordinator_group(group: ActorGroup, *, required: bool) -> None:
    try:
        group.shutdown()
    except Exception as exc:
        if required:
            raise _PoolCancellationError("Could not cancel the previous Zephyr pool") from exc
        logger.warning("Could not cancel the Zephyr pool during teardown", exc_info=True)


def _distributed_worker_limit(configured: int | None) -> int:
    requested = configured or MAX_IRIS_WORKER_REPLICAS
    return min(requested, MAX_IRIS_WORKER_REPLICAS)


@dataclass
class ZephyrContext:
    """Execute Zephyr pipelines with a dedicated or shared worker pool.

    A plain execute() call creates a dedicated pool. A context manager starts
    one shared pool and keeps it active until context exit. Child jobs can
    receive the entered context through Fray serialization. Borrowed contexts
    keep the coordinator handle but do not own pool shutdown.

    Shared calls do not recreate a failed pool. Each thread has its own shared-data
    view. A caller that starts a thread must copy or initialize the required view.

    Args:
        client: Fray client. Zephyr selects the current client when this is not set.
        max_workers: Worker limit for a dedicated or owned shared pool. Distributed
            pools are capped at 1,000 replicas; additional shards multiplex through
            the existing workers. Local execution is uncapped.
        intra_shard_execution: AUTO splits independent row transforms into tasks
            and concatenates results in order before shard-level operations.
            Parquet ranges target four tasks per worker; overlapping row groups
            are reread.
        resources: CPU, memory, and device resources for each worker.
        worker_environment: Environment of the worker job, for workers that need other dependencies than the
            driver (for example the CUDA build of torch on GPU workers). ``None`` reuses the driver's environment.
        coordinator_resources: Resources for the coordinator actor. On Iris
            Kubernetes clusters, preemption is governed by the job's priority
            even if these resources specify `preemptible=False`.
        chunk_storage_prefix: Storage prefix for shared data, chunks, and results.
        name: Name prefix for actor groups.
        no_workers_timeout: Maximum wait for a live worker during one stage.
        max_execution_retries: Maximum pool retries for a dedicated execute call,
            and maximum retries of a shared pool's start.
        stage_runner_factory: Factory for the worker stage runner.
        heartbeat_timeout: Maximum time between worker heartbeats.
        max_shard_failures: Maximum task failures for one shard.
        max_shard_infra_failures: Maximum worker failures while one shard is active.
        max_concurrent_pipelines: Maximum pipelines one pool runs at the same
            time. A pipeline past the limit is rejected, not queued. Raise it
            for a driver that fans many pipelines onto one shared pool.
        stats_config: Explicit Finelog endpoint for local reporting.
            When absent, discover Finelog through the Iris context.
    """

    client: Client | None = None
    max_workers: int | None = None
    intra_shard_execution: IntraShardExecution = IntraShardExecution.OFF
    resources: ResourceConfig | None = None
    worker_environment: EnvironmentConfig | None = None
    coordinator_resources: ResourceConfig = field(
        default_factory=lambda: ResourceConfig(cpu=0.1, ram="4g", preemptible=False)
    )
    chunk_storage_prefix: str | None = None
    name: str = ""
    no_workers_timeout: float | None = None
    max_execution_retries: int = 100
    stage_runner_factory: Callable[[], StageRunner] | None = None
    heartbeat_timeout: float = DEFAULT_HEARTBEAT_TIMEOUT
    max_shard_failures: int = MAX_SHARD_FAILURES
    max_shard_infra_failures: int = MAX_SHARD_INFRA_FAILURES
    max_concurrent_pipelines: int = MAX_CONCURRENT_PIPELINES
    stats_config: StatsConfig | None = None

    _shared_data: ContextVar[dict[str, Any] | None] = field(init=False, repr=False)
    _state: _ContextState = field(init=False, default=_ContextState.NEW, repr=False)
    _pool: _OwnedPool | None = field(init=False, default=None, repr=False)
    _coordinator: ActorHandle | None = field(init=False, default=None, repr=False)
    _state_lock: threading.Lock = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.intra_shard_execution = IntraShardExecution(self.intra_shard_execution)
        if self.client is None:
            self.client = current_client()

        if env_val := os.environ.get("ZEPHYR_MAX_WORKERS"):
            if self.max_workers is None:
                try:
                    self.max_workers = int(env_val)
                except ValueError as e:
                    raise ValueError(f"Invalid ZEPHYR_MAX_WORKERS environment variable value: {env_val}") from e
            else:
                logger.info("Ignoring ZEPHYR_MAX_WORKERS because max_workers is set.")

        if self.resources is None:
            self.resources = ResourceConfig(cpu=1, ram="1g")

        if self.no_workers_timeout is None:
            self.no_workers_timeout = 6 * 60 * 60

        if self.chunk_storage_prefix is None:
            self.chunk_storage_prefix = marin_temp_bucket(ttl_days=1, prefix="zephyr")

        if self.stage_runner_factory is None:
            assert self.client is not None
            self.stage_runner_factory = _default_stage_runner_factory_for(self.client)

        self.name = f"{self.name}-{uuid.uuid4().hex[:8]}"
        self._shared_data = ContextVar(f"zephyr_shared_data_{self.name}", default=None)
        self._state_lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any]:
        """Serialize execution access without pool ownership."""
        state = dict(self.__dict__)
        state["_serialized_shared_data"] = dict(self._shared_data.get() or {})
        state.pop("_shared_data", None)
        state.pop("_state_lock", None)
        state["client"] = None
        state["_pool"] = None
        if self._state is _ContextState.OWNER:
            state["_state"] = _ContextState.BORROWED
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        shared_data = state.pop("_serialized_shared_data", {})
        self.__dict__.update(state)
        if self._state is _ContextState.NEW:
            self.client = current_client()
        self._shared_data = ContextVar(f"zephyr_shared_data_{self.name}", default=None)
        self._shared_data.set(dict(shared_data))
        self._state_lock = threading.Lock()

    def put(self, name: str, obj: Any) -> None:
        """Add one value to the current logical shared-data view."""
        current = self._shared_data.get() or {}
        self._shared_data.set({**current, name: obj})

    def _upload_shared_data(self, execution_id: str) -> None:
        """Write the current logical shared-data view for one execution."""
        for name, obj in dict(self._shared_data.get() or {}).items():
            path = _shared_data_path(self.chunk_storage_prefix, execution_id, name)
            ensure_parent_dir(path)
            started = time.monotonic()
            data = cloudpickle.dumps(obj)
            StoragePath(path).write_bytes(data)
            logger.info(
                "Shared data '%s' written to %s (serialized %d bytes in %.2fs)",
                name,
                path,
                len(data),
                time.monotonic() - started,
            )

    def _worker_limit(self) -> int:
        assert self.client is not None
        if isinstance(self.client, LocalClient):
            return self.max_workers or os.cpu_count() or 1

        limit = _distributed_worker_limit(self.max_workers)
        if self.max_workers is not None and limit != self.max_workers:
            logger.warning(
                "Capping max_workers=%d at the Iris worker replica limit of %d; "
                "remaining shards will be multiplexed through the worker pool",
                self.max_workers,
                limit,
            )
        return limit

    def _start_pool(
        self,
        worker_count: int,
        idle_policy: _IdleWorkerPolicy,
        *,
        retry_on_failure: bool,
    ) -> _OwnedPool:
        """Start one coordinator job and its worker group."""
        assert self.client is not None
        assert self.resources is not None
        assert self.stage_runner_factory is not None
        assert self.chunk_storage_prefix is not None
        assert self.no_workers_timeout is not None

        pool_id = uuid.uuid4().hex[:8]
        coordinator_name = f"zephyr-{self.name}-coordinator-{pool_id}"
        coordinator_group = self.client.create_actor_group(
            ZephyrCoordinator,
            self.chunk_storage_prefix,
            ZephyrTaskResources.from_resource_config(self.resources),
            # By keyword: the coordinator takes a run of same-typed limits that
            # a positional list would silently rebind on reorder.
            no_workers_timeout=self.no_workers_timeout,
            heartbeat_timeout=self.heartbeat_timeout,
            max_shard_failures=self.max_shard_failures,
            max_shard_infra_failures=self.max_shard_infra_failures,
            drain_idle_workers=idle_policy is _IdleWorkerPolicy.DRAIN,
            max_concurrent_pipelines=self.max_concurrent_pipelines,
            expected_workers=worker_count,
            stats_config=self.stats_config,
            name=coordinator_name,
            count=1,
            resources=self.coordinator_resources,
            # A restarted coordinator would miss the driver's start_workers call.
            actor_config=ActorConfig(max_concurrency=100, max_restarts=0, tags=PIPELINE_JOB_TAGS),
        )
        try:
            coordinator = coordinator_group.wait_ready(count=1)[0]
        except Exception as error:
            _cancel_coordinator_group(
                coordinator_group, required=retry_on_failure and not isinstance(error, _NON_RETRYABLE_ERRORS)
            )
            raise

        pool = _OwnedPool(coordinator_group, coordinator, worker_count)
        try:
            # The coordinator creates the workers so they land in a child job of its
            # own and Iris cascading termination retires them with it.
            coordinator.start_workers.remote(
                ZephyrWorker,
                worker_count,
                self.stage_runner_factory,
                ZephyrTaskResources.from_resource_config(self.resources),
                self.resources,
                ActorConfig(max_concurrency=100, max_task_retries=10, tags=PIPELINE_JOB_TAGS),
                self.worker_environment,
            ).result()
            ready_wait = float(os.environ.get("ZEPHYR_WORKERS_READY_WAIT") or 12 * 60 * 60)
            coordinator.worker_handles.remote(1, ready_wait).result(timeout=ready_wait)
            return pool
        except Exception as error:
            pool.shutdown(require_cancellation=retry_on_failure and not isinstance(error, _NON_RETRYABLE_ERRORS))
            raise

    def start(self) -> "ZephyrContext":
        """Start a shared pool and retain idle workers.

        A failed start is retried like a dedicated pipeline's pool, with the same
        ``max_execution_retries`` budget and backoff.
        """
        with self._state_lock:
            if self._state is not _ContextState.NEW:
                raise RuntimeError(f"Cannot start ZephyrContext in state {self._state}")
            pool = self._start_shared_pool()
            self._pool = pool
            self._coordinator = pool.coordinator
            self._state = _ContextState.OWNER
        return self

    def _start_shared_pool(self) -> _OwnedPool:
        backoff = _pool_retry_backoff()
        for attempt in range(self.max_execution_retries + 1):
            try:
                return self._start_pool(
                    self._worker_limit(), _IdleWorkerPolicy.RETAIN, retry_on_failure=attempt < self.max_execution_retries
                )
            except _NON_RETRYABLE_ERRORS:
                raise
            except Exception as error:
                if attempt >= self.max_execution_retries:
                    raise
                delay = backoff.next_interval()
                logger.warning(
                    "Shared pool start attempt %d failed (%d retries left), retrying in %.1fs: %s",
                    attempt,
                    self.max_execution_retries - attempt,
                    delay,
                    error,
                )
                time.sleep(delay)
        raise AssertionError("unreachable")

    def _run_on_coordinator(
        self,
        coordinator: ActorHandle,
        plan: PhysicalPlan,
        execution_id: str,
        map_task_resources: ResourceConfig,
        reduce_task_resources: ResourceConfig,
    ) -> ZephyrExecutionResult:
        """Run one plan on an existing coordinator and read its stored result."""
        result_path = _execution_result_path(self.chunk_storage_prefix, execution_id)
        try:
            coordinator.run_pipeline.submit(
                plan,
                execution_id,
                self.name,
                ZephyrTaskResources.from_resource_config(map_task_resources),
                ZephyrTaskResources.from_resource_config(reduce_task_resources),
            ).result()
        except Exception:
            payload = _try_read_coordinator_result(result_path)
            if isinstance(payload, Exception):
                raise payload from None
            raise

        payload = _read_coordinator_result(result_path)
        if isinstance(payload, Exception):
            raise payload
        return payload

    def execute(
        self,
        dataset: Dataset,
        verbose: bool = False,
        dry_run: bool = False,
        *,
        name: str | None = None,
        map_task_resources: ResourceConfig | None = None,
        reduce_task_resources: ResourceConfig | None = None,
    ) -> ZephyrExecutionResult:
        """Execute one dataset on a dedicated or supplied shared pool.

        Args:
            dataset: Dataset to execute.
            verbose: Log the execution plan.
            dry_run: Log the plan without executing it.
            name: Optional execution ID prefix, normalized to lowercase ASCII
                alphanumerics and dashes and truncated to 64 characters. An empty
                normalized prefix keeps the timestamp/hash ID format.
            map_task_resources: Per-task resources for map stages.
            reduce_task_resources: Per-task resources for reduce stages.
        """
        parallelism = self._worker_limit() if self.intra_shard_execution == IntraShardExecution.AUTO else 1
        plan = compute_plan(dataset, parallelism=parallelism)
        if verbose or dry_run:
            _print_plan(dataset.operations, plan)
        if dry_run:
            return ZephyrExecutionResult(results=[], counters={})
        if plan.num_shards <= 0:
            logger.warning("No shards in plan, returning empty results.")
            return ZephyrExecutionResult(results=[], counters={})

        assert self.resources is not None
        resolved_map, resolved_reduce = _resolve_task_resources(
            self.resources,
            map_task_resources,
            reduce_task_resources,
        )

        with self._state_lock:
            if self._state is _ContextState.CLOSED:
                raise RuntimeError("Cannot execute with a closed ZephyrContext")
            state = self._state
            coordinator = self._coordinator

        if state in {_ContextState.OWNER, _ContextState.BORROWED}:
            assert coordinator is not None
            execution_id = _generate_execution_id(name)
            logger.info("Starting shared Zephyr pipeline %s", execution_id)
            self._upload_shared_data(execution_id)
            try:
                return self._run_on_coordinator(
                    coordinator,
                    plan,
                    execution_id,
                    resolved_map,
                    resolved_reduce,
                )
            finally:
                with suppress(Exception):
                    coordinator.release_execution.remote(execution_id).result(timeout=10.0)

        assert state is _ContextState.NEW
        tasks_per_worker = min(
            _tasks_per_worker(self.resources, resolved_map),
            _tasks_per_worker(self.resources, resolved_reduce),
        )
        last_exception: Exception | None = None
        backoff = _pool_retry_backoff()
        for attempt in range(self.max_execution_retries + 1):
            execution_id = _generate_execution_id(name)
            logger.info("Starting dedicated Zephyr pipeline %s", execution_id)
            pool: _OwnedPool | None = None
            retry_delay: float | None = None
            try:
                self._upload_shared_data(execution_id)
                needed_workers = max(parallelism, math.ceil(plan.num_shards / tasks_per_worker))
                pool = self._start_pool(
                    min(self._worker_limit(), needed_workers),
                    _IdleWorkerPolicy.DRAIN,
                    retry_on_failure=attempt < self.max_execution_retries,
                )
                backoff.reset()
                return self._run_on_coordinator(
                    pool.coordinator,
                    plan,
                    execution_id,
                    resolved_map,
                    resolved_reduce,
                )
            except _NON_RETRYABLE_ERRORS:
                raise
            except Exception as error:
                payload = _try_read_coordinator_result(_execution_result_path(self.chunk_storage_prefix, execution_id))
                if isinstance(payload, _NON_RETRYABLE_ERRORS):
                    raise payload from None
                last_exception = error
                if attempt >= self.max_execution_retries:
                    raise
                retry_delay = backoff.next_interval()
                logger.warning(
                    "Pipeline %s attempt %d failed (%d retries left), retrying in %.1fs: %s",
                    execution_id,
                    attempt,
                    self.max_execution_retries - attempt,
                    retry_delay,
                    error,
                )
            finally:
                if pool is not None:
                    pool.shutdown(require_cancellation=retry_delay is not None)
                _cleanup_execution(self.chunk_storage_prefix, execution_id)
            if retry_delay is not None:
                time.sleep(retry_delay)

        raise last_exception  # type: ignore[misc]

    def shutdown(self) -> None:
        """Stop an owned shared pool."""
        with self._state_lock:
            if self._state is _ContextState.BORROWED:
                raise RuntimeError("A borrowed ZephyrContext cannot stop its shared pool")
            if self._state in {_ContextState.NEW, _ContextState.CLOSED}:
                return
            assert self._state is _ContextState.OWNER
            assert self._pool is not None
            pool = self._pool
            self._pool = None
            self._coordinator = None
            self._state = _ContextState.CLOSED

        pool.shutdown()

    def __enter__(self) -> "ZephyrContext":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.shutdown()


def _pool_retry_backoff() -> ExponentialBackoff:
    return ExponentialBackoff(initial=2.0, maximum=60.0, factor=2.0, jitter=0.1)


def _print_plan(original_ops: list, plan: PhysicalPlan) -> None:
    """Print the physical plan showing shard count and operation fusion."""
    total_physical_ops = sum(len(stage.operations) for stage in plan.stages)

    logger.info("\n=== Physical Execution Plan ===\n")
    logger.info(f"Shards: {plan.num_shards}")
    logger.info(f"Original operations: {len(original_ops)}")
    logger.info(f"Stages: {len(plan.stages)}")
    logger.info(f"Physical ops: {total_physical_ops}\n")

    logger.info("Original pipeline:")
    for i, op in enumerate(original_ops, 1):
        logger.info(f"  {i}. {op}")

    logger.info("\nPhysical stages:")
    for i, stage in enumerate(plan.stages, 1):

        stage_desc = _get_stage_description(stage)
        logger.info(f"  {i}. {stage_desc}")

    logger.info("\n=== End Plan ===\n")
