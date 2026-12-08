# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Task execution attempt handling.

This module encapsulates the full lifecycle of a single task execution attempt:
bundle download -> image build -> container run -> monitor -> cleanup.
"""

import contextlib
import logging
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from finelog.client import LogClient, Table
from finelog.rpc import logging_pb2
from rigging.port_lease import PortAllocator
from rigging.secrets import (
    AWS_CREDENTIALS_FILENAME,
    AWS_SHARED_CREDENTIALS_FILE_ENV,
    SECRETS_DIR,
    SECRETS_DIR_ENV,
    secret_file_environment,
    validate_secret_name,
)
from rigging.timing import Duration, ExponentialBackoff, Timestamp

from iris.chaos import chaos, chaos_raise
from iris.cluster.bundle import BundleStore
from iris.cluster.config import TaskOutputPolicy
from iris.cluster.egress import rule_domains
from iris.cluster.log_keys import INJECTED_ERROR_SOURCE, STDERR_SOURCE, classify_log_level, task_log_key
from iris.cluster.platforms.types import probe_outbound_ip
from iris.cluster.runtime.docker import EGRESS_NETWORK, EGRESS_RESOLV_CONF, DockerContainerHandle
from iris.cluster.runtime.env import (
    IRIS_ATTEMPT_UID_ENV,
    IRIS_TASK_TOKEN_ENV,
    IRIS_WORKER_REGION_ENV,
    TASK_OUTPUT_FINALIZING_STATUS,
    UV_LINK_MODE_ENV,
    build_common_iris_env,
    port_env_var,
)
from iris.cluster.runtime.output_capture import capture_task_outputs_for_attempt
from iris.cluster.runtime.sandbox import TaskNetwork, task_isolation
from iris.cluster.runtime.types import (
    NETWORK_MODE_HOST,
    NETWORK_MODE_NONE,
    ContainerConfig,
    ContainerErrorKind,
    ContainerHandle,
    ContainerInfraError,
    ContainerPhase,
    ContainerRuntime,
    DiscoveredContainer,
    MountKind,
    MountSpec,
    RuntimeLogReader,
)
from iris.cluster.secrets import (
    managed_storage_secret_files,
    task_secret_values,
    uses_managed_storage_credentials,
    worker_secret_root,
    write_task_secrets,
)
from iris.cluster.stats.tables import TASK_STATS_NAMESPACE, IrisTaskStat, build_task_stat
from iris.cluster.types import AttemptUid, JobName, WellKnownAttribute, is_task_finished
from iris.cluster.types import TaskAttempt as TaskAttemptIdentity
from iris.cluster.worker.egress_dns import EgressDnsFilters
from iris.cluster.worker.tpu_health import detect_tpu_init_failure
from iris.cluster.worker.worker_types import LogLine
from iris.preemption import (
    SHUTDOWN_MARGIN,
    TERMINATION_GRACE_ENV,
    resolve_termination_grace,
)
from iris.rpc import job_pb2, worker_pb2
from iris.rpc.errors import format_exception_with_traceback
from iris.rpc.job_pb2 import TaskState, WorkerMetadata
from iris.rpc.proto_display import signal_name
from iris.time_proto import timestamp_to_proto

logger = logging.getLogger(__name__)

# Trailing stderr lines scanned for TPU bad-node signatures on non-zero exit.
_TPU_STDERR_TAIL_LINES = 200
_OUTPUT_HOST_DIRNAME = ".iris-outputs"


# Max time to wait for the container to actually exit after force-kill before
# reporting TASK_STATE_KILLED. SIGKILL is uncatchable, so a healthy runtime
# reaps within milliseconds; the bound keeps a wedged container (uninterruptible
# sleep, runtime daemon hang) from blocking the monitor indefinitely.
_KILL_EXIT_WAIT_TIMEOUT = Duration.from_seconds(30.0)

# States from which a kill is meaningful. Killing a terminal attempt is a no-op.
_KILLABLE_STATES = (
    job_pb2.TASK_STATE_RUNNING,
    job_pb2.TASK_STATE_BUILDING,
    job_pb2.TASK_STATE_PENDING,
)


class _StopState(StrEnum):
    RUNNING = "running"
    GRACEFUL = "graceful"
    FORCE = "force"


def _format_exit_error(exit_code: int | None, oom_killed: bool = False) -> str:
    """Format an exit code into a human-readable error message.

    Exit codes > 128 typically indicate the process was killed by a signal,
    where signal_number = exit_code - 128.
    """
    if exit_code is None:
        return "Unknown exit code"

    # Check for OOM first (most specific)
    if oom_killed:
        return f"Exit code {exit_code}: OOM killed (container exceeded memory limit)"

    # Interpret signal-based exit codes
    if exit_code > 128:
        signal_num = exit_code - 128
        name = signal_name(signal_num)
        # Exit 137 (SIGKILL) without OOMKilled flag could still be resource-related
        if signal_num == signal.SIGKILL:
            return f"Exit code {exit_code}: killed by {name} (possibly OOM or resource limit)"
        return f"Exit code {exit_code}: killed by {name}"

    return f"Exit code: {exit_code}"


_DISK_CHECK_INTERVAL_SECONDS = 60.0


class TaskCancelled(Exception):
    """Raised when a task is cancelled during execution."""

    pass


@dataclass
class TaskAttemptConfig:
    """Immutable configuration for a task attempt, derived from the RPC request."""

    task_attempt: TaskAttemptIdentity
    num_tasks: int
    request: job_pb2.RunTaskRequest
    cache_dir: Path
    # Controller-minted routing key. Empty (``AttemptUid("")``) when set by an
    # older controller, or when the attempt is adopted from a container that
    # predates the iris.attempt_uid label. Required: both call sites
    # (Worker.submit_task and TaskAttempt.adopt) always know the value.
    attempt_uid: AttemptUid

    @property
    def task_id(self) -> JobName:
        return self.task_attempt.task_id

    @property
    def attempt_id(self) -> int:
        return self.task_attempt.require_attempt()


@dataclass(frozen=True, slots=True)
class _TaskOutcome:
    state: TaskState
    error: str | None = None
    exit_code: int | None = None


def docker_network_mode(network: TaskNetwork) -> str:
    """The Docker network mode for a task's network.

    CLUSTER and ALLOWLIST share the host's network; an ALLOWLIST task's DNS
    goes through a worker-run filter instead (see ``egress_dns``). INTERNET
    runs on the bridge network whose host filter worker bootstrap installs. A
    bridge container without that filter reaches the VPC and the metadata
    server through the VM's routes, so the worker refuses INTERNET unless
    bootstrap has written ``EGRESS_RESOLV_CONF``, which it does only after the
    filter is in place.
    """
    if network in (TaskNetwork.CLUSTER, TaskNetwork.ALLOWLIST):
        return NETWORK_MODE_HOST
    if network is TaskNetwork.NONE:
        return NETWORK_MODE_NONE
    if not Path(EGRESS_RESOLV_CONF).exists():
        raise ValueError(
            f"Egress policy internet needs the worker's host egress filter, and {EGRESS_RESOLV_CONF} is "
            "missing: worker bootstrap has not installed the filter since this VM booted"
        )
    return EGRESS_NETWORK


def build_iris_env(
    task: "TaskAttempt",
    worker_id: str | None,
    controller_address: str | None,
    task_token: str | None,
) -> dict[str, str]:
    """Build Iris system environment variables for the task container.

    Thin wrapper around build_common_iris_env() that adds worker-specific
    variables (IRIS_WORKER_ID, IRIS_ADVERTISE_HOST) and overrides port values
    with real allocated ports.
    """
    req = task.request
    env = build_common_iris_env(
        task_id=req.task_id,
        attempt_id=task.attempt_id,
        attempt_uid=str(task.attempt_uid),
        num_tasks=task.num_tasks,
        bundle_id=req.bundle_id,
        controller_address=controller_address,
        task_token=task_token,
        environment=req.environment,
        constraints=req.constraints,
        ports=req.ports,
        resources=req.resources if req.HasField("resources") else None,
        termination_grace=task.termination_grace,
    )

    if worker_id:
        env["IRIS_WORKER_ID"] = worker_id

    # With --network=host, containers share the host's network stack.
    # Compute the host's routable IP so container code can read it via
    # get_job_info().advertise_host without needing its own socket tricks.
    env["IRIS_ADVERTISE_HOST"] = probe_outbound_ip()

    # Override port placeholders with real allocated values
    for name, port in task.ports.items():
        env[port_env_var(name)] = str(port)

    return env


class TaskAttempt:
    """Manages the lifecycle of a single task execution attempt.

    Owns the full pipeline: bundle download -> image build -> container run -> monitor.
    Reports state changes back to the worker via a callback. Also serves as the
    single source of truth for all task state (status, logs, resource usage, etc.).

    This class is module-internal to iris.cluster.worker and has no external
    consumers. It encapsulates the complex task execution logic that was
    previously interleaved in the Worker class.

    Thread safety: This object is mutated by its execution thread (run()) and
    read concurrently by RPC handlers via the TaskInfo protocol. Python's GIL
    ensures atomic field assignments. State transitions are one-way (PENDING →
    BUILDING → RUNNING → terminal), preventing inconsistent states. External
    code should only read via TaskInfo protocol (status, to_proto()).
    """

    def __init__(
        self,
        config: TaskAttemptConfig,
        bundle_store: BundleStore | None,
        container_runtime: ContainerRuntime | None,
        worker_metadata: WorkerMetadata | None,
        worker_id: str | None,
        controller_address: str | None,
        task_env: dict[str, str] | None,
        default_task_image: str | None,
        resolve_image: Callable[[str], str] | None,
        port_allocator: PortAllocator,
        log_client: LogClient | None,
        poll_interval_seconds: float = 5.0,
        task_outputs: TaskOutputPolicy | None = None,
        *,
        container_handle: ContainerHandle | None = None,
        initial_status: TaskState | None = None,
        egress_dns: EgressDnsFilters | None = None,
    ):
        """Initialize a TaskAttempt.

        Construction is intentionally cheap (no I/O, no port allocation) so
        that submit_task() can return quickly on the heartbeat thread. Expensive
        setup (port allocation, working directory creation) is deferred to run().

        For adopted tasks (container already running from a previous worker),
        pass container_handle and initial_status=TASK_STATE_RUNNING. The
        bundle_store, container_runtime, worker_metadata, task_env, and
        resolve_image params can be None since the run pipeline is skipped.

        Args:
            config: Immutable configuration for this attempt
            bundle_store: Bundle store for resolving task bundles (None for adopted tasks)
            container_runtime: Runtime for creating containers (None for adopted tasks)
            worker_metadata: Worker's hardware/environment metadata (None for adopted tasks)
            worker_id: Worker identifier for env injection
            controller_address: Controller address for env injection
            task_env: Worker-level default env vars (None for adopted tasks)
            default_task_image: Fully-qualified task container image from cluster config
            resolve_image: Resolves image tags for the current platform (None for adopted tasks)
            port_allocator: Port allocator for releasing ports on cleanup
            log_client: Streams log entries to the central LogService.
            poll_interval_seconds: How often to poll container status
            container_handle: Pre-existing container handle for adopted tasks
            initial_status: Starting status (default PENDING, use RUNNING for adopted tasks)
            egress_dns: The worker's DNS filters for ALLOWLIST tasks; None leaves
                their DNS unfiltered.
        """
        self._bundle_store = bundle_store
        self._runtime = container_runtime
        self._worker_metadata = worker_metadata or job_pb2.WorkerMetadata()
        self._worker_id = worker_id
        self._controller_address = controller_address
        self._task_env = task_env or {}
        self._secret_dir: Path | None = None
        self._default_task_image = default_task_image
        self._resolve_image_fn = resolve_image or (lambda x: x)
        self._port_allocator = port_allocator
        self._egress_dns = egress_dns
        self._poll_interval_seconds = poll_interval_seconds
        self._task_outputs = task_outputs.model_copy(deep=True) if task_outputs is not None else None
        self._log_client = log_client
        self._log_key = task_log_key(config.task_attempt)
        # Stats Table for the iris.task namespace. Tables are cached by the
        # LogClient by namespace, so this fetch is cheap. Schema bugs surface
        # here at construction (the same LogClient also registered the table
        # eagerly in Worker.start()).
        self._task_stats_table: Table | None = (
            log_client.get_table(TASK_STATS_NAMESPACE, IrisTaskStat) if log_client is not None else None
        )

        # Task identity (from config)
        self.task_attempt: TaskAttemptIdentity = config.task_attempt
        self.task_id: JobName = config.task_id
        self.num_tasks: int = config.num_tasks
        self.attempt_id: int = config.attempt_id
        # Controller-minted routing key. Set at submit time and stamped onto
        # the container as the ``iris.attempt_uid`` label so adoption recovers
        # it across worker restarts.
        self.attempt_uid: AttemptUid = config.attempt_uid
        self.request: job_pb2.RunTaskRequest = config.request
        self.termination_grace = resolve_termination_grace(Duration.from_ms(self.request.termination_grace.milliseconds))
        self.termination_timeout_ms = (self.termination_grace + SHUTDOWN_MARGIN).to_ms()
        self.ports: dict[str, int] = {}
        self.workdir: Path | None = None
        self.output_dir: Path | None = None
        self.output_archive: job_pb2.TaskOutputArchive | None = None
        self._cache_dir: Path = config.cache_dir
        # Task state
        self.status: TaskState = initial_status or job_pb2.TASK_STATE_PENDING
        self.exit_code: int | None = None
        self.error: str | None = None
        self.started_at: Timestamp | None = None
        self.finished_at: Timestamp | None = None
        self.status_message: str = ""

        # Resource tracking
        self.current_memory_mb: int = 0
        self.peak_memory_mb: int = 0
        self.current_cpu_millicores: int = 0
        self.process_count: int = 0
        self.disk_mb: int = 0

        # Build tracking
        self.build_started: Timestamp | None = None
        self.build_finished: Timestamp | None = None
        self.build_from_cache: bool = False
        self.image_tag: str = ""
        self._build_phase_start: float = 0.0

        # Internals
        self._container_handle: ContainerHandle | None = container_handle
        self.thread: threading.Thread | None = None
        self.cleanup_done: bool = False
        self._stop_state = _StopState.RUNNING
        self._output_stop = threading.Event()

    @classmethod
    def adopt(
        cls,
        discovered: DiscoveredContainer,
        container_handle: ContainerHandle,
        log_client: LogClient | None,
        port_allocator: PortAllocator,
        poll_interval_seconds: float = 5.0,
        task_outputs: TaskOutputPolicy | None = None,
        task_env: dict[str, str] | None = None,
        egress_dns: EgressDnsFilters | None = None,
    ) -> "TaskAttempt":
        """Create a TaskAttempt that adopts an already-running container.

        Used after worker restart to resume monitoring a container started by
        the previous worker process. Calls the normal __init__ with None for
        run-pipeline-only dependencies (bundle_store, runtime, etc.) and
        injects the existing container handle.
        """
        task_id = JobName.from_wire(discovered.task_id)
        attempt_id = discovered.attempt_id
        identity = TaskAttemptIdentity(task_id=task_id, attempt_id=attempt_id)

        request = job_pb2.RunTaskRequest(
            task_id=discovered.task_id,
            attempt_id=attempt_id,
            termination_grace={"milliseconds": discovered.termination_grace.to_ms()},
        )
        config = TaskAttemptConfig(
            task_attempt=identity,
            num_tasks=1,
            request=request,
            cache_dir=Path(discovered.workdir_host_path).parent.parent if discovered.workdir_host_path else Path("/tmp"),
            attempt_uid=AttemptUid(discovered.attempt_uid),
        )

        instance = cls(
            config=config,
            bundle_store=None,
            container_runtime=None,
            worker_metadata=None,
            worker_id=discovered.worker_id,
            controller_address=None,
            task_env=task_env,
            default_task_image=None,
            resolve_image=None,
            port_allocator=port_allocator,
            log_client=log_client,
            poll_interval_seconds=poll_interval_seconds,
            task_outputs=task_outputs,
            container_handle=container_handle,
            initial_status=job_pb2.TASK_STATE_RUNNING,
            egress_dns=egress_dns,
        )
        instance.started_at = Timestamp.now()
        instance.status_message = "adopted"
        instance.workdir = Path(discovered.workdir_host_path) if discovered.workdir_host_path else None
        instance.output_dir = instance.workdir / _OUTPUT_HOST_DIRNAME if instance.workdir is not None else None
        if instance.attempt_uid:
            validate_secret_name(str(instance.attempt_uid))
            instance._secret_dir = worker_secret_root(instance._cache_dir) / str(instance.attempt_uid)
        # Restore host-port reservations and re-mark them taken so the worker
        # never re-allocates an in-use port to a new task after restart.
        instance.ports = dict(discovered.ports)
        port_allocator.reserve(instance.ports.values())
        # The previous worker's DNS filter died with it; the container's resolv.conf still names its address.
        if egress_dns is not None and instance.workdir is not None:
            egress_dns.restore(instance.workdir.name)
        return instance

    def resume_monitoring(self) -> None:
        """Monitor an adopted container until completion.

        Enters the monitor loop directly, skipping bundle download, image
        resolve, container create, and build phases. Used after adopt().
        """
        assert self._container_handle is not None
        handle = self._container_handle

        logger.info(
            "Resuming monitoring for adopted task %s attempt %d (container=%s)",
            self.task_id,
            self.attempt_id,
            self.container_id,
        )

        try:
            log_reader = handle.log_reader()
            outcome = self._monitor_loop(handle, log_reader)
            self._capture_outputs()
            self.transition_to(outcome.state, error=outcome.error, exit_code=outcome.exit_code)
        except Exception as e:
            self._fail_from_exception(job_pb2.TASK_STATE_FAILED, "Monitoring failed", e)
        finally:
            self._cleanup()
            logger.info(
                "Adopted task finished: task_id=%s attempt=%s state=%s exit_code=%s",
                self.task_id,
                self.attempt_id,
                self.status,
                self.exit_code,
            )

    @property
    def container_id(self) -> str | None:
        """Return the container ID from the handle, if available."""
        if self._container_handle:
            return self._container_handle.container_id
        return None

    @property
    def platform_container_id(self) -> str | None:
        """Return the platform container ID from the handle, if available.

        Docker: container hash. K8s: pod name. Process: local-<uuid>.
        """
        if self._container_handle:
            return self._container_handle.container_id
        return None

    def stop(self, force: bool = False) -> None:
        """Stop the container, if running."""
        if force:
            self._stop_state = _StopState.FORCE
        elif self._stop_state == _StopState.RUNNING:
            self._stop_state = _StopState.GRACEFUL
        self._output_stop.set()
        if self._container_handle:
            self._container_handle.stop(force=force)

    @property
    def should_stop(self) -> bool:
        return self._stop_state != _StopState.RUNNING

    def kill(self, term_timeout_ms: int | None = None) -> bool:
        """Stop this attempt, escalating to a force-kill on timeout.

        Issues SIGTERM, waits up to ``term_timeout_ms`` for the container to
        exit, then force-kills if it is still running. Idempotent: returns
        ``False`` without acting when the attempt is already terminal.
        """
        if self.status not in _KILLABLE_STATES:
            return False
        if term_timeout_ms is None:
            term_timeout_ms = self.termination_timeout_ms
        # Signal the execution thread immediately, even with no container yet:
        # this bails an in-progress BUILDING-phase bundle download.
        if not self.has_container:
            self._stop_state = _StopState.FORCE
            self._output_stop.set()
            return True
        try:
            assert self._container_handle is not None
            self.stop(force=False)
            running = (job_pb2.TASK_STATE_RUNNING, job_pb2.TASK_STATE_BUILDING)
            stopped = ExponentialBackoff(initial=0.05, maximum=0.5).wait_until(
                lambda: self.status not in running,
                timeout=Duration.from_ms(term_timeout_ms),
            )
            if not stopped:
                with contextlib.suppress(RuntimeError):
                    self.stop(force=True)
        except RuntimeError:
            # Container was already removed or stopped.
            pass
        return True

    @property
    def has_container(self) -> bool:
        """Whether this attempt has an active container handle."""
        return self._container_handle is not None

    def profile(self, duration_seconds: int, profile_type: job_pb2.ProfileType) -> bytes:
        """Profile the running container process.

        Args:
            duration_seconds: How long to sample
            profile_type: ProfileType message with oneof cpu/memory profiler config

        Returns:
            Raw profile output

        Raises:
            ValueError: If no container handle is available
        """
        if not self._container_handle:
            raise ValueError(f"Task {self.task_id} has no container handle")
        return self._container_handle.profile(duration_seconds, profile_type)

    def exec_in_container(
        self, command: list[str], timeout_seconds: int = 60
    ) -> worker_pb2.Worker.ExecInContainerResponse:
        """Execute a command in this task's container.

        Uses docker exec for Docker containers, subprocess for process containers.
        A negative timeout_seconds means no timeout.
        """
        if not self._container_handle:
            return worker_pb2.Worker.ExecInContainerResponse(error=f"Task {self.task_id} has no container handle")

        container_id = self._container_handle.container_id
        if not container_id:
            return worker_pb2.Worker.ExecInContainerResponse(error="No container ID available")

        effective_timeout: float | None = timeout_seconds if timeout_seconds >= 0 else None

        # Use docker exec for Docker containers, direct exec for process containers
        if isinstance(self._container_handle, DockerContainerHandle):
            result = subprocess.run(
                ["docker", "exec", container_id, *command],
                capture_output=True,
                text=True,
                timeout=effective_timeout,
            )
            return worker_pb2.Worker.ExecInContainerResponse(
                exit_code=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
            )

        # Process runtime: run command directly
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=effective_timeout,
        )
        return worker_pb2.Worker.ExecInContainerResponse(
            exit_code=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )

    def transition_to(
        self,
        state: TaskState,
        *,
        message: str = "",
        error: str | None = None,
        exit_code: int | None = None,
    ) -> None:
        self.status = state
        self.status_message = message
        if is_task_finished(state):
            self.finished_at = Timestamp.now()
            if error:
                self.error = error
            if exit_code is not None:
                self.exit_code = exit_code

    def duration(self) -> Duration | None:
        """Calculate how long the attempt ran.

        Returns:
            Duration from started_at to finished_at, or None if not finished
        """
        if self.finished_at is None:
            return None
        elapsed_ms = self.finished_at.epoch_ms() - self.started_at.epoch_ms()
        return Duration.from_ms(elapsed_ms)

    def to_proto(self) -> job_pb2.TaskStatus:
        proto = job_pb2.TaskStatus(
            task_id=self.task_id.to_wire(),
            state=self.status,
            exit_code=self.exit_code or 0,
            error=self.error or "",
            ports=self.ports,
            current_attempt_id=self.attempt_id,
            container_id=self.platform_container_id or "",
            resource_usage=job_pb2.ResourceUsage(
                memory_mb=self.current_memory_mb,
                memory_peak_mb=self.peak_memory_mb,
                disk_mb=self.disk_mb,
                cpu_millicores=self.current_cpu_millicores,
                process_count=self.process_count,
            ),
            build_metrics=job_pb2.BuildMetrics(
                from_cache=self.build_from_cache,
                image_tag=self.image_tag,
            ),
        )

        # Set timestamp fields using proto Timestamp messages
        if self.started_at is not None:
            proto.started_at.CopyFrom(timestamp_to_proto(self.started_at))
        if self.finished_at is not None:
            proto.finished_at.CopyFrom(timestamp_to_proto(self.finished_at))
        if self.build_started is not None:
            proto.build_metrics.build_started.CopyFrom(timestamp_to_proto(self.build_started))
        if self.build_finished is not None:
            proto.build_metrics.build_finished.CopyFrom(timestamp_to_proto(self.build_finished))
        return proto

    def _check_cancelled(self) -> None:
        """Check if task has been cancelled and raise if so."""
        if self.should_stop:
            raise TaskCancelled("Task was cancelled")

    def _setup(self) -> None:
        """Perform expensive setup work that was deferred from submit_task().

        Allocates ports and creates the working directory. Runs at the start of
        run() on the task thread so the heartbeat RPC returns immediately.
        """
        # Allocate requested ports
        port_names = list(self.request.ports)
        allocated_ports = self._port_allocator.allocate(len(port_names)) if port_names else []
        self.ports = dict(zip(port_names, allocated_ports, strict=True))

        # Create task working directory with attempt isolation
        safe_task_id = self.task_id.to_safe_token()
        self.workdir = self._cache_dir / "workdirs" / f"{safe_task_id}_attempt_{self.attempt_id}"
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.output_dir = self.workdir / _OUTPUT_HOST_DIRNAME
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> None:
        """Execute the full task lifecycle. Intended to run in a background thread.

        The lifecycle is:
        0. Setup: allocate ports, create workdir
        1. Download bundle by bundle ID
        2. Resolve base image
        3. Create container handle
        4. Build phase: run setup_commands (uv sync) - BUILDING state
        5. Run phase: start main command - RUNNING state
        6. Monitor until the command exits
        7. Capture task outputs, then publish the terminal state

        Not valid for adopted tasks — use resume_monitoring() instead.
        """
        if self._bundle_store is None or self._runtime is None:
            raise RuntimeError("Cannot run() an adopted TaskAttempt — use resume_monitoring()")
        logger.info(
            "TaskAttempt starting: task_id=%s attempt=%s num_tasks=%s",
            self.task_id,
            self.attempt_id,
            self.num_tasks,
        )
        try:
            self._check_cancelled()
            self._setup()
            self._check_cancelled()
            self._download_bundle()
            self._check_cancelled()
            self._resolve_image()
            self._check_cancelled()
            self._create_container()
            self._check_cancelled()
            self._build_container()
            self._check_cancelled()
            self._run_container()
            outcome = self._monitor()
            self._capture_outputs()
            self.transition_to(outcome.state, error=outcome.error, exit_code=outcome.exit_code)
        except TaskCancelled:
            self.transition_to(job_pb2.TASK_STATE_KILLED)
        except ContainerInfraError as e:
            self._fail_from_exception(job_pb2.TASK_STATE_WORKER_FAILED, "Infrastructure error", e)
        except Exception as e:
            self._fail_from_exception(job_pb2.TASK_STATE_FAILED, "Task failed", e)
        finally:
            self._cleanup()
            logger.info(
                "TaskAttempt finished: task_id=%s attempt=%s state=%s exit_code=%s",
                self.task_id,
                self.attempt_id,
                self.status,
                self.exit_code,
            )

    def _download_bundle(self) -> None:
        """Stage the code bundle from the configured bundle ID.

        Transitions task to BUILDING state and performs chaos injection checks
        for testing delayed builds.
        """
        self.transition_to(job_pb2.TASK_STATE_BUILDING, message="downloading bundle")
        self.started_at = Timestamp.now()
        self._build_phase_start = time.monotonic()

        download_start = time.monotonic()

        # Chaos injection for testing failures during download
        chaos_raise("worker.bundle_download")

        # Chaos injection for testing delayed builds (for screenshot tests)
        if rule := chaos("worker.building_delay"):
            time.sleep(rule.delay_seconds)

        # Periodically check should_stop during download to support kill during BUILDING
        # (RF-3: For now, we defer kill handling until container starts, as bundle
        # downloads are typically fast. Future work could add cancellation support
        # to BundleStore.extract_bundle_to if long downloads become a problem.)

        assert self.workdir is not None
        workdir_files = dict(self.request.entrypoint.workdir_files)
        for name, blob_id in self.request.entrypoint.workdir_file_refs.items():
            workdir_files[name] = self._bundle_store.get(blob_id)
        self._runtime.stage_bundle(
            bundle_id=self.request.bundle_id,
            workdir=self.workdir,
            workdir_files=workdir_files,
            bundle_store=self._bundle_store,
        )

        logger.info(
            "Bundle staged for task %s in %.2fs",
            self.task_id,
            time.monotonic() - download_start,
        )

    def _resolve_image(self) -> None:
        """Resolve the task image from the request override or cluster config.

        Per-task ``task_image`` on the RunTaskRequest takes precedence over the
        worker's cluster-configured ``default_task_image``. This lets jobs that
        need a custom runtime (e.g. runsc/skopeo for sandboxing untrusted child
        workloads) supply their own image without reconfiguring the cluster.

        No per-job Docker build — the chosen image must already exist in the
        registry. The remote client wraps the entrypoint with uv sync.
        """
        requested = self.request.task_image or self._default_task_image
        if not requested:
            raise ValueError(
                "No task image configured. Pass task_image to submit() or set "
                "defaults.default_task_image in cluster config."
            )
        self.image_tag = self._resolve_image_fn(requested)

        logger.info("Using task image %s for task %s", self.image_tag, self.task_id)

    def _prepare_task_secrets(self, env: dict[str, str], mounts: list[MountSpec]) -> None:
        """Materialize per-attempt secret files and credential_process helpers on host tmpfs."""
        secret_values = task_secret_values(self.request.environment)
        managed_storage = uses_managed_storage_credentials(
            self.request,
            controller_address=self._controller_address,
            job_secrets=secret_values,
        )
        if not (secret_values or managed_storage):
            return
        validate_secret_name(str(self.attempt_uid))
        root = worker_secret_root(self._cache_dir)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._secret_dir = root / str(self.attempt_uid)
        assert self.workdir is not None
        owner = self.workdir.stat()
        extra_files: dict[str, str] | None = None
        if managed_storage:
            assert self._controller_address is not None
            extra_files = managed_storage_secret_files(
                controller_address=self._controller_address,
                task_token=self.request.task_token,
                attempt_uid=str(self.attempt_uid),
            )
        write_task_secrets(
            secret_values,
            self._secret_dir,
            uid=owner.st_uid,
            gid=owner.st_gid,
            extra_files=extra_files,
        )
        mounts.append(MountSpec("task-secrets", str(SECRETS_DIR), MountKind.SECRET, read_only=True))
        env[SECRETS_DIR_ENV] = str(SECRETS_DIR)
        for name, value in secret_file_environment(secret_values).items():
            env.setdefault(name, value)
        if managed_storage:
            env.setdefault(AWS_SHARED_CREDENTIALS_FILE_ENV, str(SECRETS_DIR / AWS_CREDENTIALS_FILENAME))

    def _create_container(self) -> None:
        """Create container handle from config.

        Prepares the container configuration including environment variables,
        mounts, and workdir setup. The actual container is not started yet.
        """
        isolation = task_isolation(self.request.container_profile, self.request.egress_policy)
        iris_env = build_iris_env(
            self,
            self._worker_id,
            self._controller_address if isolation.include_controller_address else None,
            self.request.task_token if isolation.include_task_token else None,
        )
        env = dict(iris_env)
        mounts = list(isolation.mounts)
        if isolation.include_cluster_env:
            env.update(self._task_env)
        env.update(self.request.environment.env_vars)
        self._prepare_task_secrets(env, mounts)
        # CPU tasks on TPU hosts also need to share the cache's package files.
        if self._worker_metadata.device.HasField("tpu"):
            env[UV_LINK_MODE_ENV] = "symlink"
        # The controller owns the process-incarnation identity and the task's
        # credential and shutdown budget. User and cluster env cannot replace them.
        for controller_owned in (IRIS_ATTEMPT_UID_ENV, IRIS_TASK_TOKEN_ENV, TERMINATION_GRACE_ENV):
            env.pop(controller_owned, None)
            if value := iris_env.get(controller_owned):
                env[controller_owned] = value

        # The worker's physical location is authoritative over task-provided env.
        region = self._worker_metadata.attributes.get(WellKnownAttribute.REGION)
        if region and region.string_value:
            env[IRIS_WORKER_REGION_ENV] = region.string_value

        # Get RuntimeEntrypoint proto directly
        rt_ep = self.request.entrypoint

        # Extract timeout from proto (0 or unset means no timeout)
        timeout_seconds = None
        if self.request.HasField("timeout") and self.request.timeout.milliseconds > 0:
            timeout_seconds = self.request.timeout.milliseconds / 1000

        assert self.workdir is not None
        job_id, _ = self.task_id.require_task()

        config = ContainerConfig(
            image=self.image_tag,
            entrypoint=rt_ep,
            env=env,
            resources=self.request.resources if self.request.HasField("resources") else None,
            container_profile=self.request.container_profile,
            timeout_seconds=timeout_seconds,
            termination_grace=self.termination_grace,
            mounts=mounts,
            network_mode=docker_network_mode(isolation.network),
            resolv_conf=self._prepare_resolv_conf(isolation.network),
            workdir_host_path=self.workdir,
            output_host_path=self.output_dir,
            secret_host_path=self._secret_dir,
            task_id=self.task_id.to_wire(),
            attempt_id=self.attempt_id,
            attempt_uid=self.attempt_uid,
            job_id=job_id.to_wire(),
            worker_id=self._worker_id,
            worker_metadata=self._worker_metadata,
            ports=self.ports,
        )

        chaos_raise("worker.create_container")
        self._container_handle = self._runtime.create_container(config)
        logger.info("Container handle created for task %s", self.task_id)

    def _prepare_resolv_conf(self, network: TaskNetwork) -> Path | None:
        """Return the resolv.conf to mount over the container's, if any.

        Starts the DNS filter of an ALLOWLIST task. Without a filter manager,
        as in local process runtimes, an ALLOWLIST task resolves every name.
        """
        if network is TaskNetwork.INTERNET:
            # Docker's embedded resolver on the bridge forwards to the metadata
            # server, which the host filter blocks, and relies on NAT rules
            # gVisor does not apply. Bootstrap's file names public resolvers.
            return Path(EGRESS_RESOLV_CONF)
        if network is TaskNetwork.ALLOWLIST and self._egress_dns is not None:
            assert self.workdir is not None
            return self._egress_dns.start(self.workdir.name, rule_domains(self.request.egress_allow))
        return None

    def _capture_outputs(self) -> None:
        if self._task_outputs is None:
            return
        if self.output_dir is None or not self.output_dir.exists():
            self.output_archive = job_pb2.TaskOutputArchive(
                state=job_pb2.TaskOutputArchive.TASK_OUTPUT_ARCHIVE_STATE_UNAVAILABLE,
                error="output_directory_unavailable",
            )
            return
        if self.should_stop:
            self.output_archive = job_pb2.TaskOutputArchive(
                state=job_pb2.TaskOutputArchive.TASK_OUTPUT_ARCHIVE_STATE_UNAVAILABLE,
                error="cancelled",
            )
            return
        self.status_message = TASK_OUTPUT_FINALIZING_STATUS
        try:
            self.output_archive = capture_task_outputs_for_attempt(
                self.output_dir,
                self._task_outputs,
                self.task_id,
                self.attempt_uid,
                local_root=self._cache_dir / "task-output-archives",
                source_prefix=self._task_env.get("MARIN_PREFIX"),
                stop=self._output_stop,
            )
        finally:
            self.status_message = ""

    def _build_container(self) -> None:
        """Run setup commands (uv sync, pip install, etc) during BUILDING state.

        This is the build phase where dependencies are synced. The container
        handle runs setup_commands in a blocking fashion. If there are no
        setup_commands, this is a no-op.
        """
        assert self._container_handle is not None

        if self.request.entrypoint.setup_commands:
            self.transition_to(job_pb2.TASK_STATE_BUILDING, message="syncing dependencies")
            self.build_started = Timestamp.now()

        def on_build_logs(lines: list[LogLine]) -> None:
            entries = [self._make_log_entry(source=line.source, data=line.data) for line in lines]
            self._push_logs(entries)

        self._container_handle.build(on_logs=on_build_logs)

        self.build_finished = Timestamp.now()
        if self.request.entrypoint.setup_commands:
            logger.info("Build phase completed for task %s", self.task_id)

    def _run_container(self) -> None:
        """Start the container. Task stays in BUILDING until _monitor() confirms readiness."""
        assert self._container_handle is not None

        self._container_handle.run()
        logger.info(
            "Container started for task %s (container_id=%s, ports=%s)",
            self.task_id,
            self.container_id,
            self.ports,
        )

    def _monitor(self) -> _TaskOutcome:
        """Monitor task execution: check status, collect stats, stream logs.

        Polls container status at regular intervals until the container stops.
        Streams logs incrementally into task.logs (single source of truth).
        Collects runtime statistics (CPU, memory, disk).
        Returns the terminal outcome without mutating the attempt to a terminal state.

        Execution timeouts are enforced by the controller, not the worker.
        Profiling is handled centrally by the controller's profile loop thread.
        """
        assert self._container_handle is not None
        assert self.workdir is not None
        handle = self._container_handle

        log_reader = handle.log_reader()
        return self._monitor_loop(handle, log_reader)

    def _monitor_loop(
        self,
        handle: ContainerHandle,
        log_reader: RuntimeLogReader,
    ) -> _TaskOutcome:
        last_disk_check = 0.0
        while True:
            if rule := chaos("worker.task_monitor"):
                time.sleep(rule.delay_seconds)
                return _TaskOutcome(job_pb2.TASK_STATE_FAILED, error="chaos: monitor crashed")

            # Check if we should stop
            if self._stop_state == _StopState.FORCE:
                handle.stop(force=True)
                logger.info("Task %s requested stop; killing container %s", self.task_id, self.container_id)
                # Wait for the runtime to confirm the container has actually
                # exited before reporting KILLED. Without this, downstream
                # consumers race the SIGKILL -> exit window: the worker tells
                # the controller the task is dead while the container is still
                # holding TPU/GPU/file resources during teardown.
                exited = ExponentialBackoff(initial=0.05, maximum=0.5).wait_until(
                    lambda: handle.status().phase == ContainerPhase.STOPPED,
                    timeout=_KILL_EXIT_WAIT_TIMEOUT,
                )
                if not exited:
                    logger.warning(
                        "Task %s container did not exit within %s after SIGKILL; reporting KILLED anyway",
                        self.task_id,
                        _KILL_EXIT_WAIT_TIMEOUT,
                    )
                self._stream_logs(log_reader)  # Capture final logs
                return _TaskOutcome(job_pb2.TASK_STATE_KILLED)

            # Check container status
            status = handle.status()

            if self.status == job_pb2.TASK_STATE_BUILDING and status.phase == ContainerPhase.RUNNING:
                building_duration = time.monotonic() - self._build_phase_start
                logger.info("Task %s BUILDING→RUNNING after %.1fs", self.task_id, building_duration)
                self.transition_to(job_pb2.TASK_STATE_RUNNING)

            if status.phase == ContainerPhase.STOPPED:
                logger.info(
                    "Container exited for task %s (container_id=%s, exit_code=%s, error=%s)",
                    self.task_id,
                    self.container_id,
                    status.exit_code,
                    status.error,
                )
                # Final log fetch before container stops
                self._stream_logs(log_reader)
                if self.should_stop and status.exit_code in (0, 128 + signal.SIGTERM, 128 + signal.SIGKILL):
                    return _TaskOutcome(job_pb2.TASK_STATE_KILLED, exit_code=status.exit_code)

                # Container has stopped
                if status.error:
                    failure_state = job_pb2.TASK_STATE_FAILED
                    if status.error_kind == ContainerErrorKind.INFRA_NOT_FOUND:
                        failure_state = job_pb2.TASK_STATE_WORKER_FAILED
                    return _TaskOutcome(failure_state, error=status.error, exit_code=status.exit_code or -1)
                elif status.exit_code == 0:
                    return _TaskOutcome(job_pb2.TASK_STATE_SUCCEEDED, exit_code=0)
                else:
                    stderr_tail: list[str] = [
                        entry.data for entry in log_reader.read_all() if entry.source == STDERR_SOURCE and entry.data
                    ]
                    stderr_line = stderr_tail[-1] if stderr_tail else None
                    error = _format_exit_error(status.exit_code, status.oom_killed)
                    if stderr_line:
                        error = f"{error}. stderr: {stderr_line}"
                    if status.oom_killed:
                        self._append_log(source=INJECTED_ERROR_SOURCE, data="Container was OOM killed by the kernel")
                    # Promote known TPU bad-node signatures to WORKER_FAILED.
                    tpu_pattern = detect_tpu_init_failure(stderr_tail[-_TPU_STDERR_TAIL_LINES:])
                    if tpu_pattern is not None:
                        logger.warning(
                            "Task %s: TPU bad-node signature %r; promoting FAILED -> WORKER_FAILED",
                            self.task_id,
                            tpu_pattern,
                        )
                        self._append_log(
                            source=INJECTED_ERROR_SOURCE,
                            data=f"iris: TPU bad-node signature detected ({tpu_pattern!r}); "
                            "reporting as worker failure",
                        )
                        return _TaskOutcome(
                            job_pb2.TASK_STATE_WORKER_FAILED,
                            error=f"TPU init failure ({tpu_pattern!r}): {error}",
                            exit_code=status.exit_code or -1,
                        )
                    else:
                        return _TaskOutcome(
                            job_pb2.TASK_STATE_FAILED,
                            error=error,
                            exit_code=status.exit_code or -1,
                        )

            # Stream logs incrementally
            self._stream_logs(log_reader)

            # Collect stats
            try:
                stats = handle.stats()
                if stats.available:
                    self.current_memory_mb = stats.memory_mb
                    self.current_cpu_millicores = stats.cpu_millicores
                    self.process_count = stats.process_count
                    if stats.memory_mb > self.peak_memory_mb:
                        self.peak_memory_mb = stats.memory_mb

                now = time.monotonic()
                if now - last_disk_check >= _DISK_CHECK_INTERVAL_SECONDS:
                    self.disk_mb = handle.disk_usage_mb()
                    last_disk_check = now

                if stats.available:
                    self._emit_task_stat()
            except Exception:
                logger.debug("Stats collection failed for task %s", self.task_id, exc_info=True)

            # Sleep before next poll
            time.sleep(self._poll_interval_seconds)

    def _make_log_entry(self, *, source: str, data: str) -> logging_pb2.LogEntry:
        """Build a LogEntry proto from a source/data pair, classifying its level."""
        entry = logging_pb2.LogEntry(source=source, data=data, level=classify_log_level(source, data))
        entry.timestamp.epoch_ms = Timestamp.now().epoch_ms()
        return entry

    def _emit_task_stat(self) -> None:
        """Append one resource-usage row to the ``iris.task`` stats namespace.

        Non-blocking: queues for the LogClient bg flush. Schema-validation
        ``TypeError`` from the row encoder deliberately propagates.
        """
        table = self._task_stats_table
        if table is None or not self._worker_id:
            return
        usage = job_pb2.ResourceUsage(
            memory_mb=self.current_memory_mb,
            memory_peak_mb=self.peak_memory_mb,
            disk_mb=self.disk_mb,
            cpu_millicores=self.current_cpu_millicores,
            process_count=self.process_count,
        )
        stat = build_task_stat(
            task_id=self.task_id.to_wire(),
            attempt_id=self.attempt_id,
            worker_id=self._worker_id,
            usage=usage,
        )
        table.write([stat])

    def _push_logs(self, entries: list[logging_pb2.LogEntry]) -> None:
        """Push a batch of log entries to the central LogService."""
        if not self._log_client or not entries:
            return
        try:
            self._log_client.write_batch(self._log_key, entries)
        except Exception:
            logger.debug("Failed to push %d logs for task %s", len(entries), self.task_id, exc_info=True)

    def _append_log(self, *, source: str, data: str) -> None:
        """Push a single log entry (for rare events like errors)."""
        self._push_logs([self._make_log_entry(source=source, data=data)])

    def _fail_from_exception(self, state: TaskState, summary: str, exc: Exception) -> None:
        """Log ``exc``'s traceback as an injected error and move to a terminal ``state``.

        ``summary`` heads the log line (e.g. "Task failed"); the formatted
        traceback becomes both the log body and the terminal error stored on
        the attempt.
        """
        error_msg = format_exception_with_traceback(exc)
        self._append_log(source=INJECTED_ERROR_SOURCE, data=f"{summary}:\n{error_msg}")
        self.transition_to(state, error=error_msg)

    def _stream_logs(self, reader: RuntimeLogReader) -> None:
        """Fetch new logs from container and push as a batch."""
        try:
            entries = [self._make_log_entry(source=line.source, data=line.data) for line in reader.read()]
            self._push_logs(entries)
        except Exception:
            logger.debug("Log streaming failed for task %s", self.task_id, exc_info=True)

    def _cleanup(self) -> None:
        """Clean up task resources: container, ports, image protection, workdir.

        Idempotent - safe to call multiple times. Logs errors instead of
        silently swallowing them (RF-5 fix).

        Container is removed here because logs are already streamed into task.logs
        during monitoring. This releases TPU devices that would otherwise remain
        busy until the container is removed.
        """
        if self.cleanup_done:
            return
        self.cleanup_done = True

        # Flush buffered log entries so they reach the server before the task
        # is reported as complete. The client is shared across tasks so we
        # flush rather than close.
        if self._log_client is not None:
            try:
                self._log_client.flush()
            except Exception as e:
                logger.debug("Failed to flush logs for task %s: %s", self.task_id, e)

        # Clean up container handle (logs already captured in monitor loop)
        if self._container_handle:
            try:
                self._container_handle.cleanup()
            except Exception as e:
                logger.warning("Failed to cleanup container handle for task %s: %s", self.task_id, e)

        if self._secret_dir is not None and self._secret_dir.exists():
            try:
                shutil.rmtree(self._secret_dir)
            except OSError:
                logger.exception("Failed to remove secret files for task %s", self.task_id)

        if self._egress_dns is not None and self.workdir is not None:
            try:
                self._egress_dns.stop(self.workdir.name)
            except Exception as e:
                logger.warning("Failed to stop DNS filter for task %s: %s", self.task_id, e)

        # Release ports
        try:
            self._port_allocator.release(list(self.ports.values()))
        except Exception as e:
            logger.warning("Failed to release ports for task %s: %s", self.task_id, e)

        # Remove working directory (handle.cleanup() already released backing storage)
        if self.workdir and self.workdir.exists():
            try:
                shutil.rmtree(self.workdir)
            except Exception as e:
                logger.warning("Failed to remove %s: %s", self.workdir, e)
