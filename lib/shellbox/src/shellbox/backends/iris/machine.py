# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run a registry image as a gVisor Iris job and exec into its container."""

import asyncio
import base64
import logging
import math
import re
import shlex
import tarfile
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.cli.connect import ControllerEndpoint, connect_controller
from iris.client import IrisClient, Job, Task
from iris.cluster.constraints import Constraint, ConstraintOp
from iris.cluster.runtime.sandbox import SANDBOX_IMAGE_WORKDIR_CAPABILITY
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec
from iris.resources.limits import SANDBOX_STORAGE_LIMIT_CAPABILITY, ResourceLimitReason
from iris.resources.state import TaskState
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.compression import IRIS_RPC_COMPRESSIONS
from iris.rpc.controller_connect import ControllerServiceClientSync
from iris.rpc.errors import DEFAULT_RETRY_MAX_ATTEMPTS, DEFAULT_RETRY_MAX_ELAPSED
from rigging.secrets import SecretSpec, resolve_secret_spec
from rigging.timing import Duration, ExponentialBackoff, retry_with_backoff

from shellbox.image import RegistryImage
from shellbox.machine import (
    LINUX_PROCESS_CAPABILITIES,
    Backend,
    Command,
    CommandSemantics,
    DiskLimitExceeded,
    ExecutionRequirements,
    ExitReason,
    MachineSpec,
    MachineTerminated,
    NetworkPolicy,
    ProcessScope,
    Result,
    UnsupportedMachineSpec,
    check_execution_requirements,
)
from shellbox.process_session import (
    PROBE_PROCESS_GROUP_COMMAND,
    PROCESS_GROUP_ABSENT_EXIT_CODE,
    await_cleanup,
    finish_owned,
    own_cleanup,
)
from shellbox.task import Task as SandboxTask
from shellbox.task import TaskSpec

logger = logging.getLogger(__name__)
INTERRUPT_TIMEOUT = 10
PROCESS_GROUP_PROBE_INTERVAL = 0.05
IRIS_CAPABILITIES = LINUX_PROCESS_CAPABILITIES | {"retained_command_cancellation"}

# Linux caps one exec argument at 128 KiB. Base64-encoded 64 KiB chunks leave
# room for the surrounding shell script and target path.
TRANSFER_CHUNK_BYTES = 64 * 1024
DEFAULT_MEMORY_MB = 2048
DEFAULT_DISK_MB = 10240
DEFAULT_SCHEDULING_TIMEOUT = 600
IDLE_ENTRYPOINT = "trap 'exit 0' TERM INT; sleep infinity & wait"
"""Keeps the sandbox alive for exec while exiting promptly when Iris stops it."""
DEFAULT_JOB_TTL = 6 * 60 * 60
RPC_PADDING_SECONDS = 60
# How long ``close`` waits for admitted execs to end after it cancels the sandbox job.
CLOSE_DRAIN_SECONDS = 60
TERMINAL_STATUS_TIMEOUT = Duration.from_seconds(15)
EXEC_SHED_BACKOFF = ExponentialBackoff(initial=0.5, maximum=10.0, factor=2.0)
# How much of each stuck exec's command ``close`` quotes when the drain times out.
STUCK_EXEC_PREVIEW_CHARS = 120

# ALLOW reaches public internet addresses only; neither mode reaches the cluster.
EGRESS_POLICIES = {
    NetworkPolicy.ALLOW: job_pb2.EGRESS_POLICY_INTERNET,
    NetworkPolicy.DENY: job_pb2.EGRESS_POLICY_NONE,
}


def _exec_was_shed(error: Exception) -> bool:
    """The controller refused the exec before running it because its exec pool was full.

    Only this refusal is retried: after any other error the command may already have run.
    """
    return isinstance(error, ConnectError) and error.code == Code.RESOURCE_EXHAUSTED


@dataclass(frozen=True)
class ExecOutput:
    """The completed command's exit code and text output from one Iris container exec."""

    exit_code: int
    stdout: str
    stderr: str


class IrisMachine:
    """One Iris task container; file transfer uses bounded base64 exec calls."""

    def __init__(
        self,
        endpoint: ControllerEndpoint,
        client: IrisClient,
        rpc: ControllerServiceClientSync,
        job: Job,
        task: Task,
        spec: MachineSpec,
    ):
        self.endpoint = endpoint
        self.client = client
        self.rpc = rpc
        self.job = job
        self.task = task
        self.spec = spec
        self._closed = False
        self._container_user: tuple[str, str] | None = None
        # Guards ``_closed`` and ``_in_flight`` so ``close`` cannot interleave with an exec attempt's
        # check-then-send; it can only wait for attempts that already passed the check.
        self._admission = threading.Condition()
        self._in_flight: dict[str, list[str]] = {}

    def _exec_sync(self, argv: list[str], timeout: float | None = None) -> ExecOutput:
        seconds = math.ceil(timeout) if timeout is not None else -1
        request = controller_pb2.Controller.ExecInContainerRequest(
            task_id=self.task.task_id.to_wire(), command=argv, timeout_seconds=seconds
        )
        timeout_ms = (seconds + RPC_PADDING_SECONDS) * 1000 if seconds >= 0 else DEFAULT_JOB_TTL * 1000

        def attempt() -> controller_pb2.Controller.ExecInContainerResponse:
            # Explicit close can race with an exec retry after controller load shedding.
            with self._admission:
                if self._closed:
                    raise RuntimeError("Machine is closed")
                attempt_id = uuid.uuid4().hex
                self._in_flight[attempt_id] = argv
            try:
                return self.rpc.exec_in_container(request, timeout_ms=timeout_ms)
            finally:
                with self._admission:
                    del self._in_flight[attempt_id]
                    self._admission.notify_all()

        try:
            response = retry_with_backoff(
                attempt,
                retryable=_exec_was_shed,
                max_attempts=DEFAULT_RETRY_MAX_ATTEMPTS,
                max_elapsed=DEFAULT_RETRY_MAX_ELAPSED,
                backoff=EXEC_SHED_BACKOFF,
                operation=f"Iris exec in {self.task.task_id}",
            )
        except ConnectError as error:
            self._raise_if_terminated(error)
            raise
        if response.error:
            error = RuntimeError(f"Iris exec failed: {response.error}")
            self._raise_if_terminated(error)
            raise error
        return ExecOutput(exit_code=response.exit_code, stdout=response.stdout, stderr=response.stderr)

    def _raise_if_terminated(self, cause: Exception) -> None:
        """Raise ``MachineTerminated`` from ``cause`` when the sandbox task is no longer running."""
        status = self.task.status()
        if self.spec.storage_mb is not None and status.state == TaskState.RUNNING:
            # Exec can fail before the controller observes kubelet eviction.
            # Wait for that terminal evidence instead of losing the disk signal.
            def terminal() -> bool:
                nonlocal status
                status = self.task.status()
                return status.state != TaskState.RUNNING

            ExponentialBackoff(initial=0.25, maximum=2).wait_until(terminal, TERMINAL_STATUS_TIMEOUT)
        if status.state != TaskState.RUNNING:
            if status.error_message.startswith(f"{ResourceLimitReason.DISK}:"):
                raise DiskLimitExceeded(status.error_message) from cause
            raise MachineTerminated(
                f"Iris sandbox task {self.task.task_id} is {status.state}: {status.error_message or cause}"
            ) from cause

    async def _script(self, script: str, timeout: float | None = None) -> ExecOutput:
        return await asyncio.to_thread(self._exec_sync, ["sh", "-c", script], timeout)

    async def _checked(self, script: str) -> str:
        response = await self._script(script)
        if response.exit_code:
            raise RuntimeError(f"Iris command failed ({response.exit_code}): {response.stderr or response.stdout}")
        return response.stdout

    async def _upload_bytes(self, data: bytes, target: str) -> None:
        quoted = shlex.quote(target)
        await self._checked(f"mkdir -p {shlex.quote(str(PurePosixPath(target).parent))} && : > {quoted}")
        for offset in range(0, len(data), TRANSFER_CHUNK_BYTES):
            encoded = base64.b64encode(data[offset : offset + TRANSFER_CHUNK_BYTES]).decode("ascii")
            await self._checked(f"printf '%s' {encoded} | base64 -d >> {quoted}")

    async def _download_bytes(self, source: str, limit: int | None = None) -> tuple[bytes, bool]:
        quoted = shlex.quote(source)
        size = int((await self._checked(f"wc -c < {quoted}")).strip())
        count = size if limit is None else min(size, limit)
        chunks = []
        for offset in range(0, count, TRANSFER_CHUNK_BYTES):
            length = min(TRANSFER_CHUNK_BYTES, count - offset)
            encoded = await self._checked(f"tail -c +{offset + 1} {quoted} | head -c {length} | base64")
            chunks.append(base64.b64decode(encoded))
        return b"".join(chunks), size > count

    async def _user_identity(self) -> tuple[str, str]:
        """The ``(uid, name)`` the container runs commands as; Iris exec cannot switch users."""
        if self._container_user is None:
            uid, name = (await self._checked("id -u && id -un")).split()
            self._container_user = (uid, name)
        return self._container_user

    async def open_process_scope(self) -> ProcessScope:
        raise UnsupportedMachineSpec("Iris does not provide confirmed scoped descendant teardown")

    async def run(self, command: Command) -> Result:
        if self._closed:
            raise RuntimeError("Machine is closed")
        if command.user is not None and command.user not in await self._user_identity():
            uid, name = await self._user_identity()
            raise UnsupportedMachineSpec(
                f"Iris runs every command as the container user {name} ({uid}); cannot run as {command.user}"
            )
        if not command.argv:
            raise ValueError("Command argv is empty")
        if command.output_limit_bytes < 0:
            raise ValueError("Output limit must be nonnegative")
        prefix = f"/tmp/.shellbox-{uuid.uuid4().hex}"
        await self._checked(f"mkdir -m 700 {shlex.quote(prefix)}")
        stdin_path, stdout_path, stderr_path = (f"{prefix}/{part}" for part in ("in", "out", "err"))
        try:
            if command.stdin:
                await self._upload_bytes(command.stdin, stdin_path)
            environment = {**self.spec.env, **command.env}
            if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) for key in environment):
                raise ValueError("Environment variable names must be shell identifiers")
            exports = "\n".join(f"export {key}={shlex.quote(value)}" for key, value in environment.items())
            body = (
                f"{exports}\ncd {shlex.quote(command.cwd or self.spec.workdir)} || exit 1\n"
                f"exec {shlex.join(command.argv)} "
                f"< {shlex.quote(stdin_path) if command.stdin else '/dev/null'} "
                f"> {shlex.quote(stdout_path)} 2> {shlex.quote(stderr_path)}"
            )
            # Publish the group before executing the command. The stop marker also
            # fences an exec that the controller admits only after cancellation.
            grouped = (
                f"printf '%s\\n' \"$$\" > {shlex.quote(prefix + '/pid')}\n"
                f"[ ! -e {shlex.quote(prefix + '/stop')} ] || exit 0\n"
                f"{body}"
            )
            # Waiting in the outer shell keeps setsid from being a group leader
            # and detaching from the RPC before the command has finished.
            script = f'setsid sh -c {shlex.quote(grouped)} & wait "$!"'
            execution = asyncio.create_task(self._script(script))
            try:
                response = await asyncio.wait_for(asyncio.shield(execution), timeout=command.timeout)
                stdout, stdout_truncated = await self._download_bytes(stdout_path, command.output_limit_bytes)
                stderr, stderr_truncated = await self._download_bytes(stderr_path, command.output_limit_bytes)
                return Result(response.exit_code, stdout, stderr, stdout_truncated, stderr_truncated, ExitReason.EXITED)
            except (TimeoutError, asyncio.CancelledError) as interruption:
                try:
                    await finish_owned(own_cleanup(self._interrupt_command(prefix, execution)))
                except Exception as error:
                    logger.exception("Cannot stop the Iris command process group")
                    interruption.add_note(f"Command cleanup failed ({type(error).__name__})")
                    await finish_owned(own_cleanup(self.close()))
                    raise interruption from error
                if isinstance(interruption, asyncio.CancelledError):
                    raise
                return Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
        finally:
            if not self._closed:
                await await_cleanup(own_cleanup(self._remove_command_files(prefix)))

    async def _remove_command_files(self, prefix: str) -> None:
        await self._checked(f"rm -rf {shlex.quote(prefix)}")

    async def _interrupt_command(self, prefix: str, execution: asyncio.Task[ExecOutput]) -> None:
        async with asyncio.timeout(INTERRUPT_TIMEOUT):
            await self._checked(f"touch {shlex.quote(prefix + '/stop')}")
            while True:
                pid = await self._script(f"cat {shlex.quote(prefix + '/pid')}")
                if pid.exit_code == 0:
                    group = int(pid.stdout.strip())
                    if group <= 1:
                        raise RuntimeError("Iris exec supplied an invalid process-group ID")
                    break
                if execution.done():
                    execution.result()
                    return
                await asyncio.sleep(PROCESS_GROUP_PROBE_INTERVAL)
            await self._script(f'kill -KILL "-{group}"')
            while True:
                probe = await asyncio.to_thread(
                    self._exec_sync, ["sh", "-c", PROBE_PROCESS_GROUP_COMMAND, "probe-command", str(group)]
                )
                if probe.exit_code == PROCESS_GROUP_ABSENT_EXIT_CODE:
                    break
                if probe.exit_code:
                    raise RuntimeError(f"Cannot inspect Iris command group: {probe.stderr}")
                await asyncio.sleep(PROCESS_GROUP_PROBE_INTERVAL)
            await asyncio.shield(execution)

    async def upload(self, source: Path, target: str) -> None:
        if source.is_dir():
            with tempfile.NamedTemporaryFile(suffix=".tar.gz") as archive:
                with tarfile.open(archive.name, "w:gz") as tar:
                    tar.add(source, arcname=".")
                remote_archive = f"/tmp/.shellbox-{uuid.uuid4().hex}.tar.gz"
                await self._upload_bytes(Path(archive.name).read_bytes(), remote_archive)
            try:
                await self._checked(
                    f"mkdir -p {shlex.quote(target)} && tar xzf {shlex.quote(remote_archive)} -C {shlex.quote(target)}"
                )
            finally:
                await self._script(f"rm -f {shlex.quote(remote_archive)}")
            return
        await self._upload_bytes(source.read_bytes(), target)

    async def download(self, source: str, target: Path) -> None:
        probe = await self._script(f"test -d {shlex.quote(source)}")
        if probe.exit_code == 0:
            remote_archive = f"/tmp/.shellbox-{uuid.uuid4().hex}.tar.gz"
            await self._checked(f"tar czf {shlex.quote(remote_archive)} -C {shlex.quote(source)} .")
            try:
                data, _ = await self._download_bytes(remote_archive)
                target.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(suffix=".tar.gz") as archive:
                    Path(archive.name).write_bytes(data)
                    with tarfile.open(archive.name, "r:gz") as tar:
                        tar.extractall(target, filter="data")
            finally:
                await self._script(f"rm -f {shlex.quote(remote_archive)}")
            return
        data, _ = await self._download_bytes(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def _drain_in_flight(self) -> None:
        with self._admission:
            if self._admission.wait_for(lambda: not self._in_flight, timeout=CLOSE_DRAIN_SECONDS):
                return
            stuck = [shlex.join(argv)[:STUCK_EXEC_PREVIEW_CHARS] for argv in self._in_flight.values()]
        raise RuntimeError(
            f"{len(stuck)} Iris exec(s) still in flight {CLOSE_DRAIN_SECONDS} s after terminating the sandbox: "
            + "; ".join(stuck)
        )

    async def close(self) -> None:
        with self._admission:
            if self._closed:
                return
            self._closed = True
        try:
            await asyncio.to_thread(self.job.cancel)
            # Terminating the task ends execs the controller already admitted and refuses later ones,
            # so attempts that passed the closed check return; once they have, none can start.
            await asyncio.to_thread(self._drain_in_flight)
        finally:
            try:
                await asyncio.to_thread(self.client.shutdown)
            finally:
                self.endpoint.close()


class IrisMachineFactory:
    """Submit a CPU-only gVisor job from a registry image.

    Secret references are resolved only at job submission. A factory configured
    with secrets must be reserved for trusted private grading, never actor jobs.
    """

    backend: Backend = Backend.IRIS

    def __init__(
        self,
        *,
        cluster: str | None = None,
        controller_url: str | None = None,
        scheduling_timeout: int = DEFAULT_SCHEDULING_TIMEOUT,
        job_ttl: int = DEFAULT_JOB_TTL,
        disk_mb: int = DEFAULT_DISK_MB,
        pool: str | None = None,
        priority_band: job_pb2.PriorityBand = job_pb2.PRIORITY_BAND_INHERIT,
        secret_env: Mapping[str, SecretSpec] | None = None,
        constraints: Sequence[Constraint] | None = None,
    ):
        if (cluster is None) == (controller_url is None):
            raise ValueError("Specify exactly one Iris cluster or controller URL")
        self.cluster = cluster
        self.controller_url = controller_url
        self.scheduling_timeout = scheduling_timeout
        self.job_ttl = job_ttl
        self.disk_mb = disk_mb
        self.pool = pool
        self.priority_band = priority_band
        self.secret_env = dict(secret_env or {})
        self.constraints = list(constraints or [])

    def _check_spec(self, spec: MachineSpec) -> RegistryImage:
        if spec.gpus:
            raise UnsupportedMachineSpec("The Iris machine factory does not provide GPU allocation")
        if not isinstance(spec.source, RegistryImage):
            raise UnsupportedMachineSpec("Iris requires a registry image reference")
        return spec.source

    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        source = self._check_spec(spec)
        check_execution_requirements(
            requirements,
            spec,
            semantics=CommandSemantics.LINUX_PROCESS,
            capabilities=IRIS_CAPABILITIES,
            image_reference=source.reference,
        )

    async def create(self, spec: MachineSpec) -> IrisMachine:
        machine = await asyncio.to_thread(self._submit_sync, spec, self._check_spec(spec))
        try:
            deadline = time.monotonic() + self.scheduling_timeout
            while time.monotonic() < deadline:
                try:
                    status = await asyncio.to_thread(machine.task.status)
                except ConnectError as error:
                    if error.code != Code.NOT_FOUND:
                        raise
                else:
                    if status.state == TaskState.RUNNING:
                        prepared = await machine._script("command -v setsid && test -r /proc/1/stat")
                        if prepared.exit_code:
                            raise UnsupportedMachineSpec(
                                "Iris task images require setsid and /proc for command cancellation"
                            )
                        created = await asyncio.to_thread(machine._exec_sync, ["mkdir", "-p", spec.workdir])
                        if created.exit_code:
                            raise RuntimeError(f"Failed to create Iris workdir {spec.workdir}: {created.stderr}")
                        return machine
                    if status.state not in (TaskState.PENDING, TaskState.BUILDING, TaskState.ASSIGNED):
                        machine._raise_if_terminated(RuntimeError(status.error_message))
                await asyncio.sleep(2)
            raise TimeoutError(f"Iris sandbox did not start within {self.scheduling_timeout} seconds")
        except BaseException:
            await machine.close()
            raise

    @staticmethod
    def check_task(spec: TaskSpec) -> None:
        """Only a singleton can use the task pod's resource limits."""
        if len(spec.containers) != 1:
            raise UnsupportedMachineSpec("Iris requires exactly one sandbox per task")
        member = spec.primary_container
        if member.entrypoint is not None or member.arguments is not None:
            raise UnsupportedMachineSpec("Iris sandbox startup overrides are unsupported")

    async def create_task(self, spec: TaskSpec) -> SandboxTask:
        self.check_task(spec)
        machine = await self.create(spec.primary_container.machine)
        return SandboxTask({spec.primary: machine}, spec, machine.close)

    def _check_backend(self, backends: Sequence[controller_pb2.Controller.BackendSummary], spec: MachineSpec) -> None:
        if spec.storage_mb is None:
            return
        if (
            len(backends) != 1
            or backends[0].kind != "kubernetes"
            or SANDBOX_STORAGE_LIMIT_CAPABILITY not in backends[0].capabilities
        ):
            raise UnsupportedMachineSpec(
                "Declared Iris storage limits require a direct Kubernetes controller "
                "advertising sandbox-storage-limit"
            )

    def _submit_sync(self, spec: MachineSpec, source: RegistryImage) -> IrisMachine:
        endpoint = connect_controller(cluster_name=self.cluster, controller_url=self.controller_url)
        url, credentials = endpoint.url, endpoint.credentials
        client = None
        job = None
        try:
            client = IrisClient.remote(url, workspace=None, credentials=credentials)
            rpc = ControllerServiceClientSync(
                address=url,
                timeout_ms=RPC_PADDING_SECONDS * 1000,
                interceptors=credentials.interceptors() if credentials is not None else [],
                accept_compression=IRIS_RPC_COMPRESSIONS,
                send_compression=None,
            )
            backends = rpc.list_backends(controller_pb2.Controller.ListBackendsRequest()).backends
            self._check_backend(backends, spec)
            job = client.submit(
                # Process 1 must exit on the stop signal, or a cancelled machine keeps its node
                # capacity for the whole termination grace period.
                entrypoint=Entrypoint.from_command("sh", "-c", IDLE_ENTRYPOINT),
                name=f"shellbox-{uuid.uuid4().hex}",
                environment=EnvironmentSpec(
                    setup_scripts=[],
                    env_vars={name: resolve_secret_spec(ref).value for name, ref in self.secret_env.items()},
                ),
                resources=ResourceSpec(
                    cpu=spec.cpus or 1,
                    memory=(spec.memory_mb or DEFAULT_MEMORY_MB) * 1024 * 1024,
                    disk=(spec.storage_mb or self.disk_mb) * 1024 * 1024,
                ),
                task_image=source.reference,
                container_profile=job_pb2.CONTAINER_PROFILE_SANDBOX,
                egress_policy=EGRESS_POLICIES[spec.network],
                scheduling_timeout=Duration.from_seconds(self.scheduling_timeout),
                timeout=Duration.from_seconds(self.job_ttl),
                replicas=1,
                priority_band=self.priority_band,
                constraints=[
                    *self.constraints,
                    *([Constraint.create(key="pool", op=ConstraintOp.EQ, value=self.pool)] if self.pool else []),
                ],
                max_retries_failure=0,
                max_retries_preemption=0,
            )
            return IrisMachine(endpoint, client, rpc, job, job.task(0), spec)
        except BaseException:
            try:
                if job is not None:
                    job.cancel()
            finally:
                try:
                    if client is not None:
                        client.shutdown()
                finally:
                    endpoint.close()
            raise


class KubernetesIrisMachineFactory(IrisMachineFactory):
    """Prepared-image task pods whose /app is not masked by a worker workdir."""

    def _check_backend(self, backends: Sequence[controller_pb2.Controller.BackendSummary], spec: MachineSpec) -> None:
        if (
            len(backends) != 1
            or backends[0].kind != "kubernetes"
            or SANDBOX_IMAGE_WORKDIR_CAPABILITY not in backends[0].capabilities
        ):
            raise UnsupportedMachineSpec(
                "Prepared Iris tasks require a direct Kubernetes controller advertising sandbox-image-workdir"
            )
        super()._check_backend(backends, spec)
