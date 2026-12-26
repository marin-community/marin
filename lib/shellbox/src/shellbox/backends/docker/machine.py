# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Docker reference implementation of the machine contract."""

import asyncio
import logging
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from shellbox.image import DockerBuildContext, DockerfileSource, RegistryImage, stage_image
from shellbox.machine import (
    LINUX_PROCESS_CAPABILITIES,
    Backend,
    Command,
    DockerImage,
    ExitReason,
    MachineCapability,
    MachineOperationFailed,
    MachineSpec,
    MachineStartupRefused,
    NetworkPolicy,
    OutputRetention,
    ProcessMachine,
    ProcessScope,
    Result,
    UnsupportedMachineSpec,
    exited_result,
    extend_bounded_window,
    matches_execution_requirements,
)
from shellbox.process_session import (
    PROBE_PROCESS_GROUP_COMMAND,
    PROCESS_GROUP_ABSENT_EXIT_CODE,
    SubprocessSession,
    acquire_owned,
)
from shellbox.task import MachineFactory

logger = logging.getLogger(__name__)
IMAGE_PLATFORM = "linux/amd64"

# The parent waits so setsid is not a process-group leader and cannot detach.
# Keep stdin available because non-interactive shells redirect background jobs to /dev/null.
START_COMMAND = 'exec 3<&0; setsid "$@" <&3 3<&- & wait "$!"'
PROCESS_GROUP_PREFIX = b"SHELLBOX_PGID:"
PROCESS_GROUP_HEADER_LIMIT_BYTES = 64
RUN_COMMAND = f'printf "{PROCESS_GROUP_PREFIX.decode()}%s\\n" "$$"; exec "$@"'
INTERRUPT_TIMEOUT = 10
PROCESS_GROUP_PROBE_INTERVAL = 0.05
OUTPUT_READ_CHUNK_BYTES = 64 * 1024
KILL_PROCESS_GROUP_COMMAND = 'kill -KILL "-$1"'


@dataclass(frozen=True)
class DockerCommandResult:
    exit_code: int
    stdout: bytes
    stderr: bytes


async def _read_limited(
    stream: asyncio.StreamReader,
    limit: int,
    process_group: asyncio.Future[int] | None = None,
    retention: OutputRetention = OutputRetention.HEAD,
) -> bytes:
    header = bytearray()
    if process_group is not None:
        for _ in range(PROCESS_GROUP_HEADER_LIMIT_BYTES):
            byte = await stream.read(1)
            header.extend(byte)
            if byte in (b"", b"\n"):
                break
        value = header.removeprefix(PROCESS_GROUP_PREFIX).rstrip(b"\n")
        if header.startswith(PROCESS_GROUP_PREFIX) and header.endswith(b"\n") and value.isdigit() and int(value) > 1:
            process_group.set_result(int(value))
            header.clear()
    # Docker can send exec-start errors before the wrapper emits its header.
    retained = header[: limit + 1]
    while chunk := await stream.read(OUTPUT_READ_CHUNK_BYTES):
        # One extra byte makes the final length distinguish an exactly-at-limit stream.
        extend_bounded_window(retained, chunk, limit + 1, retention)
    return bytes(retained)


async def docker(
    *args: str,
    stdin: bytes = b"",
    timeout: float | None = None,
    output_limit_bytes: int | None = None,
    process_group: asyncio.Future[int] | None = None,
    retention: OutputRetention = OutputRetention.HEAD,
) -> DockerCommandResult:
    assert process_group is None or output_limit_bytes is not None
    process = await asyncio.create_subprocess_exec(
        "docker", *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    assert process.stdout is not None and process.stderr is not None and process.stdin is not None
    try:
        async with asyncio.timeout(timeout):
            if output_limit_bytes is None:
                stdout, stderr = await process.communicate(stdin)
            else:
                async with asyncio.TaskGroup() as readers:
                    stdout_task = readers.create_task(
                        _read_limited(process.stdout, output_limit_bytes, process_group, retention)
                    )
                    stderr_task = readers.create_task(
                        _read_limited(process.stderr, output_limit_bytes, retention=retention)
                    )
                    try:
                        process.stdin.write(stdin)
                        await process.stdin.drain()
                    except (BrokenPipeError, ConnectionResetError):
                        # A command can finish before it reads all of stdin.
                        pass
                    finally:
                        process.stdin.close()
                    await process.wait()
                stdout, stderr = stdout_task.result(), stderr_task.result()
    except BaseException:
        if process.returncode is None:
            process.kill()
        async with asyncio.TaskGroup() as readers:
            readers.create_task(_read_limited(process.stdout, 0))
            readers.create_task(_read_limited(process.stderr, 0))
            await process.wait()
        raise
    assert process.returncode is not None
    return DockerCommandResult(process.returncode, stdout, stderr)


def _exec_arguments(name: str, workdir: str, command: Command) -> list[str]:
    args = ["exec", "-i"]
    if directory := command.cwd or workdir:
        args.extend(("-w", directory))
    if command.user is not None:
        args.extend(("--user", command.user))
    for key, value in command.env.items():
        args.extend(("-e", f"{key}={value}"))
    args.extend(
        (
            name,
            "/bin/sh",
            "-c",
            START_COMMAND,
            "shellbox-start",
            "/bin/sh",
            "-c",
            RUN_COMMAND,
            "shellbox-command",
            *command.argv,
        )
    )
    return args


class DockerMachine(ProcessMachine):
    """One Docker container with a writable filesystem."""

    def __init__(self, name: str, spec: MachineSpec):
        self.name = name
        self.spec = spec
        self._closed = False

    async def open_process(self, command: Command) -> SubprocessSession:
        """Keep one docker exec attached to the foreground guest process."""
        if self._closed:
            raise RuntimeError("Machine is closed")
        if not command.argv or command.stdin or command.timeout is not None:
            raise ValueError("Process sessions require argv and own stdin and their lifetime")
        if command.output_limit_bytes < 0:
            raise ValueError("Output limit must be nonnegative")
        args = ["docker", *_exec_arguments(self.name, self.spec.workdir, command)]

        async def acquire() -> SubprocessSession:
            process = await asyncio.create_subprocess_exec(
                *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            group: int | None = None

            async def stop() -> None:
                try:
                    if group is not None:
                        await self._interrupt(group, command.user)
                    else:
                        await self.close()
                except Exception:
                    await self.close()
                    raise
                finally:
                    if process.returncode is None:
                        process.kill()

            session = SubprocessSession(process, stop=stop, stderr_limit=command.output_limit_bytes)
            try:
                assert process.stdout is not None
                async with asyncio.timeout(INTERRUPT_TIMEOUT):
                    header = await process.stdout.readuntil(b"\n")
                value = header.removeprefix(PROCESS_GROUP_PREFIX).rstrip(b"\n")
                if (
                    len(header) > PROCESS_GROUP_HEADER_LIMIT_BYTES
                    or not header.startswith(PROCESS_GROUP_PREFIX)
                    or not value.isdigit()
                    or int(value) <= 1
                ):
                    raise MachineOperationFailed("Docker exec did not supply a process-group ID")
                group = int(value)
                return session
            except BaseException:
                await session.close()
                raise

        return await acquire_owned(asyncio.create_task(acquire()))

    async def open_process_scope(self) -> ProcessScope:
        raise UnsupportedMachineSpec("Docker does not provide confirmed scoped descendant teardown")

    async def run(self, command: Command) -> Result:
        if self._closed:
            raise RuntimeError("Machine is closed")
        if not command.argv:
            raise ValueError("Command argv is empty")
        if command.output_limit_bytes < 0:
            raise ValueError("Output limit must be nonnegative")
        args = _exec_arguments(self.name, self.spec.workdir, command)
        process_group: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        try:
            completed = await docker(
                *args,
                stdin=command.stdin,
                timeout=command.timeout,
                output_limit_bytes=command.output_limit_bytes,
                process_group=process_group,
                retention=command.retain_output,
            )
        except (TimeoutError, asyncio.CancelledError) as interruption:
            try:
                if not process_group.done():
                    raise MachineOperationFailed("Docker exec did not supply a process-group ID")
                await self._interrupt(process_group.result(), command.user)
            except Exception:
                logger.exception("Cannot stop the Docker command process group")
                try:
                    await self.close()
                finally:
                    raise interruption
            if isinstance(interruption, asyncio.CancelledError):
                raise
            return Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
        except Exception:
            await self.close()
            raise
        return exited_result(completed.exit_code, completed.stdout, completed.stderr, command)

    async def _interrupt(self, process_group: int, user: str | None) -> None:
        args = ["exec"]
        if user is not None:
            args.extend(("--user", user))
        async with asyncio.timeout(INTERRUPT_TIMEOUT):
            result = await docker(
                *args, self.name, "/bin/sh", "-c", KILL_PROCESS_GROUP_COMMAND, "stop-command", str(process_group)
            )
            # A group signal can succeed while members with different UIDs remain alive.
            while True:
                probe = await docker(
                    "exec",
                    "--user",
                    "0",
                    self.name,
                    "/bin/sh",
                    "-c",
                    PROBE_PROCESS_GROUP_COMMAND,
                    "probe-command",
                    str(process_group),
                )
                if probe.exit_code == PROCESS_GROUP_ABSENT_EXIT_CODE:
                    return
                if probe.exit_code != 0 or result.exit_code != 0:
                    raise MachineOperationFailed(probe.stderr.decode(errors="replace"))
                await asyncio.sleep(PROCESS_GROUP_PROBE_INTERVAL)

    async def upload(self, source: Path, target: str) -> None:
        parent = str(PurePosixPath(target).parent)
        result = await docker("exec", "--user", "0", self.name, "mkdir", "-p", parent)
        if result.exit_code:
            raise MachineOperationFailed(result.stderr.decode(errors="replace"))
        copy_source = f"{source}/." if source.is_dir() else str(source)
        if source.is_dir():
            result = await docker("exec", "--user", "0", self.name, "mkdir", "-p", target)
            if result.exit_code:
                raise MachineOperationFailed(result.stderr.decode(errors="replace"))
        result = await docker("cp", copy_source, f"{self.name}:{target}")
        if result.exit_code:
            raise MachineOperationFailed(result.stderr.decode(errors="replace"))
        if source.is_dir():
            mode = stat.S_IMODE(source.stat().st_mode)
            result = await docker("exec", "--user", "0", self.name, "chmod", f"{mode:o}", target)
            if result.exit_code:
                raise MachineOperationFailed(result.stderr.decode(errors="replace"))

    async def download(self, source: str, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        copy_source = f"{source}/." if target.is_dir() else source
        result = await docker("cp", f"{self.name}:{copy_source}", str(target))
        if result.exit_code:
            raise MachineOperationFailed(result.stderr.decode(errors="replace"))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        result = await docker("rm", "-f", self.name, timeout=INTERRUPT_TIMEOUT)
        if result.exit_code:
            raise MachineOperationFailed(result.stderr.decode(errors="replace"))


class DockerMachineFactory(MachineFactory):
    """Start a Docker image as a fresh trial container."""

    backend: Backend = Backend.DOCKER

    def __init__(self, *, runtime: str | None = None):
        self.runtime = runtime

    def _check_spec(self, spec: MachineSpec) -> DockerImage | RegistryImage | DockerfileSource | DockerBuildContext:
        if not isinstance(spec.source, DockerImage | RegistryImage | DockerfileSource | DockerBuildContext):
            raise UnsupportedMachineSpec("Docker requires an image or a Docker build context")
        return spec.source

    def matches(self, spec: MachineSpec) -> bool:
        try:
            source = self._check_spec(spec)
        except UnsupportedMachineSpec:
            return False
        reference = source.reference if isinstance(source, (DockerImage, RegistryImage)) else None
        return matches_execution_requirements(
            spec,
            capabilities=LINUX_PROCESS_CAPABILITIES
            | MachineCapability.CUSTOM_USER
            | MachineCapability.ISOLATED_LOOPBACK,
            image_reference=reference,
            backend=self.backend,
        )

    async def create(self, spec: MachineSpec) -> DockerMachine:
        image, pull = await _image_for_start(self._check_spec(spec))
        name = f"harbor-machine-{uuid.uuid4().hex}"
        args = [
            "run",
            "--rm",
            "--init",
            f"--pull={pull}",
            "-d",
            "--name",
            name,
            "--network",
            "none" if spec.network is NetworkPolicy.DENY else "bridge",
        ]
        if pull == "missing":
            args.extend(("--platform", IMAGE_PLATFORM))
        if spec.memory_mb is not None:
            args.extend(("--memory", f"{spec.memory_mb}m"))
        if spec.cpus is not None:
            args.extend(("--cpus", str(spec.cpus)))
        if spec.storage_mb is not None:
            args.extend(("--storage-opt", f"size={spec.storage_mb}M"))
        if spec.gpus:
            args.extend(("--gpus", str(spec.gpus)))
        if self.runtime is not None:
            args.extend(("--runtime", self.runtime))
        for key, value in spec.env.items():
            args.extend(("-e", f"{key}={value}"))
        args.extend(("--entrypoint", "/bin/sh", image, "-c", "while :; do sleep 3600; done"))
        try:
            result = await _docker_startup(*args)
            if result.exit_code:
                detail = result.stderr.decode(errors="replace")
                if spec.storage_mb is not None and (
                    "--storage-opt is supported only" in detail or "storage-opt is not supported" in detail
                ):
                    raise MachineStartupRefused(detail)
                if self.runtime is not None and f"unknown or invalid runtime name: {self.runtime}" in detail:
                    raise MachineStartupRefused(detail)
                raise MachineOperationFailed(detail)
            prepared = await docker("exec", name, "/bin/sh", "-c", "command -v setsid")
            if prepared.exit_code:
                raise UnsupportedMachineSpec("Docker task images require setsid for command cancellation")
            # Commands run in the working directory, which the image need not contain; Iris machines create it too.
            if spec.workdir:
                created = await docker("exec", "--user", "0", name, "mkdir", "-p", spec.workdir)
                if created.exit_code:
                    raise MachineOperationFailed(
                        f"Cannot create workdir {spec.workdir}: {created.stderr.decode(errors='replace')}"
                    )
        except MachineStartupRefused:
            raise
        except BaseException as error:
            try:
                removed = await docker("rm", "-f", name)
                if removed.exit_code and b"No such container" not in removed.stderr:
                    raise OSError("Docker did not confirm container removal")
            except OSError as cleanup_error:
                if isinstance(error, UnsupportedMachineSpec):
                    raise MachineOperationFailed(
                        "Docker refused the request but did not confirm cleanup"
                    ) from cleanup_error
                error.add_note(f"Docker cleanup failed ({type(cleanup_error).__name__})")
            raise
        return DockerMachine(name, spec)


async def _image_for_start(
    source: DockerImage | RegistryImage | DockerfileSource | DockerBuildContext,
) -> tuple[str, str]:
    if isinstance(source, RegistryImage):
        return source.reference, "missing"
    if isinstance(source, DockerImage):
        return source.reference, "never"
    with stage_image(source) as staged:
        assert isinstance(staged, DockerfileSource)
        built = await _docker_startup(
            "build", "--quiet", "--platform", IMAGE_PLATFORM, "-f", str(staged.dockerfile), str(staged.context)
        )
    if built.exit_code:
        raise MachineOperationFailed(built.stderr.decode(errors="replace"))
    return built.stdout.decode().strip(), "never"


async def _docker_startup(*args: str) -> DockerCommandResult:
    try:
        result = await docker(*args)
    except (FileNotFoundError, PermissionError) as error:
        raise MachineStartupRefused("The Docker executable is unavailable") from error
    if result.exit_code:
        detail = result.stderr.decode(errors="replace")
        normalized = detail.lower()
        if any(
            message in normalized
            for message in (
                "cannot connect to the docker daemon",
                "permission denied while trying to connect to the docker daemon",
                "error during connect:",
            )
        ):
            raise MachineStartupRefused(detail)
    return result
