# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Machine contract shared by local and remote task runtimes."""

import errno
import os
import uuid
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Flag, StrEnum, auto
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import ClassVar, Protocol

from rigging.task_errors import ErrorIdentity

from shellbox.image import (
    DockerBuildContext,
    DockerfileSource,
    PreparedImage,
    RegistryImage,
    TaskResource,
    write_resource,
)

DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES = 1_048_576
DEFAULT_MACHINE_WORKDIR = "/workspace"


class NetworkPolicy(StrEnum):
    DENY = "deny"
    ALLOW = "allow"


class Backend(StrEnum):
    DOCKER = "docker"
    GVISOR = "gvisor"
    IRIS = "iris"
    QEMU = "qemu"
    SHELLSIM = "shellsim"
    DAYTONA = "daytona"
    LOCAL = "local"


class CommandSemantics(StrEnum):
    """Execution behavior required by a task, independent of deployment backend."""

    LINUX_PROCESS = "linux_process"
    SHELL_SIMULATOR = "shell_simulator"


class MachineCapability(Flag):
    """Features a backend can provide for a machine request."""

    NONE = 0
    SHELL = auto()
    FILESYSTEM = auto()
    PYTHON = auto()
    LINUX_PROCESS = auto()
    SHELL_SIMULATOR = auto()
    PROCESS = auto()
    NETWORK = auto()
    GIT_REPOSITORY = auto()
    CUSTOM_USER = auto()
    RETAINED_COMMAND_CANCELLATION = auto()
    PERSISTENT_PROCESS = auto()
    FILE_MTIME = auto()
    ISOLATED_LOOPBACK = auto()
    NETWORK_CUTOFF = auto()
    """The backend can block a running machine's egress, for tasks that need network only for setup."""

    @classmethod
    def from_names(cls, names: tuple[str, ...]) -> "MachineCapability":
        """Convert serialized task capabilities to a mask."""
        required = cls.NONE
        for name in names:
            try:
                required |= _TASK_CAPABILITIES[name]
            except KeyError as error:
                raise UnsupportedMachineSpec(f"Unsupported capabilities: {name}") from error
        return required


_COMMON_CAPABILITIES = MachineCapability.SHELL | MachineCapability.FILESYSTEM | MachineCapability.PYTHON
SHELL_SIMULATOR_CAPABILITIES = _COMMON_CAPABILITIES | MachineCapability.SHELL_SIMULATOR
LINUX_PROCESS_CAPABILITIES = (
    _COMMON_CAPABILITIES
    | MachineCapability.LINUX_PROCESS
    | MachineCapability.PROCESS
    | MachineCapability.PERSISTENT_PROCESS
    | MachineCapability.NETWORK
    | MachineCapability.GIT_REPOSITORY
    | MachineCapability.FILE_MTIME
)

_TASK_CAPABILITIES = MappingProxyType(
    {
        bit.name.lower(): bit
        for bit in LINUX_PROCESS_CAPABILITIES | SHELL_SIMULATOR_CAPABILITIES | MachineCapability.ISOLATED_LOOPBACK
    }
)


class OutputRetention(StrEnum):
    """Which end of an oversized output stream the limit retains."""

    HEAD = "head"
    TAIL = "tail"


class ExitReason(StrEnum):
    EXITED = "exited"
    TIMED_OUT = "timed_out"


class ShellStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    RESET = "reset"


@dataclass(frozen=True)
class ShellUpdate:
    output: bytes
    status: ShellStatus
    exit_code: int | None = None
    truncated: bool = False


class ShellSession(Protocol):
    """One persistent shell owned by an agent trial."""

    @property
    def interactive(self) -> bool: ...

    async def execute(
        self, command: str, *, wait: float = 120, output_limit_bytes: int = DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES
    ) -> ShellUpdate: ...

    async def read(
        self, *, wait: float = 0, output_limit_bytes: int = DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES
    ) -> ShellUpdate: ...

    async def write(self, data: bytes) -> None: ...

    async def interrupt(self) -> None: ...

    async def close(self) -> None: ...


@dataclass(frozen=True)
class QemuBundle:
    """A staged runtime directory and its loaded registry origin, when present."""

    path: Path
    image_reference: str | None = None


@dataclass(frozen=True)
class DockerImage:
    reference: str


@dataclass(frozen=True)
class PackageSpec:
    """Python requirements and tools resolved by the selected execution backend."""

    __pydantic_config__: ClassVar[dict[str, str]] = {"extra": "forbid"}

    pypi_packages: tuple[str, ...] | None = None
    tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class Mount:
    """A host file or directory that commands see read-only at ``guest``."""

    host: Path
    guest: PurePosixPath


@dataclass(frozen=True)
class HostImage:
    """The host's programs, with optional per-machine read-only mounts and program paths.

    ``read_only`` directories appear at their own host paths; each ``Mount`` appears at its guest path.
    """

    read_only: tuple[Path, ...] = ()
    bin_dirs: tuple[Path, ...] = ()
    mounts: tuple[Mount, ...] = ()


@dataclass(frozen=True)
class MachineSpec:
    """Inputs and execution requirements for a Shellbox lease.

    The startup timeout covers allocation across the configured backends.
    """

    source: (
        QemuBundle
        | DockerImage
        | PreparedImage
        | RegistryImage
        | DockerfileSource
        | DockerBuildContext
        | PackageSpec
        | HostImage
    )
    workdir: str = DEFAULT_MACHINE_WORKDIR
    env: dict[str, str] = field(default_factory=dict)
    network: NetworkPolicy = NetworkPolicy.DENY
    memory_mb: int | None = None
    cpus: int | None = None
    storage_mb: int | None = None
    gpus: int = 0
    startup_timeout: float | None = None
    required_command_user: str | None = None
    capabilities: MachineCapability = MachineCapability.NONE
    required_image: str | None = None
    required_backend: Backend | None = None
    offline_after_setup: bool = False
    """Create the machine with ``network`` and block its egress once the task's setup succeeds."""

    def __post_init__(self) -> None:
        if self.offline_after_setup and (
            self.network is not NetworkPolicy.ALLOW or MachineCapability.NETWORK_CUTOFF not in self.capabilities
        ):
            raise ValueError("Blocking egress after setup requires an online machine with the network-cutoff capability")
        if self.cpus is not None and self.cpus <= 0:
            raise ValueError("cpus must be positive")
        if self.storage_mb is not None and self.storage_mb <= 0:
            raise ValueError("storage_mb must be positive")


@dataclass(frozen=True)
class Command:
    """A command and its execution limits."""

    argv: tuple[str, ...]
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    stdin: bytes = b""
    timeout: float | None = None
    output_limit_bytes: int = DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES
    """Bound on each retained output stream; zero retains nothing. Backends may reject negative limits."""
    retain_output: OutputRetention = OutputRetention.HEAD
    """Which end of an oversized stream survives: the first bytes, or the last."""
    user: str | None = None


@dataclass(frozen=True)
class Result:
    exit_code: int | None
    stdout: bytes
    stderr: bytes
    stdout_truncated: bool
    stderr_truncated: bool
    reason: ExitReason


def retain_stream(data: bytes, limit: int, retention: OutputRetention) -> tuple[bytes, bool]:
    """Slice one bounded output stream to the retained end, reporting whether bytes were dropped."""
    if len(data) <= limit:
        return data, False
    # ``data[-0:]`` would be the whole stream, so a zero limit is handled explicitly.
    retained = data[:limit] if retention is OutputRetention.HEAD or limit == 0 else data[-limit:]
    return retained, True


def exited_result(exit_code: int | None, stdout: bytes, stderr: bytes, command: Command) -> Result:
    """Build the exited result for one command, retaining each stream per the command's settings."""
    retained_stdout, stdout_truncated = retain_stream(stdout, command.output_limit_bytes, command.retain_output)
    retained_stderr, stderr_truncated = retain_stream(stderr, command.output_limit_bytes, command.retain_output)
    return Result(exit_code, retained_stdout, retained_stderr, stdout_truncated, stderr_truncated, ExitReason.EXITED)


def extend_bounded_window(window: bytearray, chunk: bytes, limit: int, retention: OutputRetention) -> bool:
    """Fold one arriving chunk into a bounded output window, reporting whether bytes were dropped.

    A head window keeps the first ``limit`` bytes; a tail window keeps the last ``limit`` bytes.
    Callers that only need to know whether output was dropped may pass a zero limit, in which
    case nothing is retained.
    """
    if len(window) + len(chunk) <= limit:
        window.extend(chunk)
        return False
    if retention is OutputRetention.HEAD:
        window.extend(chunk[: limit - len(window)])
    else:
        window.extend(chunk)
        excess = len(window) - limit
        if excess > 0:
            del window[:excess]
    return True


class UnsupportedMachineSpec(ValueError):
    """The selected backend cannot create the requested machine."""


def matches_execution_requirements(
    spec: MachineSpec,
    *,
    capabilities: MachineCapability,
    image_reference: str | None = None,
    backend: Backend | None = None,
) -> bool:
    """Match the required capabilities, image, and declared backend.

    A network capability needs allowed egress. A spec that declares one backend
    matches only that backend's factory.
    """
    required = spec.capabilities
    if spec.required_command_user is not None:
        required |= MachineCapability.CUSTOM_USER
    return (
        required in capabilities
        and (spec.required_backend is None or spec.required_backend == backend)
        and (MachineCapability.NETWORK not in required or spec.network == NetworkPolicy.ALLOW)
        and (spec.required_image is None or spec.required_image == image_reference)
    )


class MachineOperationFailed(RuntimeError):
    """A backend could not complete a machine operation."""

    def __init__(self, message: str, *, failure: ErrorIdentity | None = None):
        super().__init__(message)
        self.failure = failure


class MachineStartupRefused(MachineOperationFailed):
    """Startup failed and Shellbox can try the next matching backend."""


class MachineTerminated(RuntimeError):
    """The machine ended before ``close``: killed, expired, preempted, or lost with its host."""


class MachineResourceExhausted(MachineTerminated):
    """The machine exhausted its resource budget; recreating it cannot repair the task."""


class MachineOutputLimitExceeded(MachineResourceExhausted):
    """The machine exhausted its cumulative output budget."""


class MachineUnavailable(ConnectionError):
    """The machine's controller stayed unreachable through its bounded retry budget."""


class CommandOutcomeUnknown(MachineUnavailable):
    """The controller accepted the command, or may have, but its result was lost; rerunning it may repeat it."""


class RequestNotSent(MachineUnavailable):
    """The request never reached the controller and can be sent again."""


class GuestPathError(OSError):
    """The guest reported ``errno`` for the caller's path, never a failure on the host side of a transfer."""


class GuestHelperFailed(RuntimeError):
    """A guest utility that a transfer relies on is missing or failed; the caller's path is not at fault."""


# Transfer helpers report pathname failures with exit statuses reserved for this protocol.
_PATH_ERRNOS = {101: errno.EISDIR, 102: errno.ENOENT, 103: errno.ENOTDIR, 104: errno.EACCES, 106: errno.ENAMETOOLONG}
_CLASSIFY_PATH = (
    'if [ ${{#p}} -ge 4096 ]; then exit 106; fi; if [ -d "$p" ]; then exit 101; fi; '
    'if [ -e "$p" ]; then [ -{access} "$p" ] || exit 104; else a=$p; while :; do '
    'leaf=${{a##*/}}; [ ${{#leaf}} -le 255 ] || exit 106; [ ! -L "$a" ] || exit 102; '
    "case $a in */*) a=${{a%/*}}; a=${{a:-/}};; *) a=.;; esac; "
    '[ ! -e "$a" ] || break; done; [ -d "$a" ] || exit 103; [ -x "$a" ] || exit 104; {missing}; fi; '
)


def write_file_script(write: str) -> str:
    """Return a shell script that classifies guest path errors on failed writes."""
    return (
        "case $p in */*) d=${p%/*}; d=${d:-/};; *) d=.;; esac; "
        f'if {{ [ -d "$d" ] || mkdir -p -- "$d"; }} && {write}; then exit 0; fi; '
        + _CLASSIFY_PATH.format(access="w", missing='[ -w "$a" ] || exit 104')
        + "exit 1"
    )


def read_file_script(read: str) -> str:
    """Return a shell script that checks the guest path before reading a file."""
    return (
        f'if [ ! -d "$p" ] && [ -r "$p" ]; then {read}; exit; fi; '
        + _CLASSIFY_PATH.format(access="r", missing="exit 102")
        + "exit 1"
    )


def check_guest_file(exit_code: int | None, detail: str, path: str) -> None:
    """Distinguish a caller's path error from a failed transfer helper."""
    if exit_code is None:
        raise TimeoutError(f"Guest file operation timed out: {path}")
    if (code := _PATH_ERRNOS.get(exit_code)) is not None:
        raise GuestPathError(code, os.strerror(code), path)
    if exit_code:
        raise GuestHelperFailed(f"Guest file operation failed ({exit_code}): {detail}")


class MachineCancelled(RuntimeError):
    """The machine or the job that owns it was cancelled before the operation completed."""


class ExecSetupFailed(RuntimeError):
    """A helper exec's transport reported a setup failure; Kubernetes also reports one after a lost upgrade reply."""


class MachineDiskFull(RuntimeError):
    """The machine's filesystem has no space left for the files that start a command."""


class CommandOutputLost(RuntimeError):
    """A process inside the machine removed a command's captured output before it was read."""


class Machine(Protocol):
    """One writable task environment. Files persist until close."""

    async def run(self, command: Command) -> Result: ...

    async def upload(self, source: Path, target: str) -> None: ...

    async def upload_resource(self, resource: TaskResource) -> None:
        """Install an inline file at its declared path from the machine root."""
        with TemporaryDirectory() as directory:
            source = Path(directory) / "resource"
            write_resource(resource, source)
            await self.upload(source, f"/{resource.path}")

    async def upload_files(self, files: Sequence[tuple[str, bytes]]) -> None:
        """Write bytes in order, keeping modes of existing files. Bad guest paths raise GuestPathError."""
        for path, data in files:
            try:
                await self._write_file(path, data)
            except RequestNotSent:
                raise
            except (TimeoutError, ConnectionError, ExecSetupFailed) as error:
                raise CommandOutcomeUnknown(f"write outcome unknown: {error}") from error

    async def _write_file(self, target: str, data: bytes) -> None:
        staged = f"/tmp/.shellbox-write-{uuid.uuid4().hex}"
        with TemporaryDirectory() as directory:
            source = Path(directory) / "file"
            source.write_bytes(data)
            await self.upload(source, staged)
        write = write_file_script('cat "$2" > "$p"')
        script = f'LC_ALL=C; p=$1; ({write}); status=$?; rm -f "$2"; exit "$status"'
        result = await self.run(Command(("sh", "-c", script, "shellbox", target, staged), cwd="/"))
        check_guest_file(result.exit_code, result.stderr.decode(errors="replace"), target)

    async def download(self, source: str, target: Path) -> None: ...

    async def download_file(self, source: str, target: Path) -> None:
        """Download one file. Bad guest paths, including directories, raise GuestPathError."""
        script = f"LC_ALL=C; p=$1; {read_file_script('true')}"
        probe = await self.run(Command(("sh", "-c", script, "shellbox", source)))
        check_guest_file(probe.exit_code, probe.stderr.decode(errors="replace"), source)
        await self.download(source, target)

    async def close(self) -> None: ...

    async def reset(self) -> bool:
        """Clear task state for reuse, or return false if the machine must be recreated."""
        return False

    async def block_network(self) -> None:
        """Block all egress for the rest of the machine's life, or raise.

        Only backends that advertise ``MachineCapability.NETWORK_CUTOFF`` implement this; the default
        raises so a machine that cannot cut its network never runs an agent online.
        """
        raise UnsupportedMachineSpec(f"{type(self).__name__} cannot block its network after setup")


async def finish_setup(machine: Machine, spec: MachineSpec) -> None:
    """End the setup phase: block egress when the spec asks for an offline machine after setup.

    Call it after a task's setup commands succeed and before an agent, oracle or grader runs.
    """
    if spec.offline_after_setup:
        await machine.block_network()


class ProcessScope(Protocol):
    """A machine-owned command boundary separate from setup and verifier work.

    Scoped commands may leave background descendants. ``terminate`` closes
    admission and waits until every descendant is gone, or raises. It is safe
    to call repeatedly. Ordinary machine commands remain outside the scope.
    """

    async def run(self, command: Command) -> Result: ...

    async def terminate(self) -> None: ...


class ProcessSession(Protocol):
    """A foreground process with persistent binary stdin and stdout.

    One reader and one writer may run concurrently. ``stderr`` retains bounded
    diagnostics and is drained independently. Close terminates the process.
    """

    @property
    def stderr(self) -> bytes: ...

    async def read(self, max_bytes: int = 65536) -> bytes: ...

    async def write(self, data: bytes) -> None: ...

    async def wait(self) -> int: ...

    async def close(self) -> None: ...


class ProcessMachine(Machine):
    """A machine supporting foreground processes with persistent pipes."""

    @abstractmethod
    async def open_process(self, command: Command) -> ProcessSession:
        """Start a process; stdin and timeout belong to the session, not Command."""
        ...
