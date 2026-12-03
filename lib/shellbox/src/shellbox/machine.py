# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Machine contract shared by local and remote task runtimes."""

import errno
import os
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Flag, StrEnum, auto
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import ClassVar, Protocol

from rigging.task_errors import ErrorIdentity

from shellbox.image import DockerBuildContext, DockerfileSource, PreparedImage, RegistryImage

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
)

_TASK_CAPABILITIES = MappingProxyType(
    {bit.name.lower(): bit for bit in LINUX_PROCESS_CAPABILITIES | SHELL_SIMULATOR_CAPABILITIES}
)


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

    def __post_init__(self) -> None:
        if self.cpus is not None and self.cpus <= 0:
            raise ValueError("cpus must be positive")
        if self.storage_mb is not None and self.storage_mb <= 0:
            raise ValueError("storage_mb must be positive")


@dataclass(frozen=True)
class Command:
    """A command and its execution limits.

    Set ``timeout_in_guest`` to let a backend enforce the command deadline
    inside the guest if its outer deadline would destroy the machine.
    """

    argv: tuple[str, ...]
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    stdin: bytes = b""
    timeout: float | None = None
    output_limit_bytes: int = DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES
    user: str | None = None
    timeout_in_guest: bool = False


@dataclass(frozen=True)
class Result:
    exit_code: int | None
    stdout: bytes
    stderr: bytes
    stdout_truncated: bool
    stderr_truncated: bool
    reason: ExitReason


class UnsupportedMachineSpec(ValueError):
    """The selected backend cannot create the requested machine."""


class MachineStartupRefused(RuntimeError):
    """The backend cannot start a machine on this deployment."""


def matches_execution_requirements(
    spec: MachineSpec,
    *,
    capabilities: MachineCapability,
    image_reference: str | None = None,
) -> bool:
    """Match the required capabilities and image. A network capability needs allowed egress."""
    required = spec.capabilities
    if spec.required_command_user is not None:
        required |= MachineCapability.CUSTOM_USER
    return (
        required in capabilities
        and (MachineCapability.NETWORK not in required or spec.network == NetworkPolicy.ALLOW)
        and (spec.required_image is None or spec.required_image == image_reference)
    )


class MachineOperationFailed(RuntimeError):
    """A backend could not complete a machine operation."""

    def __init__(self, message: str, *, failure: ErrorIdentity | None = None):
        super().__init__(message)
        self.failure = failure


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

    async def upload_files(self, files: Sequence[tuple[str, bytes]]) -> None:
        """Write files in order. A lost write reply makes the result unknown."""
        with TemporaryDirectory() as directory:
            source = Path(directory) / "file"
            for path, data in files:
                source.write_bytes(data)
                try:
                    await self.upload(source, path)
                except RequestNotSent:
                    raise
                except (TimeoutError, ConnectionError, ExecSetupFailed) as error:
                    raise CommandOutcomeUnknown(f"write outcome unknown: {error}") from error

    async def download(self, source: str, target: Path) -> None: ...

    async def download_file(self, source: str, target: Path) -> None:
        """Download a file, rejecting directories."""
        probe = await self.run(Command(("sh", "-c", 'test -d "$1"', "shellbox", source)))
        if probe.exit_code == 0:
            raise GuestPathError(errno.EISDIR, os.strerror(errno.EISDIR), source)
        if probe.exit_code != 1:
            raise GuestHelperFailed(f"Could not inspect guest path {source}: {probe.stderr.decode(errors='replace')}")
        await self.download(source, target)

    async def close(self) -> None: ...

    async def reset(self) -> bool:
        """Clear task state for reuse, or return false if the machine must be recreated."""
        return False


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
