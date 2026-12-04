# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Machine contract shared by local and remote task runtimes."""

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import ClassVar, Protocol, runtime_checkable

from shellbox.image import DockerfileSource, PreparedImage, RegistryImage

DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES = 1_048_576


class NetworkPolicy(StrEnum):
    DENY = "deny"
    ALLOW = "allow"


class Backend(StrEnum):
    DOCKER = "docker"
    GVISOR = "gvisor"
    QEMU = "qemu"
    SHELLSIM = "shellsim"
    DAYTONA = "daytona"
    LOCAL = "local"


class CommandSemantics(StrEnum):
    """Execution behavior required by a task, independent of deployment backend."""

    LINUX_PROCESS = "linux_process"
    SHELL_SIMULATOR = "shell_simulator"


SHELL_SIMULATOR_CAPABILITIES = frozenset({"shell", "filesystem", "python"})
LINUX_PROCESS_CAPABILITIES = SHELL_SIMULATOR_CAPABILITIES | {"process", "network", "git_repository"}


class ExecutionRequirements(Protocol):
    """The task contract factories inspect without importing a task schema."""

    @property
    def command_semantics(self) -> CommandSemantics | None: ...

    @property
    def capabilities(self) -> tuple[str, ...]: ...

    @property
    def docker_image(self) -> str | None: ...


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


@runtime_checkable
class BashSessionProvider(Protocol):
    """An environment that can open an agent-owned persistent Bash session."""

    async def open_bash_session(self) -> ShellSession: ...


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
    """Machine inputs, with a provider startup timeout for Daytona.

    Other factories do not apply startup_timeout. Callers enforce their own
    deadline for the complete create operation.
    """

    source: QemuBundle | DockerImage | PreparedImage | RegistryImage | DockerfileSource | PackageSpec | HostImage
    workdir: str = "/workspace"
    env: dict[str, str] = field(default_factory=dict)
    network: NetworkPolicy = NetworkPolicy.DENY
    memory_mb: int | None = None
    cpus: int | None = None
    storage_mb: int | None = None
    gpus: int = 0
    startup_timeout: float | None = None

    def __post_init__(self) -> None:
        if self.cpus is not None and self.cpus <= 0:
            raise ValueError("cpus must be positive")
        if self.storage_mb is not None and self.storage_mb <= 0:
            raise ValueError("storage_mb must be positive")


@dataclass(frozen=True)
class Command:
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


def check_execution_requirements(
    requirements: ExecutionRequirements,
    spec: MachineSpec,
    *,
    semantics: CommandSemantics,
    capabilities: frozenset[str],
    image_reference: str | None = None,
) -> None:
    """Check declared execution support and image origin, without acquiring resources.

    Backends check their source and allocation features separately. This does not
    promise installed executables, available capacity or successful acquisition.
    """
    if requirements.command_semantics != semantics:
        raise UnsupportedMachineSpec(f"The selected factory requires {semantics} semantics")
    unsupported = set(requirements.capabilities) - capabilities
    if unsupported:
        raise UnsupportedMachineSpec(f"Unsupported capabilities: {', '.join(sorted(unsupported))}")
    if "network" in requirements.capabilities and spec.network == NetworkPolicy.DENY:
        raise UnsupportedMachineSpec("Network capability requires an allow network policy")
    if requirements.docker_image is not None and requirements.docker_image != image_reference:
        raise UnsupportedMachineSpec("Machine must use the task's required image")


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

    async def download(self, source: str, target: Path) -> None: ...

    async def close(self) -> None: ...


@runtime_checkable
class ResettableMachine(Protocol):
    """A machine that can clear task files and processes between uses while keeping its runtime.

    Call ``reset`` before the first use to record the baseline, then between uses. A failed reset
    closes the machine; machines without this capability are closed and recreated instead.
    """

    async def reset(self) -> None: ...


class ProcessScope(Protocol):
    """A machine-owned command boundary separate from setup and verifier work.

    Scoped commands may leave background descendants. ``terminate`` closes
    admission and waits until every descendant is gone, or raises. It is safe
    to call repeatedly. Ordinary machine commands remain outside the scope.
    """

    async def run(self, command: Command) -> Result: ...

    async def terminate(self) -> None: ...


class ProcessScopeMachine(Machine, Protocol):
    """A machine that can reject or create a scoped command boundary."""

    async def open_process_scope(self) -> ProcessScope: ...


class MachineFactory(Protocol):
    """Check execution support and create a fresh machine from declared software."""

    @property
    def backend(self) -> Backend: ...

    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        """Reject unsupported task contracts before preparation or acquisition.

        Checks declared features, not available capacity or installed executables.
        """
        ...

    async def create(self, spec: MachineSpec) -> Machine: ...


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


@runtime_checkable
class ProcessMachine(Machine, Protocol):
    """A machine supporting foreground processes with persistent pipes."""

    async def open_process(self, command: Command) -> ProcessSession:
        """Start a process; stdin and timeout belong to the session, not Command."""
        ...
