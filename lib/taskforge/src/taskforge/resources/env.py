# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Single-writer environments with replayable command and binary-file effects."""

import errno
import json
import os
import posixpath
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Protocol, override

from rolloutengine.machines import MachineSetupError, prepare_machine
from shellbox.context import ShellboxContext
from shellbox.image import TaskResource
from shellbox.machine import (
    DEFAULT_MACHINE_WORKDIR,
    Command,
    CommandOutcomeUnknown,
    ExecSetupFailed,
    ExitReason,
    GuestHelperFailed,
    GuestPathError,
    Machine,
    MachineCancelled,
    MachineOutputLimitExceeded,
    MachineResourceExhausted,
    MachineTerminated,
)
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.models import EnvironmentRequirements

from taskforge.effects.events import Event, Fingerprint, ReplayPolicy, digest
from taskforge.effects.issues import (
    EnvironmentSetupFailed,
    Hold,
    OutputBudgetExhausted,
    Restart,
    Transient,
    describe_exception,
)
from taskforge.resources.execution import Notify, retry_effect


@dataclass(frozen=True, slots=True)
class CommandResult:
    exit_code: int
    stdout: str
    stderr: str
    wall: float
    truncated: bool


@dataclass(frozen=True, slots=True)
class RunCommand(Event[CommandResult]):
    cmd: str
    timeout: float


@dataclass(frozen=True, slots=True)
class WriteFile(Event[None]):
    path: PurePosixPath
    data: bytes


@dataclass(frozen=True, slots=True)
class WriteFiles(Event[None]):
    files: tuple[tuple[PurePosixPath, bytes], ...]


@dataclass(frozen=True, slots=True)
class ReadFile(Event[bytes]):
    path: PurePosixPath
    offset: int = 0
    limit: int | None = None


class Env(Protocol):
    def fingerprint(self) -> Fingerprint: ...
    async def run(self, cmd: str, *, timeout: float) -> CommandResult: ...
    async def read(self, path: PurePosixPath, *, offset: int = 0, limit: int | None = None) -> bytes: ...
    async def write(self, path: PurePosixPath, data: bytes) -> None: ...
    async def write_many(self, files: Sequence[tuple[PurePosixPath, bytes]]) -> None: ...
    async def close(self) -> None: ...


class EnvFactory(Protocol):
    """Start an environment; ``resources`` are installed before its setup commands run, as RolloutEngine does."""

    async def create(
        self, requirements: EnvironmentRequirements, resources: tuple[TaskResource, ...] = (), *, role: str
    ) -> Env: ...


def _stable(result: CommandResult) -> tuple[str, ...]:
    return str(result.exit_code), result.stdout, result.stderr


class _RecordedEnv(Env):
    def __init__(self, image: str, notify: Notify) -> None:
        self.digest = digest((image,))
        self.notify = notify
        self.closed = False

    @override
    def fingerprint(self) -> Fingerprint:
        return Fingerprint("env", self.digest, ReplayPolicy.REEXECUTE)

    def _record_command(self, cmd: str, timeout: float, result: CommandResult) -> None:
        self.digest = digest((self.digest, "command", cmd, float(timeout), *_stable(result)))

    def _record_write(self, path: PurePosixPath, data: bytes) -> None:
        self.digest = digest((self.digest, "write", str(path), digest(data)))

    @override
    async def write_many(self, files: Sequence[tuple[PurePosixPath, bytes]]) -> None:
        for path, data in files:
            await self.write(path, data)

    def _check_open(self) -> None:
        if self.closed:
            raise Restart("Environment is closed")

    @override
    async def close(self) -> None:
        self.closed = True


def machine_issue(error: RuntimeError) -> Hold | Restart | Transient:
    if isinstance(error, MachineOutputLimitExceeded):
        return OutputBudgetExhausted("output budget exhausted")
    if isinstance(error, MachineTerminated):
        kind = Hold if isinstance(error, MachineResourceExhausted) else Restart
        return kind(f"environment terminated: {error}")
    return Transient(str(error))


# Directories that ``IrisMachine.reset`` clears between leases (excluding ``/tmp/.shellbox*``).
RESET_ROOTS = frozenset({"app", "workspace", "tests", "tmp"})

# Resolves each raw target path physically (preserving ``..`` symlink traversal and nonexistent suffixes)
# so symlink escapes outside reset roots or into preserved ``/tmp/.shellbox*`` paths poison the pooled env.
_RESOLVE_TARGETS_SCRIPT = (
    "import json, os, sys\n"
    "out = []\n"
    "for p in sys.argv[1:]:\n"
    "    r = os.path.realpath(p)\n"
    "    cur, loop = r, False\n"
    "    while cur and cur != '/':\n"
    "        if os.path.islink(cur):\n"
    "            loop = True\n"
    "            break\n"
    "        cur = os.path.dirname(cur)\n"
    "    out.append('LOOP' if loop else r)\n"
    "print(json.dumps(out))\n"
)


def _is_preserved_tmp_path(resolved: PurePosixPath) -> bool:
    return len(resolved.parts) >= 3 and resolved.parts[:2] == ("/", "tmp") and resolved.parts[2].startswith(".shellbox")


def is_reset_safe_workdir(workdir: str) -> bool:
    """Whether ``workdir`` can be safely cleared by ``IrisMachine.reset``."""
    if not workdir.startswith("/"):
        return False
    resolved = PurePosixPath(posixpath.normpath(workdir))
    return (
        len(resolved.parts) >= 2
        and resolved.parts[0] == "/"
        and resolved.parts[1] in RESET_ROOTS
        and not _is_preserved_tmp_path(resolved)
    )


def _within_reset_roots(path: PurePosixPath, workdir: PurePosixPath) -> bool:
    resolved = PurePosixPath(posixpath.normpath(str(workdir / path)))
    return (
        len(resolved.parts) >= 2
        and resolved.parts[0] == "/"
        and resolved.parts[1] in RESET_ROOTS
        and not _is_preserved_tmp_path(resolved)
    )


class ShellboxEnv(_RecordedEnv):
    """An owned Shellbox machine; nonzero command exits remain ordinary results."""

    def __init__(
        self,
        machine: Machine,
        image: str,
        notify: Notify,
        owned: AsyncExitStack,
        workdir: str = DEFAULT_MACHINE_WORKDIR,
        *,
        pooled: bool = False,
    ) -> None:
        self.machine, self.owned = machine, owned
        self.workdir = PurePosixPath(workdir)
        self.pooled = pooled
        self.poisoned = False
        self._ran_command = False
        super().__init__(image, notify)

    async def _check_write_targets_for_pool(self, paths: Sequence[PurePosixPath]) -> None:
        if self.poisoned or not paths:
            return
        if any(not _within_reset_roots(path, self.workdir) for path in paths):
            self.poisoned = True
            return
        if not self.pooled or not self._ran_command:
            return
        # Pass the raw unnormalized path so ``..`` segments traverse symlinks the same way upload does.
        targets = tuple(str(self.workdir / path) for path in paths)
        try:
            result = await self.machine.run(
                Command(("python3", "-c", _RESOLVE_TARGETS_SCRIPT, *targets), cwd="/", timeout=10.0)
            )
        except (
            MachineTerminated,
            ExecSetupFailed,
            MachineCancelled,
            CommandOutcomeUnknown,
            GuestHelperFailed,
            TimeoutError,
            ConnectionError,
            OSError,
        ):
            self.poisoned = True
            return
        if result.exit_code != 0 or result.reason != ExitReason.EXITED:
            self.poisoned = True
            return
        try:
            resolved = json.loads(result.stdout.decode(errors="replace"))
        except json.JSONDecodeError:
            self.poisoned = True
            return
        if not isinstance(resolved, list) or len(resolved) != len(targets):
            self.poisoned = True
            return
        for line in resolved:
            if (
                not isinstance(line, str)
                or not line.startswith("/")
                or not _within_reset_roots(PurePosixPath(line), PurePosixPath("/"))
            ):
                self.poisoned = True
                return

    @asynccontextmanager
    async def _operation(self, path: PurePosixPath | None = None) -> AsyncIterator[None]:
        self._check_open()
        try:
            yield
        except GuestPathError as error:
            # Report the guest's errno against the path the caller asked for; valid path errors leave the machine clean.
            if error.errno is None:
                self.poisoned = True
                raise
            raise OSError(error.errno, os.strerror(error.errno), str(path or error.filename)) from error
        except (MachineTerminated, ExecSetupFailed, MachineCancelled) as error:
            self.poisoned = True
            raise machine_issue(error) from error
        except CommandOutcomeUnknown as error:
            # Retrying in place could run the command twice; a stage replay issues it once on a fresh machine.
            # That is safe only for roles without network: one that can mutate an external service needs a
            # durable command identity, or a hold on an unknown outcome.
            self.poisoned = True
            raise Restart(f"command outcome unknown: {error}") from error
        except GuestHelperFailed as error:
            self.poisoned = True
            raise Hold(f"environment helper failed: {describe_exception(error)}") from error
        except (TimeoutError, ConnectionError) as error:
            self.poisoned = True
            raise Transient("Environment operation did not resolve") from error
        except OSError as error:
            # Any other OS error is the host's own I/O, such as staging a transfer, never the caller's path.
            self.poisoned = True
            raise Hold(f"environment host I/O failed: {describe_exception(error)}") from error
        except BaseException:
            # Poison by default on cancellations or unexpected errors so in-flight helpers cannot contaminate reuse.
            self.poisoned = True
            raise

    @override
    async def run(self, cmd: str, *, timeout: float) -> CommandResult:
        self._ran_command = True
        started = time.monotonic()
        command = Command(("sh", "-c", cmd), timeout=timeout)
        async with self._operation():
            result = await self.machine.run(command)
        elapsed = time.monotonic() - started
        code = 124 if result.reason == ExitReason.TIMED_OUT else result.exit_code
        if code is None:
            self.poisoned = True
            raise Hold("environment terminated: command ended without an exit status")
        value = CommandResult(
            code,
            result.stdout.decode(errors="replace"),
            result.stderr.decode(errors="replace"),
            elapsed,
            result.stdout_truncated or result.stderr_truncated,
        )
        self._record_command(cmd, timeout, value)
        return value

    @override
    async def read(self, path: PurePosixPath, *, offset: int = 0, limit: int | None = None) -> bytes:
        if offset < 0 or (limit is not None and limit < 0):
            raise ValueError("offset and limit must be nonnegative")
        async with self._operation(path):
            with TemporaryDirectory() as directory:
                target, source = Path(directory) / "file", str(self.workdir / path)
                await self.machine.download_file(source, target)
                with target.open("rb") as source:
                    source.seek(offset)
                    return source.read() if limit is None else source.read(limit)

    @override
    async def write(self, path: PurePosixPath, data: bytes) -> None:
        await self._check_write_targets_for_pool((path,))
        async with self._operation(path):
            await self.machine.upload_files([(str(self.workdir / path), data)])
        self._record_write(path, data)

    @override
    async def write_many(self, files: Sequence[tuple[PurePosixPath, bytes]]) -> None:
        await self._check_write_targets_for_pool([path for path, _ in files])
        async with self._operation():
            await self.machine.upload_files([(str(self.workdir / path), data) for path, data in files])
        for path, data in files:
            self._record_write(path, data)

    @override
    async def close(self) -> None:
        await super().close()
        await self.owned.aclose()


@dataclass(frozen=True, slots=True)
class ShellboxEnvFactory(EnvFactory):
    """Open a task environment with its resources and setup commands applied."""

    machines: ShellboxContext
    runtime: MachineRuntimeSpec
    cleanup_timeout: float
    notify: Notify

    @override
    async def create(
        self, requirements: EnvironmentRequirements, resources: tuple[TaskResource, ...] = (), *, role: str
    ) -> ShellboxEnv:
        owned = AsyncExitStack()
        try:
            machine = await owned.enter_async_context(
                prepare_machine(
                    requirements, resources, self.machines, self.runtime, cleanup_timeout=self.cleanup_timeout
                )
            )
        except (MachineTerminated, ExecSetupFailed, MachineCancelled) as error:
            raise machine_issue(error) from error
        except (TimeoutError, ConnectionError) as error:
            raise Transient("Environment startup did not resolve") from error
        except MachineSetupError as error:
            raise EnvironmentSetupFailed(str(error)) from error
        image = digest((requirements, self.runtime))
        return ShellboxEnv(machine, image, self.notify, owned, requirements.working_directory or DEFAULT_MACHINE_WORKDIR)


@dataclass(frozen=True, slots=True)
class FakeCommand:
    result: CommandResult
    writes: Mapping[PurePosixPath, bytes]


class FakeEnv(_RecordedEnv):
    """An in-memory filesystem and explicitly scripted shell effects, without a shell parser."""

    def __init__(self, image: str, commands: Mapping[str, FakeCommand | Transient | Restart], notify: Notify) -> None:
        super().__init__(image, notify)
        self.commands = commands
        self.files: dict[PurePosixPath, bytes] = {}

    @override
    async def run(self, cmd: str, *, timeout: float) -> CommandResult:
        self._check_open()
        scripted = self.commands.get(cmd)
        if scripted is None:
            raise ValueError(f"Unscripted fake command: {cmd}")
        if isinstance(scripted, Transient | Restart):
            raise scripted
        self.files.update(scripted.writes)
        self._record_command(cmd, timeout, scripted.result)
        return scripted.result

    @override
    async def read(self, path: PurePosixPath, *, offset: int = 0, limit: int | None = None) -> bytes:
        self._check_open()
        if offset < 0 or (limit is not None and limit < 0):
            raise ValueError("offset and limit must be nonnegative")
        try:
            return self.files[path][offset : None if limit is None else offset + limit]
        except KeyError as error:
            raise FileNotFoundError(errno.ENOENT, "No such file", str(path)) from error

    @override
    async def write(self, path: PurePosixPath, data: bytes) -> None:
        self._check_open()
        self.files[path] = data
        self._record_write(path, data)


async def run_command(event: RunCommand, env: Env, *, notify: Notify) -> CommandResult:
    return await retry_effect(event, lambda: env.run(event.cmd, timeout=event.timeout), notify)


async def write_file(event: WriteFile, env: Env, *, notify: Notify) -> None:
    await retry_effect(event, lambda: env.write(event.path, event.data), notify)


async def write_files(event: WriteFiles, env: Env, *, notify: Notify) -> None:
    await retry_effect(event, lambda: env.write_many(event.files), notify)


async def read_file(event: ReadFile, env: Env, *, notify: Notify) -> bytes:
    return await retry_effect(event, lambda: env.read(event.path, offset=event.offset, limit=event.limit), notify)
