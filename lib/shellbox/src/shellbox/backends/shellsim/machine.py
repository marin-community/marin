# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""ShellSim implementation of the machine and persistent shell contracts.

Action bookkeeping belongs to the event loop. A captured cancellation token can be signalled
without taking the execution lock owned by the worker being interrupted.
"""

from __future__ import annotations

import asyncio
import errno
import io
import logging
import os
import re
import shlex
import stat
import tarfile
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path, PurePosixPath

try:
    import shellsim
except ModuleNotFoundError as error:
    if error.name != "shellsim":
        raise
    shellsim = None

from shellbox.image import TaskResource
from shellbox.machine import (
    DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES,
    SHELL_SIMULATOR_CAPABILITIES,
    Backend,
    Command,
    ExitReason,
    GuestPathError,
    Machine,
    MachineOutputLimitExceeded,
    MachineResourceExhausted,
    MachineSpec,
    MachineStartupRefused,
    MachineTerminated,
    PackageSpec,
    ProcessScope,
    Result,
    ShellStatus,
    ShellUpdate,
    UnsupportedMachineSpec,
    matches_execution_requirements,
)
from shellbox.task import MachineFactory

DEFAULT_CPU_LIMIT = 10_000_000_000
DEFAULT_DISK_LIMIT = 512 * 1024 * 1024
DEFAULT_OUTPUT_LIMIT = 128 * 1024 * 1024
DEFAULT_MEMORY_MB = 2048
SHELLSIM_EXTRA_REQUIRED = "ShellSim requires the shellbox shellsim extra"
SIMULATOR_PANIC_EXIT_CODE = 1
INTERRUPT_GRACE = 5.0
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
logger = logging.getLogger(__name__)

_PATH_ERRNOS = {
    "no such file or directory": errno.ENOENT,
    "not a directory": errno.ENOTDIR,
    "is a directory": errno.EISDIR,
    "permission denied": errno.EACCES,
    "too many levels of symbolic links": errno.ELOOP,
    "file name too long": errno.ENAMETOOLONG,
    "file exists": errno.EEXIST,
    "directory not empty": errno.ENOTEMPTY,
    "read-only filesystem": errno.EROFS,
}


@contextmanager
def _guest_path_errors() -> Iterator[None]:
    assert shellsim is not None
    try:
        yield
    except shellsim.SimulationError as error:
        message, _, path = str(error).partition(": ")
        if (code := _PATH_ERRNOS.get(message.lower())) is not None:
            raise GuestPathError(code, os.strerror(code), path) from error
        raise


def _log_worker_failure[T](worker: asyncio.Task[T]) -> None:
    """Observe late native failures without replacing the caller's cancellation."""
    if worker.cancelled():
        return
    error = worker.exception()
    if error is not None:
        logger.error("ShellSim worker failed after interruption", exc_info=error)


@dataclass(frozen=True)
class _RunningAction:
    cancellation: shellsim.CancellationToken
    worker: asyncio.Task[shellsim.RunResult]
    shell: shellsim.ShellSession | None


class ShellSimShellSession:
    """One persistent simulated shell with complete, synchronous commands."""

    interactive = False

    def __init__(self, machine: ShellSimMachine):
        self.machine = machine
        self.shell = machine.simulation.create_shell()

    async def execute(
        self, command: str, *, wait: float = 120, output_limit_bytes: int = DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES
    ) -> ShellUpdate:
        """Return a complete action; ``wait`` is an interactive polling hint."""
        try:
            result = await self.machine._run_source(command, shell=self.shell)
        except shellsim.SimulationError as error:
            output = str(error).encode()
            return ShellUpdate(
                output[:output_limit_bytes],
                ShellStatus.COMPLETED,
                SIMULATOR_PANIC_EXIT_CODE,
                len(output) > output_limit_bytes,
            )
        output = result.stdout + result.stderr
        return ShellUpdate(
            output[:output_limit_bytes],
            ShellStatus.COMPLETED,
            result.returncode,
            len(output) > output_limit_bytes,
        )

    async def read(
        self, *, wait: float = 0, output_limit_bytes: int = DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES
    ) -> ShellUpdate:
        raise UnsupportedMachineSpec("ShellSim completes each Bash action; no command remains to read")

    async def write(self, data: bytes) -> None:
        raise UnsupportedMachineSpec("ShellSim has no interactive stdin")

    async def interrupt(self) -> None:
        """Interrupt this shell's current action; an idle snapshot leaves later actions alone."""
        action = self.machine._active
        if action is not None and action.shell is self.shell:
            action.cancellation.cancel()
            deadline = asyncio.get_running_loop().time() + INTERRUPT_GRACE
            if not await self.machine._drain_worker(action.worker, deadline):
                raise MachineTerminated("ShellSim did not stop after interruption; machine is closed")

    async def close(self) -> None:
        await self.interrupt()


class ShellSimMachine(Machine):
    """One in-memory simulated machine and its private virtual filesystem."""

    def __init__(
        self, spec: MachineSpec, *, source: PackageSpec, context: shellsim.Context, cpu: int, disk: int, output: int
    ):
        self.spec = spec
        self.simulation = context.Environment(
            pypi_packages=source.pypi_packages,
            tools=source.tools,
            cpu=cpu,
            memory=(spec.memory_mb or DEFAULT_MEMORY_MB) * 1024 * 1024,
            disk=spec.storage_mb * 1024 * 1024 if spec.storage_mb is not None else disk,
            output=output,
        )
        self._lock = asyncio.Lock()
        self._closed = False
        self._active: _RunningAction | None = None
        self._shell = ShellSimShellSession(self)
        self.simulation.mkdir(spec.workdir, parents=True)
        for log_dir in ("/logs/agent", "/logs/verifier", "/logs/artifacts"):
            self.simulation.mkdir(log_dir, parents=True)
        for name in spec.env:
            if ENV_NAME.fullmatch(name) is None:
                raise ValueError(f"Invalid environment variable name: {name}")
        environment = " ".join(f"export {name}={shlex.quote(value)};" for name, value in spec.env.items())
        initial = self._shell.shell.run(f"cd {shlex.quote(spec.workdir)}; {environment}")
        initial.check_returncode()

    @asynccontextmanager
    async def _operation(self) -> AsyncIterator[None]:
        """Reject closed machines before queueing and recheck after acquiring the worker lock."""
        if self._closed:
            raise MachineTerminated("Machine is closed")
        async with self._lock:
            if self._closed:
                raise MachineTerminated("Machine is closed")
            yield

    async def _drain_worker[T](self, worker: asyncio.Task[T], deadline: float) -> bool:
        """Return True once the worker finishes, or close the machine and return False on expiry.

        Repeated waiter cancellation is deferred through this deadline, then re-raised.
        """
        interrupted = False
        loop = asyncio.get_running_loop()
        while not worker.done():
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                await asyncio.wait({worker}, timeout=remaining)
            except asyncio.CancelledError:
                interrupted = True
        completed = worker.done()
        if completed:
            _log_worker_failure(worker)
        else:
            self._closed = True
            worker.add_done_callback(_log_worker_failure)
            logger.warning("ShellSim interruption grace expired; machine is closed")
        if interrupted:
            raise asyncio.CancelledError
        return completed

    async def _await_worker[T](
        self, worker: asyncio.Task[T], cancellation: shellsim.CancellationToken | None = None
    ) -> T:
        """Keep serialization through cleanup, closing the machine if native work cannot stop."""
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            if cancellation is not None:
                cancellation.cancel()
            deadline = asyncio.get_running_loop().time() + INTERRUPT_GRACE
            await self._drain_worker(worker, deadline)
            raise

    async def _run_source(
        self, source: str, stdin: bytes = b"", *, shell: shellsim.ShellSession | None = None
    ) -> shellsim.RunResult:
        async with self._operation():
            return await self._run_source_locked(source, stdin, shell=shell)

    async def _run_source_locked(
        self, source: str, stdin: bytes = b"", *, shell: shellsim.ShellSession | None = None
    ) -> shellsim.RunResult:
        """Retain action ownership under the lock until cleanup completes or its grace expires."""
        runner = self.simulation.run if shell is None else shell.run
        cancellation = shellsim.CancellationToken()
        worker = asyncio.create_task(asyncio.to_thread(runner, source, stdin, cancellation=cancellation))
        self._active = _RunningAction(cancellation, worker, shell)
        try:
            result = await self._await_worker(worker, cancellation)
            if self.simulation.terminated:
                kind = (
                    MachineOutputLimitExceeded
                    if result.stop_reason == "output_limit_exceeded"
                    else MachineResourceExhausted
                )
                raise kind(f"ShellSim terminated: {result.stop_reason}")
            return result
        finally:
            self._active = None

    async def open_shell(self) -> ShellSimShellSession:
        if self._closed:
            raise MachineTerminated("Machine is closed")
        return self._shell

    async def open_process_scope(self) -> ProcessScope:
        raise UnsupportedMachineSpec("ShellSim does not provide confirmed scoped job teardown")

    async def run(self, command: Command) -> Result:
        if not command.argv:
            raise ValueError("Command argv is empty")
        if command.user not in (None, "0", "root"):
            raise UnsupportedMachineSpec("ShellSim does not provide separate execution users")
        for name in command.env:
            if ENV_NAME.fullmatch(name) is None:
                raise ValueError(f"Invalid environment variable name: {name}")
        cwd = command.cwd or self.spec.workdir
        environment = " ".join(
            f"export {name}={shlex.quote(value)};" for name, value in {**self.spec.env, **command.env}.items()
        )
        source = f"sh -c {shlex.quote(f'cd {shlex.quote(cwd)}; {environment} {shlex.join(command.argv)}')}"
        try:
            result = await asyncio.wait_for(self._run_source(source, command.stdin), timeout=command.timeout)
        except TimeoutError:
            return Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
        except shellsim.SimulationError as error:
            stderr = str(error).encode()
            limit = command.output_limit_bytes
            return Result(
                SIMULATOR_PANIC_EXIT_CODE,
                b"",
                stderr[:limit],
                False,
                len(stderr) > limit,
                ExitReason.EXITED,
            )
        limit = command.output_limit_bytes
        return Result(
            result.returncode,
            result.stdout[:limit],
            result.stderr[:limit],
            len(result.stdout) > limit,
            len(result.stderr) > limit,
            ExitReason.EXITED,
        )

    async def upload_resource(self, resource: TaskResource) -> None:
        if resource.mtime_ns is not None:
            raise UnsupportedMachineSpec("The built-in filesystem cannot preserve resource timestamps")
        await super().upload_resource(resource)

    async def upload(self, source: Path, target: str) -> None:
        async with self._operation():
            with _guest_path_errors():
                if source.is_dir():
                    await self._await_worker(
                        asyncio.create_task(asyncio.to_thread(self.simulation.mount, source, target))
                    )
                    mode = stat.S_IMODE(source.stat().st_mode)
                    result = await self._run_source_locked(f"chmod {mode:o} {shlex.quote(target)}")
                    result.check_returncode()
                    return
                self.simulation.mkdir(str(PurePosixPath(target).parent), parents=True)
                self.simulation.write_file(target, source.read_bytes(), mode=stat.S_IMODE(source.stat().st_mode))

    async def download_file(self, source: str, target: Path) -> None:
        async with self._operation():
            with _guest_path_errors():
                data = self.simulation.read_file(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    async def download(self, source: str, target: Path) -> None:
        if not target.is_dir():
            await self.download_file(source, target)
            return
        async with self._operation():
            archive = f"/__harbor_download_{uuid.uuid4().hex}.tar"
            command = f"tar -cf {shlex.quote(archive)} -C {shlex.quote(source)} ."
            result = await self._run_source_locked(command)
            result.check_returncode()
            payload = self.simulation.read_file(archive)
            await self._run_source_locked(f"rm -f {shlex.quote(archive)}")
            with tarfile.open(fileobj=io.BytesIO(payload)) as contents:
                contents.extractall(target, filter="data")

    async def close(self) -> None:
        """Close admission and allow at most one grace period for native cleanup."""
        self._closed = True
        deadline = asyncio.get_running_loop().time() + INTERRUPT_GRACE
        # No action can start after admission closes; None still permits an active file transfer.
        action = self._active
        if action is not None:
            action.cancellation.cancel()
            if not await self._drain_worker(action.worker, deadline):
                return
        try:
            async with asyncio.timeout_at(deadline):
                async with self._lock:
                    pass
        except TimeoutError:
            logger.warning("ShellSim close grace expired while waiting for file transfer cleanup")


class ShellSimMachineFactory(MachineFactory):
    """Share installation policy and prepared software across fresh worker machines."""

    backend: Backend = Backend.SHELLSIM

    def __init__(
        self,
        *,
        context: shellsim.Context | None = None,
        pypi_catalog: str | None = None,
        cpu: int = DEFAULT_CPU_LIMIT,
        disk: int = DEFAULT_DISK_LIMIT,
        output: int = DEFAULT_OUTPUT_LIMIT,
    ):
        self._context = context
        self.pypi_catalog = pypi_catalog
        self.cpu = cpu
        self.disk = disk
        self.output = output

    @cached_property
    def context(self) -> shellsim.Context:
        if shellsim is None:
            raise MachineStartupRefused(SHELLSIM_EXTRA_REQUIRED)
        if self._context is not None:
            return self._context
        return shellsim.Context(
            pypi_catalog=self.pypi_catalog,
            trusted_precompiled=self.pypi_catalog in (None, shellsim.DEFAULT_PYPI_CATALOG),
        )

    def _check_spec(self, spec: MachineSpec) -> PackageSpec:
        if shellsim is None:
            raise UnsupportedMachineSpec(SHELLSIM_EXTRA_REQUIRED)
        if spec.cpus is not None or spec.gpus:
            raise UnsupportedMachineSpec("ShellSim does not provide host CPU or GPU allocations")
        if not isinstance(spec.source, PackageSpec):
            raise UnsupportedMachineSpec("ShellSim requires a PackageSpec source")
        return spec.source

    def matches(self, spec: MachineSpec) -> bool:
        try:
            self._check_spec(spec)
        except UnsupportedMachineSpec:
            return False
        return matches_execution_requirements(
            spec,
            capabilities=SHELL_SIMULATOR_CAPABILITIES,
            image_reference=None,
            backend=self.backend,
        )

    async def create(self, spec: MachineSpec) -> ShellSimMachine:
        source = self._check_spec(spec)
        return await asyncio.to_thread(
            ShellSimMachine,
            spec,
            source=source,
            context=self.context,
            cpu=self.cpu,
            disk=self.disk,
            output=self.output,
        )
