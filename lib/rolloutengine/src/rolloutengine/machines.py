# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Machine creation, resource installation, and bounded cleanup."""

import asyncio
import os
import shlex
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from shellbox.image import DockerfileSource, RegistryImage
from shellbox.machine import (
    Backend,
    Command,
    ExecutionRequirements,
    ExitReason,
    HostImage,
    Machine,
    MachineFactory,
    MachineSpec,
    PackageSpec,
    ProcessMachine,
    ProcessSession,
    Result,
    UnsupportedMachineSpec,
)
from taskcompendium.models import (
    CommandSemantics,
    EnvironmentRequirements,
    TaskResource,
    TaskSpec,
    require_resolved_environment,
)
from taskcompendium.repository_shell import repository_shell_environment
from taskcompendium.runtime.environment import prepare_machine_spec
from taskcompendium.runtime.resources import resource_bytes

from rolloutengine.cleanup import _Cleanup, _retain_task
from rolloutengine.models import MachineRuntimeSpec

SETUP_OUTPUT_CHARS = 2000
"""How much of a failed setup command's stdout and stderr the error keeps, from the end."""


@dataclass(frozen=True)
class _UserMachine:
    machine: Machine
    user: str

    async def run(self, command: Command):
        return await self.machine.run(replace(command, user=self.user) if command.user is None else command)

    async def upload(self, source: Path, target: str) -> None:
        await self.machine.upload(source, target)

    async def download(self, source: str, target: Path) -> None:
        await self.machine.download(source, target)

    async def close(self) -> None:
        await self.machine.close()


async def _install_resources(machine: Machine, resources: tuple[TaskResource, ...]) -> None:
    with TemporaryDirectory(prefix="rollout-files-") as directory:
        for index, resource in enumerate(resources):
            source = Path(directory) / str(index)
            source.write_bytes(resource_bytes(resource))
            source.chmod(0o644 if resource.mode is None else int(resource.mode, 8))
            if resource.mtime_ns is not None:
                os.utime(source, ns=(resource.mtime_ns, resource.mtime_ns))
            target = f"/{resource.path}"
            await machine.upload(source, target)
            # Single-file uploads on some backends write bytes only; restore the
            # declared metadata inside the guest so every backend receives the
            # same state. On archive-transfer backends this re-asserts the
            # values the upload already preserved.
            restore = []
            if resource.mode is not None:
                restore.append(f"chmod {int(resource.mode, 8):o} {shlex.quote(target)}")
            if resource.mtime_ns is not None:
                seconds, nanoseconds = divmod(resource.mtime_ns, 1_000_000_000)
                restore.append(f"touch -d @{seconds}.{nanoseconds:09d} {shlex.quote(target)}")
            if restore:
                await machine.run(Command(("sh", "-c", " && ".join(restore)), user="0"))


SETUP_SHELL_DISPATCH = 'if [ -x /bin/bash ]; then exec /bin/bash -c "$1"; else exec /bin/sh -c "$1"; fi'
"""Replay a declared setup through Bash when the image provides it.

The native runtime dispatches task commands bash-preferring (the bake's
composed builds replay the same dispatch), so a declared setup that uses a
Bash-only feature — SWE-Lego's bootstrap opens with ``set -euo pipefail``,
which dash refuses — executes under the same shell the conversion recorded
it for, on every route that replays it.
"""


def setup_dispatch(command: str) -> tuple[str, ...]:
    """The argv that replays one declared setup command bash-preferring."""
    return ("/bin/sh", "-c", SETUP_SHELL_DISPATCH, "setup", command)


def _machine_spec(
    requirements: EnvironmentRequirements,
    runtime: MachineRuntimeSpec,
    docker_build_source: DockerfileSource | None = None,
) -> MachineSpec:
    if requirements.docker_build is None or docker_build_source is None:
        require_resolved_environment(requirements)
    repository = repository_shell_environment(requirements)
    if requirements.docker_build is not None and docker_build_source is not None:
        source = docker_build_source
    elif requirements.docker_image is not None:
        source = RegistryImage(requirements.docker_image)
    elif requirements.packages_lock is not None:
        source = HostImage()
    elif requirements.package_spec is not None:
        source = requirements.package_spec
    elif requirements.command_semantics == CommandSemantics.SHELL_SIMULATOR:
        source = PackageSpec()
    else:
        raise UnsupportedMachineSpec("Machine execution requires explicit semantics and native dependencies")
    workdir = requirements.working_directory
    if workdir is None:
        workdir = (
            repository.workspace
            if repository is not None
            else "" if requirements.docker_image or requirements.docker_build else "/workspace"
        )
    return MachineSpec(
        source=source,
        workdir=workdir,
        network=runtime.network,
        memory_mb=runtime.memory_mb,
        cpus=runtime.cpus,
        storage_mb=runtime.storage_mb,
        gpus=runtime.gpus,
        startup_timeout=runtime.startup_timeout,
    )


async def _discard_machine(creation: asyncio.Task[Machine], cleanup: _Cleanup) -> None:
    machine = await creation
    await _Cleanup(cleanup.timeout).run("late_machine_close", machine.close)


async def _acquire_machine(
    runtime: MachineRuntimeSpec,
    spec: MachineSpec,
    factories: Mapping[str, MachineFactory],
    cleanup: _Cleanup,
    owned: AsyncExitStack,
) -> Machine:
    """Create a machine closed by ``owned``, retaining ownership if creation outlives cancellation."""
    machine_cleanup = cleanup
    if runtime.cleanup_timeout is not None:
        machine_cleanup = _Cleanup(runtime.cleanup_timeout, cleanup.errors)
    factory = factories[runtime.backend]
    creation = asyncio.create_task(factory.create(spec))
    try:
        machine = await asyncio.shield(creation)
    except asyncio.CancelledError:
        _retain_task(asyncio.create_task(_discard_machine(creation, machine_cleanup)))
        raise
    owned.push_async_callback(machine_cleanup.run, "machine_close", machine.close)
    return machine if runtime.user is None else _UserMachine(machine, runtime.user)


def _output_tail(output: bytes) -> str:
    """The last ``SETUP_OUTPUT_CHARS`` characters of a command's output, for an error message."""
    text = output.decode(errors="replace").strip()
    if len(text) <= SETUP_OUTPUT_CHARS:
        return repr(text)
    return repr(f"...{text[-SETUP_OUTPUT_CHARS:]}")


async def _prepare_machine(
    requirements: EnvironmentRequirements,
    runtime: MachineRuntimeSpec | None,
    resources: tuple[TaskResource, ...],
    factories: Mapping[str, MachineFactory],
    cleanup: _Cleanup,
    owned: AsyncExitStack,
    docker_build_source: DockerfileSource | None = None,
) -> Machine | None:
    """Prepare a task machine with its resources and setup commands."""
    if runtime is None:
        return None
    async with asyncio.timeout(runtime.startup_timeout):
        prepared = await asyncio.to_thread(
            prepare_machine_spec,
            requirements,
            factories[runtime.backend],
            _machine_spec(requirements, runtime, docker_build_source),
            dict(os.environ),
        )
        machine = await _acquire_machine(runtime, prepared, factories, cleanup, owned)
        await _install_resources(machine, resources)
        for command in requirements.setup_commands:
            result = await machine.run(Command(setup_dispatch(command), timeout=runtime.startup_timeout, user="0"))
            if result.reason == ExitReason.TIMED_OUT:
                raise TimeoutError("Environment setup command timed out")
            if result.exit_code != 0:
                raise RuntimeError(
                    f"Environment setup command failed: {result.reason}, exit={result.exit_code}; "
                    f"command: {command!r}; stdout: {_output_tail(result.stdout)}; stderr: {_output_tail(result.stderr)}"
                )
        if runtime.user is not None:
            result = await machine.run(Command(("true",), timeout=runtime.startup_timeout))
            if result.reason == ExitReason.TIMED_OUT:
                raise TimeoutError("Execution user startup probe timed out")
            if result.exit_code != 0:
                raise RuntimeError(f"Execution user startup probe failed: {result.reason}, exit={result.exit_code}")
    return machine


@dataclass(frozen=True)
class _OwnedMachine:
    """A machine the attempt closes; closing it early would bypass bounded cleanup."""

    machine: Machine

    async def run(self, command: Command) -> Result:
        return await self.machine.run(command)

    async def upload(self, source: Path, target: str) -> None:
        await self.machine.upload(source, target)

    async def download(self, source: str, target: Path) -> None:
        await self.machine.download(source, target)

    async def open_process(self, command: Command) -> ProcessSession:
        if not isinstance(self.machine, ProcessMachine):
            raise UnsupportedMachineSpec("The owned machine does not support persistent process sessions")
        return await self.machine.open_process(command)

    async def close(self) -> None:
        pass


@dataclass(frozen=True)
class _AttemptMachineFactory:
    """Create grading machines under the attempt's startup deadline, user, and cleanup."""

    runtime: MachineRuntimeSpec
    factories: Mapping[str, MachineFactory]
    cleanup: _Cleanup
    owned: AsyncExitStack

    @property
    def backend(self) -> Backend:
        return self.factories[self.runtime.backend].backend

    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        self.factories[self.runtime.backend].check_environment(requirements, spec)

    async def create(self, spec: MachineSpec) -> Machine:
        async with asyncio.timeout(self.runtime.startup_timeout):
            machine = await _acquire_machine(self.runtime, spec, self.factories, self.cleanup, self.owned)
        return _OwnedMachine(machine)


@asynccontextmanager
async def _machine_ownership(cleanup_timeout: float) -> AsyncIterator[tuple[_Cleanup, AsyncExitStack]]:
    cleanup = _Cleanup(cleanup_timeout)
    try:
        async with AsyncExitStack() as owned:
            yield cleanup, owned
    except BaseException as error:
        if cleanup.errors:
            error.add_note(f"Machine cleanup failed: {[failure.operation for failure in cleanup.errors]}")
        raise
    if cleanup.errors:
        raise RuntimeError(f"Machine cleanup failed: {[error.operation for error in cleanup.errors]}")


@asynccontextmanager
async def grading_machine_factory(
    factory: MachineFactory, runtime: MachineRuntimeSpec, *, cleanup_timeout: float
) -> AsyncIterator[MachineFactory]:
    """Own grading machines until exit and enforce their declared startup and cleanup deadlines.

    Cleanup failures raise after a successful body or attach a note to its exception.
    A runtime cleanup deadline overrides the caller's fallback deadline.
    """
    async with _machine_ownership(cleanup_timeout) as (cleanup, owned):
        yield _AttemptMachineFactory(runtime, {runtime.backend: factory}, cleanup, owned)


@asynccontextmanager
async def task_machine(
    task: TaskSpec,
    factory: MachineFactory,
    runtime: MachineRuntimeSpec,
    *,
    cleanup_timeout: float,
    docker_build_source: DockerfileSource | None = None,
) -> AsyncIterator[Machine]:
    """Start a machine for ``task``: install its resources and run its setup commands. Close it on exit.

    The machine is for a harness that runs without the engine. ``runtime.cleanup_timeout``, when it is set,
    replaces ``cleanup_timeout`` for the machine's close. A close that fails or misses its deadline raises
    ``RuntimeError`` after the body returns. If the body raises, its exception propagates with a note that names
    the failed closes.
    """
    async with prepare_machine(
        task.environment_requirements,
        task.resources.all + task.resources.worker,
        factory,
        runtime,
        cleanup_timeout=cleanup_timeout,
        docker_build_source=docker_build_source,
    ) as machine:
        yield machine


@asynccontextmanager
async def prepare_machine(
    requirements: EnvironmentRequirements,
    resources: tuple[TaskResource, ...],
    factory: MachineFactory,
    runtime: MachineRuntimeSpec,
    *,
    cleanup_timeout: float,
    docker_build_source: DockerfileSource | None = None,
) -> AsyncIterator[Machine]:
    """Install resources and run setup on a machine, closing it when the context exits.

    Cleanup failures propagate after a successful body, or are attached to its exception as a note.
    ``runtime.cleanup_timeout`` overrides the supplied cleanup deadline when set.
    """
    async with _machine_ownership(cleanup_timeout) as (cleanup, owned):
        machine = await _prepare_machine(
            requirements, runtime, resources, {runtime.backend: factory}, cleanup, owned, docker_build_source
        )
        assert machine is not None
        yield machine
