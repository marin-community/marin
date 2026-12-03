# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Machine creation, resource installation, and bounded cleanup."""

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from rigging.task_errors import RetryDisposition, setup_exit_is_task_failure
from shellbox.context import MachineLease, ShellboxContext
from shellbox.image import TaskResource
from shellbox.machine import (
    Command,
    ExitReason,
    Machine,
    MachineCapability,
    Result,
)
from shellbox.requirements import MachineRuntimeSpec, machine_spec
from shellbox.users import with_user
from taskcompendium.models import EnvironmentRequirements, TaskSpec
from taskcompendium.runtime.environment import resolve_host_environment
from taskcompendium.runtime.resources import resource_bytes

from rolloutengine.cleanup import _Cleanup, _CleanupError

SETUP_OUTPUT_CHARS = 2000
"""How much of a failed setup command's stdout and stderr the error keeps, from the end."""


async def _install_resources(machine: Machine, resources: tuple[TaskResource, ...]) -> None:
    with TemporaryDirectory(prefix="rollout-files-") as directory:
        for index, resource in enumerate(resources):
            source = Path(directory) / str(index)
            source.write_bytes(resource_bytes(resource))
            source.chmod(0o644 if resource.mode is None else int(resource.mode, 8))
            if resource.mtime_ns is not None:
                os.utime(source, ns=(resource.mtime_ns, resource.mtime_ns))
            await machine.upload(source, f"/{resource.path}")


async def _acquire_machine(
    runtime: MachineRuntimeSpec,
    lease: MachineLease,
    cleanup: _Cleanup,
    owned: AsyncExitStack,
) -> MachineLease:
    """Enter a Shellbox lease and apply the attempt's cleanup budget at exit."""
    machine_cleanup = cleanup
    if runtime.cleanup_timeout is not None:
        machine_cleanup = _Cleanup(runtime.cleanup_timeout, cleanup.errors)
    operation = "machine_close"
    async with AsyncExitStack() as allocation:
        try:
            await allocation.enter_async_context(lease)
        except (TimeoutError, asyncio.CancelledError):
            if lease.cleanup_pending:
                cleanup.errors.append(_CleanupError(operation, "CleanupPending"))
            raise
        owned.push_async_callback(machine_cleanup.run, operation, allocation.pop_all().aclose)
    return lease


def _output_tail(output: bytes) -> str:
    """The last ``SETUP_OUTPUT_CHARS`` characters of a command's output, for an error message."""
    text = output.decode(errors="replace").strip()
    if len(text) <= SETUP_OUTPUT_CHARS:
        return text
    return f"...{text[-SETUP_OUTPUT_CHARS:]}"


class MachineSetupError(RuntimeError):
    """An authored setup command returned without completing successfully."""

    def __init__(self, command: str, result: Result):
        self.command = command
        self.reason = result.reason
        self.exit_code = result.exit_code
        self.stdout = _output_tail(result.stdout)
        self.stderr = _output_tail(result.stderr)
        super().__init__(
            f"Environment setup command failed: {self.reason}, exit={self.exit_code}; "
            f"command: {self.command!r}; stdout: {self.stdout!r}; stderr: {self.stderr!r}"
        )

    def retry_disposition(self) -> RetryDisposition:
        """Classify the setup exit at its source: a signal exit or lost shell can
        pass on a fresh machine; a normal non-zero exit is the task's own failure."""
        if self.reason is ExitReason.TIMED_OUT or not setup_exit_is_task_failure(self.exit_code or 0):
            return RetryDisposition.TRANSIENT
        return RetryDisposition.PERMANENT


class MachineSetupTimeout(MachineSetupError, TimeoutError):
    """An authored setup command reported a timeout."""


async def _prepare_machine(
    requirements: EnvironmentRequirements,
    runtime: MachineRuntimeSpec | None,
    resources: tuple[TaskResource, ...],
    machines: ShellboxContext,
    cleanup: _Cleanup,
    owned: AsyncExitStack,
    *,
    required_capabilities: MachineCapability = MachineCapability.NONE,
) -> Machine | None:
    """Prepare a task machine with its resources and setup commands."""
    if runtime is None:
        return None
    user = requirements.execution_user

    async with asyncio.timeout(runtime.startup_timeout):
        spec = machine_spec(requirements, runtime, required_capabilities=required_capabilities)
        spec = await asyncio.to_thread(resolve_host_environment, requirements, spec, dict(os.environ))

        lease = await _acquire_machine(runtime, machines.allocate_machine(spec), cleanup, owned)
        machine = with_user(lease.machine, user)
        await _install_resources(machine, resources)
        for command in requirements.setup_commands:
            result = await machine.run(Command(("sh", "-c", command), timeout=runtime.startup_timeout, user="0"))
            if result.reason == ExitReason.TIMED_OUT:
                raise MachineSetupTimeout(command, result)
            if result.exit_code != 0:
                raise MachineSetupError(command, result)
        if user is not None:
            result = await machine.run(Command(("true",), timeout=runtime.startup_timeout))
            if result.reason == ExitReason.TIMED_OUT:
                raise TimeoutError("Execution user startup probe timed out")
            if result.exit_code != 0:
                raise RuntimeError(f"Execution user startup probe failed: {result.reason}, exit={result.exit_code}")
    return machine


@asynccontextmanager
async def task_machine(
    task: TaskSpec, machines: ShellboxContext, runtime: MachineRuntimeSpec, *, cleanup_timeout: float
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
        machines,
        runtime,
        cleanup_timeout=cleanup_timeout,
    ) as machine:
        yield machine


@asynccontextmanager
async def prepare_machine(
    requirements: EnvironmentRequirements,
    resources: tuple[TaskResource, ...],
    machines: ShellboxContext,
    runtime: MachineRuntimeSpec,
    *,
    cleanup_timeout: float,
) -> AsyncIterator[Machine]:
    """Install resources and run setup on a machine, closing it when the context exits.

    Cleanup failures propagate after a successful body, or are attached to its exception as a note.
    ``runtime.cleanup_timeout`` overrides the supplied cleanup deadline when set.
    """
    cleanup = _Cleanup(cleanup_timeout)
    try:
        async with AsyncExitStack() as owned:
            machine = await _prepare_machine(requirements, runtime, resources, machines, cleanup, owned)
            assert machine is not None
            yield machine
    except BaseException as error:
        if cleanup.errors:
            error.add_note(f"Machine cleanup failed: {[failure.operation for failure in cleanup.errors]}")
        raise
    if cleanup.errors:
        raise RuntimeError(f"Machine cleanup failed: {[error.operation for error in cleanup.errors]}")
