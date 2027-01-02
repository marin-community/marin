# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Machine creation, resource installation, and bounded cleanup."""

import asyncio
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import replace
from functools import partial

from rigging.task_errors import RetryDisposition, setup_exit_is_task_failure
from shellbox.context import ShellboxContext
from shellbox.image import TaskResource
from shellbox.machine import (
    Command,
    ExitReason,
    Machine,
    MachineCapability,
    MachineSpec,
    Result,
    finish_setup,
)
from shellbox.requirements import MachineRuntimeSpec, machine_spec
from shellbox.users import with_user
from taskcompendium.models import EnvironmentRequirements
from taskcompendium.runtime.environment import resolve_host_environment, setup_commands

from rolloutengine.cleanup import _Cleanup

SETUP_OUTPUT_CHARS = 2000
"""How much of a failed setup command's stdout and stderr the error keeps, from the end."""


def _attempt_machine(
    machines: ShellboxContext,
    spec: MachineSpec,
    runtime: MachineRuntimeSpec,
    cleanup: _Cleanup,
) -> AbstractAsyncContextManager[Machine]:
    return machines.allocate_machine(
        spec,
        cleanup_timeout=runtime.cleanup_timeout or cleanup.timeout,
        on_cleanup_error=partial(cleanup.record, "machine_close"),
    )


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
    host_environment: Mapping[str, str] | None = None,
) -> Machine | None:
    """Prepare a task machine with its resources and setup commands."""
    if runtime is None:
        return None
    user = requirements.execution_user

    deadline = None
    if runtime.startup_timeout is not None:
        deadline = asyncio.get_running_loop().time() + runtime.startup_timeout
    async with asyncio.timeout_at(deadline):
        spec = machine_spec(requirements, runtime, required_capabilities=required_capabilities, resources=resources)
        environment = dict(os.environ) if host_environment is None else host_environment
        spec = await asyncio.to_thread(resolve_host_environment, requirements, spec, environment)

    # An admission-queue wait is not startup work: Shellbox starts the budget it
    # gives the machine when the creation leaves the node's queue, so the machine is
    # given what the preparation above left. A timed-out or cancelled creation is
    # closed by its lease.
    remaining = None if deadline is None else max(0.0, deadline - asyncio.get_running_loop().time())
    spec = replace(spec, startup_timeout=remaining)
    machine = await owned.enter_async_context(_attempt_machine(machines, spec, runtime, cleanup))

    # Upload and setup get that budget again, measured from the machine's arrival:
    # the machine start spent its copy of it behind the queue, and the queue wait
    # must not take the time the setup needs.
    setup_deadline = None if remaining is None else asyncio.get_running_loop().time() + remaining
    async with asyncio.timeout_at(setup_deadline):
        for resource in resources:
            await machine.upload_resource(resource)
        for command in setup_commands(requirements, spec, timeout=runtime.startup_timeout):
            result = await machine.run(command)
            if result.reason == ExitReason.TIMED_OUT:
                raise MachineSetupTimeout(command.argv[-1], result)
            if result.exit_code != 0:
                raise MachineSetupError(command.argv[-1], result)
        # A task that needs network only for setup goes offline here, before the harness's first turn.
        await finish_setup(machine, spec)
        machine = with_user(machine, user)
        if user is not None:
            result = await machine.run(Command(("true",), timeout=runtime.startup_timeout))
            if result.reason == ExitReason.TIMED_OUT:
                raise TimeoutError("Execution user startup probe timed out")
            if result.exit_code != 0:
                raise RuntimeError(f"Execution user startup probe failed: {result.reason}, exit={result.exit_code}")
    return machine


@asynccontextmanager
async def prepare_machine(
    requirements: EnvironmentRequirements,
    resources: tuple[TaskResource, ...],
    machines: ShellboxContext,
    runtime: MachineRuntimeSpec,
    *,
    cleanup_timeout: float,
    required_capabilities: MachineCapability = MachineCapability.NONE,
) -> AsyncIterator[Machine]:
    """Install resources and run setup on a machine, closing it when the context exits.

    Cleanup failures propagate after a successful body, or are attached to its exception as a note.
    ``runtime.cleanup_timeout`` overrides the supplied cleanup deadline when set.
    """
    cleanup = _Cleanup(cleanup_timeout)
    try:
        async with AsyncExitStack() as owned:
            machine = await _prepare_machine(
                requirements,
                runtime,
                resources,
                machines,
                cleanup,
                owned,
                required_capabilities=required_capabilities,
            )
            assert machine is not None
            yield machine
    except BaseException as error:
        if cleanup.errors:
            error.add_note(f"Machine cleanup failed: {[failure.operation for failure in cleanup.errors]}")
        raise
    if cleanup.errors:
        raise RuntimeError(f"Machine cleanup failed: {[error.operation for error in cleanup.errors]}")
