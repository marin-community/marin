# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A task-declared environment startup budget reaches its machine's start deadline."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from shellbox.backends.docker.machine import DockerMachineFactory
from shellbox.context import ShellboxContext
from shellbox.machine import Command, CommandSemantics, ExitReason, Machine, Result
from taskcompendium.models import EnvironmentRequirements

from rolloutengine import machines
from rolloutengine.test_support import arithmetic_task, machine_runtime, rollout_spec
from rolloutengine.validation import validate_spec

BASE_ENVIRONMENT = EnvironmentRequirements(
    docker_image="fixture@sha256:" + "a" * 64,
    command_semantics=CommandSemantics.LINUX_PROCESS,
    setup_commands=("pip install --no-index /tests/wheels/*.whl",),
)


def declared(seconds: float) -> EnvironmentRequirements:
    return BASE_ENVIRONMENT.model_copy(update={"startup_timeout": seconds})


class SetupMachine(Machine):
    """A machine that accepts every command and records whether the start deadline still held."""

    def __init__(self, deadlines: "RecordedTimeouts") -> None:
        self.deadlines = deadlines
        self.commands: list[Command] = []
        self.setup_under_deadline: list[bool] = []

    async def run(self, command: Command) -> Result:
        self.commands.append(command)
        self.setup_under_deadline.append(self.deadlines.inside)
        return Result(0, b"", b"", False, False, ExitReason.EXITED)

    async def upload(self, source: Path, target: str) -> None:
        pass

    async def download(self, source: str, target: Path) -> None:
        raise AssertionError("Setup downloads nothing")

    async def close(self) -> None:
        pass


class _StartDeadline:
    """One ``asyncio.timeout`` scope that records whether the work it bounds is still inside it."""

    def __init__(self, owner: "RecordedTimeouts", seconds: float | None) -> None:
        self.owner = owner
        self.timeout = asyncio.timeout(seconds)

    async def __aenter__(self) -> asyncio.Timeout:
        entered = await self.timeout.__aenter__()
        self.owner.inside = True
        return entered

    async def __aexit__(self, *error: object) -> bool | None:
        self.owner.inside = False
        return await self.timeout.__aexit__(*error)


@dataclass
class RecordedTimeouts:
    """The engine's ``asyncio``, recording each start deadline and whether setup ran inside it."""

    delays: list[float | None] = field(default_factory=list)
    inside: bool = False

    def __getattr__(self, name: str) -> object:
        return getattr(asyncio, name)

    def timeout(self, seconds: float | None) -> _StartDeadline:
        self.delays.append(seconds)
        return _StartDeadline(self, seconds)


async def prepare(monkeypatch, requirements: EnvironmentRequirements, startup_timeout: float) -> SetupMachine:
    """Prepare a task machine for ``requirements`` under a deployment with ``startup_timeout``."""
    deadlines = RecordedTimeouts()
    machine = SetupMachine(deadlines)
    monkeypatch.setattr(machines, "asyncio", deadlines)

    @asynccontextmanager
    async def allocate(_machines, _spec, _runtime, _cleanup):
        yield machine

    monkeypatch.setattr(machines, "_attempt_machine", allocate)
    runtime = machine_runtime(startup_timeout=startup_timeout)
    async with machines.prepare_machine(requirements, (), ShellboxContext(()), runtime, cleanup_timeout=1):
        pass
    return machine


@pytest.mark.asyncio
async def test_the_whole_start_waits_for_the_declared_budget(monkeypatch):
    machine = await prepare(monkeypatch, declared(900.0), startup_timeout=60.0)
    assert set(machine.deadlines.delays) == {900.0}
    assert machine.setup_under_deadline == [True]
    assert [command.timeout for command in machine.commands] == [900.0]


@pytest.mark.parametrize("attempt_timeout,rejected", [(900.0, True), (1800.0, False)])
def test_a_start_budget_must_stay_below_the_attempt_deadline(attempt_timeout, rejected):
    spec = rollout_spec(
        arithmetic_task(environment_requirements=declared(900.0)),
        machine=machine_runtime(startup_timeout=900.0),
        attempt_timeout=attempt_timeout,
    )
    if rejected:
        with pytest.raises(ValueError, match="attempt deadline"):
            validate_spec(spec, ShellboxContext(()))
    else:
        assert validate_spec(spec, ShellboxContext((DockerMachineFactory(),))) is None
