# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A task that needs network only for setup goes offline before its harness starts."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from shellbox.context import ShellboxContext
from shellbox.machine import (
    Command,
    CommandSemantics,
    ExitReason,
    Machine,
    MachineOperationFailed,
    NetworkPolicy,
    Result,
)
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.models import EnvironmentRequirements

from rolloutengine import machines

REQUIREMENTS = EnvironmentRequirements(
    docker_image="fixture@sha256:" + "a" * 64,
    command_semantics=CommandSemantics.LINUX_PROCESS,
    network=NetworkPolicy.ALLOW,
    offline_after_setup=True,
    setup_commands=("git clone https://example.invalid/repo /testbed",),
    execution_user="10001",
)
RUNTIME = MachineRuntimeSpec(
    network=NetworkPolicy.ALLOW,
    cpus=None,
    memory_mb=None,
    storage_mb=None,
    gpus=0,
    startup_timeout=60,
    cleanup_timeout=None,
)


class RecordingMachine(Machine):
    def __init__(self, cut_fails: bool = False):
        self.events: list[str] = []
        self.cut_fails = cut_fails

    async def run(self, command: Command) -> Result:
        self.events.append(f"run as {command.user}: {command.argv[-1]}")
        return Result(0, b"", b"", False, False, ExitReason.EXITED)

    async def upload(self, source: Path, target: str) -> None:
        self.events.append(f"upload {target}")

    async def download(self, source: str, target: Path) -> None:
        raise AssertionError("setup downloads nothing")

    async def close(self) -> None:
        self.events.append("close")

    async def block_network(self) -> None:
        self.events.append("block network")
        if self.cut_fails:
            raise MachineOperationFailed("egress still open")


def _prepare(monkeypatch, machine: RecordingMachine) -> Machine:
    @asynccontextmanager
    async def allocate(_machines, spec, _runtime, _cleanup):
        assert spec.offline_after_setup and spec.network is NetworkPolicy.ALLOW
        yield machine

    monkeypatch.setattr(machines, "_attempt_machine", allocate)

    async def scenario():
        async with machines.prepare_machine(
            REQUIREMENTS, (), ShellboxContext(()), RUNTIME, cleanup_timeout=1
        ) as prepared:
            return prepared

    return asyncio.run(scenario())


def test_setup_runs_online_then_the_network_is_cut_before_the_agent_user_gets_the_machine(monkeypatch):
    machine = RecordingMachine()
    _prepare(monkeypatch, machine)
    cut = machine.events.index("block network")
    assert any("git clone" in event for event in machine.events[:cut])
    # Everything after the cut runs as the execution user: only the user probe, never setup.
    assert machine.events[cut + 1 :] == ["run as 10001: true"]


def test_a_failed_network_cut_fails_the_machine_start(monkeypatch):
    with pytest.raises(MachineOperationFailed, match="egress still open"):
        _prepare(monkeypatch, RecordingMachine(cut_fails=True))
