# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Set the execution user of commands without changing the machine or its files."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from shellbox.image import TaskResource
from shellbox.machine import (
    Command,
    HostImage,
    Machine,
    MachineSpec,
    PackageSpec,
    ProcessMachine,
    ProcessSession,
    Result,
)

ROOT = "0"


@dataclass(frozen=True)
class _UserMachine(Machine):
    machine: Machine
    user: str

    def _command(self, command: Command) -> Command:
        return replace(command, user=self.user) if command.user is None else command

    async def run(self, command: Command) -> Result:
        return await self.machine.run(self._command(command))

    async def upload(self, source: Path, target: str) -> None:
        await self.machine.upload(source, target)

    async def upload_resource(self, resource: TaskResource) -> None:
        await self.machine.upload_resource(resource)

    async def upload_files(self, files: Sequence[tuple[str, bytes]]) -> None:
        await self.machine.upload_files(files)

    async def download(self, source: str, target: Path) -> None:
        await self.machine.download(source, target)

    async def download_file(self, source: str, target: Path) -> None:
        await self.machine.download_file(source, target)

    async def close(self) -> None:
        await self.machine.close()

    async def reset(self) -> bool:
        return await self.machine.reset()

    async def block_network(self) -> None:
        await self.machine.block_network()


@dataclass(frozen=True)
class _UserProcessMachine(_UserMachine, ProcessMachine):
    machine: ProcessMachine

    async def open_process(self, command: Command) -> ProcessSession:
        return await self.machine.open_process(self._command(command))


def setup_user(spec: MachineSpec) -> str | None:
    """Use the default account for host and package environments and root for images."""
    return None if isinstance(spec.source, HostImage | PackageSpec) else ROOT


def with_user(machine: Machine, user: str | None) -> Machine:
    """Set the default command user when a user is supplied."""
    if user is None:
        return machine
    machine = without_user(machine)
    if isinstance(machine, ProcessMachine):
        return _UserProcessMachine(machine, user)
    return _UserMachine(machine, user)


def without_user(machine: Machine) -> Machine:
    """Return the machine with its factory-provided default user."""
    return machine.machine if isinstance(machine, _UserMachine) else machine
