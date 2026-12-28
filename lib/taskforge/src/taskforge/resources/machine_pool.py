# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bounded leases for Iris machines with resettable workspaces."""

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import override

from shellbox.machine import (
    Backend,
    Command,
    ExitReason,
    Machine,
    MachineSpec,
    MachineTerminated,
    MachineUnavailable,
    Result,
)
from shellbox.process_session import await_cleanup, own_cleanup
from shellbox.task import MachineFactory

logger = logging.getLogger(__name__)

WORKDIR_DIGEST = """
import hashlib, os, stat, sys
from pathlib import Path
root = Path(sys.argv[1])
digest = hashlib.sha256()
for directory, dirs, files in os.walk(root):
    dirs.sort()
    for name in sorted(dirs + files):
        path = Path(directory, name)
        mode = path.lstat().st_mode
        digest.update(os.fsencode(path.relative_to(root)) + b"\\0" + str(mode).encode() + b"\\0")
        if stat.S_ISLNK(mode):
            digest.update(os.fsencode(os.readlink(path)))
        elif stat.S_ISREG(mode):
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
        digest.update(b"\\0")
print(digest.hexdigest())
"""


class _WorkdirFingerprintUnavailable(RuntimeError):
    """The guest completed the fingerprint command without producing a digest."""


async def _workdir_digest(machine: Machine, workdir: str) -> bytes:
    result = await machine.run(Command(("python3", "-c", WORKDIR_DIGEST, workdir), cwd="/"))
    if result.exit_code != 0:
        if result.reason is ExitReason.EXITED and result.exit_code is not None:
            raise _WorkdirFingerprintUnavailable("Cannot fingerprint the reusable workdir")
        raise MachineTerminated("Workdir fingerprint did not complete")
    return result.stdout


@dataclass(frozen=True, slots=True)
class _WarmMachine:
    spec: MachineSpec
    machine: Machine
    baseline: bytes | None


class MachineLease(Machine):
    """A Taskforge machine whose close returns its exclusive lease."""

    def __init__(self, pool: "MachinePool", warm: _WarmMachine) -> None:
        self._pool = pool
        self._warm = warm
        self._closed = False

    def _live(self) -> Machine:
        if self._closed:
            raise MachineTerminated("Machine lease has ended")
        return self._warm.machine

    async def run(self, command: Command) -> Result:
        return await self._live().run(command)

    async def upload(self, source: Path, target: str) -> None:
        await self._live().upload(source, target)

    async def download(self, source: str, target: Path) -> None:
        await self._live().download(source, target)

    async def block_network(self) -> None:
        await self._live().block_network()

    async def reset(self) -> bool:
        return await self._pool.reset(self._warm)

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await await_cleanup(own_cleanup(self._pool.release(self._warm)))


class MachinePool(MachineFactory):
    """Reuse exact machine shapes within a single image group's driver."""

    def __init__(self, factory: MachineFactory, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("Machine pool capacity must be positive")
        self._factory = factory
        self._capacity = capacity
        self._idle: list[_WarmMachine] = []
        self._slots = 0
        self._condition = asyncio.Condition()
        self._closed = False
        self._created = self._reused = self._reset_failures = self._peak = 0

    @property
    @override
    def backend(self) -> Backend:
        return self._factory.backend

    @override
    def matches(self, spec: MachineSpec) -> bool:
        return self._factory.matches(spec)

    @override
    async def create(self, spec: MachineSpec) -> Machine:
        evicted = None
        async with self._condition:
            await self._condition.wait_for(lambda: self._closed or bool(self._idle) or self._slots < self._capacity)
            if self._closed:
                raise MachineTerminated("Machine pool has closed")
            for entry in self._idle:
                if entry.spec == spec:
                    self._idle.remove(entry)
                    self._reused += 1
                    return MachineLease(self, entry)
            if self._idle and self._slots == self._capacity:
                evicted = self._idle.pop(0)
            else:
                self._slots += 1
                self._peak = max(self._peak, self._slots)
        machine = None
        try:
            if evicted is not None:
                await evicted.machine.close()
            machine = await self._factory.create(spec)
            self._created += 1
            baseline = None
            if spec.workdir != "/":
                pristine = None
                try:
                    pristine = await _workdir_digest(machine, spec.workdir)
                    if not await machine.reset() or await _workdir_digest(machine, spec.workdir) != pristine:
                        raise MachineTerminated("Reset changed the pristine workdir")
                except (MachineTerminated, MachineUnavailable, _WorkdirFingerprintUnavailable) as error:
                    self._reset_failures += 1
                    if pristine is None and isinstance(error, _WorkdirFingerprintUnavailable):
                        logger.warning("Using an unpooled machine after fingerprint failure: %s", error)
                    else:
                        logger.warning("Using a fresh machine after baseline check failure: %s", error)
                        await machine.close()
                        machine = await self._factory.create(spec)
                        self._created += 1
                else:
                    baseline = pristine
            return MachineLease(self, _WarmMachine(spec, machine, baseline))
        except BaseException:
            try:
                if machine is not None:
                    await machine.close()
            finally:
                await self._retire()
            raise

    async def _retire(self) -> None:
        async with self._condition:
            self._slots -= 1
            self._condition.notify_all()

    async def reset(self, entry: _WarmMachine) -> bool:
        """Return whether this machine was reset and matches a verified pristine workdir."""
        if entry.baseline is None:
            return False
        try:
            if (
                await entry.machine.reset()
                and await _workdir_digest(entry.machine, entry.spec.workdir) == entry.baseline
            ):
                return True
        except (MachineTerminated, MachineUnavailable, _WorkdirFingerprintUnavailable) as error:
            logger.warning("Discarding machine after reset failure: %s", error)
        self._reset_failures += 1
        return False

    async def release(self, entry: _WarmMachine) -> None:
        returned = False
        try:
            if not self._closed and await self.reset(entry):
                async with self._condition:
                    if not self._closed:
                        self._idle.append(entry)
                        returned = True
                        self._condition.notify_all()
                        return
        finally:
            if not returned:
                try:
                    await entry.machine.close()
                finally:
                    await self._retire()

    async def close(self) -> None:
        async with self._condition:
            self._closed = True
            idle, self._idle = self._idle, []
            self._condition.notify_all()
        async with asyncio.TaskGroup() as group:
            for entry in idle:
                group.create_task(self.release(entry))
        logger.info(
            "MACHINE_POOL created=%d reused=%d reset_failures=%d peak=%d",
            self._created,
            self._reused,
            self._reset_failures,
            self._peak,
        )
