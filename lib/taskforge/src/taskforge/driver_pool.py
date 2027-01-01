# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Workpiece workers shared fairly across active driver cohorts."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager


class _Cohort:
    def __init__(self, inputs: Iterator[str], execute: Callable[[str], Awaitable[None]]) -> None:
        self.inputs = inputs
        self.execute = execute
        self.done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.active = 0
        self.exhausted = False

    def finish(self) -> None:
        if self.exhausted and not self.active and not self.done.done():
            self.done.set_result(None)


class WorkpiecePool:
    """Run one workpiece at a time per permit and take cohort inputs round-robin."""

    def __init__(self, slots: int) -> None:
        if slots < 1:
            raise ValueError("The workpiece pool needs at least one slot")
        self.slots = slots
        self.peak = 0
        self._active = 0
        self._cohorts: asyncio.Queue[_Cohort] = asyncio.Queue()

    async def run(self, inputs: Iterator[str], execute: Callable[[str], Awaitable[None]]) -> None:
        cohort = _Cohort(inputs, execute)
        self._cohorts.put_nowait(cohort)
        await cohort.done

    async def _worker(self) -> None:
        while True:
            cohort = await self._cohorts.get()
            if cohort.done.done():
                continue
            path = next(cohort.inputs, None)
            if path is None:
                cohort.exhausted = True
                cohort.finish()
                continue
            cohort.active += 1
            self._active += 1
            self.peak = max(self.peak, self._active)
            self._cohorts.put_nowait(cohort)
            try:
                await cohort.execute(path)
            finally:
                cohort.active -= 1
                self._active -= 1
                cohort.finish()

    @asynccontextmanager
    async def running(self) -> AsyncIterator["WorkpiecePool"]:
        async with asyncio.TaskGroup() as group:
            workers = tuple(group.create_task(self._worker()) for _ in range(self.slots))
            try:
                yield self
            finally:
                for worker in workers:
                    worker.cancel()
