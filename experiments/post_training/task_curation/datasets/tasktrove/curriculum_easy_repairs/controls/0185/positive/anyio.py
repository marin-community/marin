# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TaskInfo:
    id: int
    name: str | None = field(compare=False)
    parent_id: int | None = field(compare=False, repr=False)


async def get_current_task():
    t = asyncio.current_task()
    return TaskInfo(id(t), t.get_name(), None)


async def get_running_tasks():
    return [TaskInfo(id(t), t.get_name(), None) for t in asyncio.all_tasks()]


waiters = set()


class Event(asyncio.Event):
    async def wait(self):
        t = asyncio.current_task()
        waiters.add(t)
        try:
            return await super().wait()
        finally:
            waiters.discard(t)


def create_event():
    return Event()


async def wait_all_tasks_blocked():
    while sum(t.get_loop() is asyncio.get_running_loop() for t in waiters) < 2:
        await asyncio.sleep(0)


class Group(asyncio.TaskGroup):
    async def spawn(self, fn, *args):
        return self.create_task(fn(*args))


def create_task_group():
    return Group()
