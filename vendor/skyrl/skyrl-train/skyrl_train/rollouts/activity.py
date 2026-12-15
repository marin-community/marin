# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sample unfinished responses on the workers, publish one snapshot from the trainer."""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass

from loguru import logger

from skyrl_train.telemetry import TRAINER_ROLE, record_event

# Keep the entire JSON field below Rigging's 4096-byte string limit, including escaping.
MAX_FAMILIES = 24
MAX_ENCODED_NAME = 96
OTHER = "Other"
INTERVAL = 15
DEADLINE = 5


@dataclass(frozen=True)
class Activity:
    count: int
    oldest_ms: int


@dataclass(frozen=True)
class Snapshot:
    families: dict[str, Activity]
    machine_waiting: int
    machine_in_use: int
    machine_free: int | None
    task_waiting: int


class SlotActivity:
    """Count attempts on both sides of a worker semaphore, including during startup."""

    def __init__(self, limit: int | None, clock: Callable[[], float]):
        self._clock = clock
        self._limit = limit
        self._slots = asyncio.Semaphore(limit) if limit is not None else None
        self.waiting = 0
        self.in_use = 0

    @property
    def free(self) -> int | None:
        # A released slot can already belong to a waiter that has yet to resume.
        return None if self._limit is None else max(0, self._limit - self.in_use - self.waiting)

    @asynccontextmanager
    async def hold(self, *, required: bool = True) -> AsyncIterator[float | None]:
        """Yield the admission delay only when this attempt needs a finite permit."""
        slots = self._slots
        if not required or slots is None:
            yield None
            return
        start = self._clock()
        self.waiting += 1
        try:
            await slots.acquire()
        finally:
            self.waiting -= 1
        self.in_use += 1
        try:
            yield self._clock() - start
        finally:
            self.in_use -= 1
            slots.release()


class ResponseActivity:
    """Track the lifetime of one logical response across all its retries on this event loop."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        *,
        machine_limit: int | None = None,
        task_limit: int | None = None,
    ):
        self._clock = clock
        self._active: dict[str, dict[object, float]] = {}
        self.machines = SlotActivity(machine_limit, clock)
        self.tasks = SlotActivity(task_limit, clock)

    @contextmanager
    def response(self, family: str) -> Iterator[None]:
        if not family or len(family) > MAX_ENCODED_NAME or len(json.dumps(family)) > MAX_ENCODED_NAME:
            family = OTHER
        if family not in self._active and len(self._active) >= MAX_FAMILIES:
            family = OTHER
        starts = self._active.setdefault(family, {})
        key = object()
        starts[key] = self._clock()
        try:
            yield
        finally:
            del starts[key]
            if not starts:
                del self._active[family]

    def snapshot(self) -> Snapshot:
        now = self._clock()
        families = {
            family: Activity(len(starts), round(1000 * (now - next(iter(starts.values())))))
            for family, starts in self._active.items()
        }
        return Snapshot(families, self.machines.waiting, self.machines.in_use, self.machines.free, self.tasks.waiting)


def activity_fields(
    training_reports: Sequence[Snapshot | None], *, evaluation_reports: Sequence[Snapshot | None] = ()
) -> dict[str, int | str]:
    """Only a complete pool can report idle or a fleet-wide oldest response."""
    training = [report for report in training_reports if report is not None]
    complete = training + [report for report in evaluation_reports if report is not None]
    workers = len(training_reports) + len(evaluation_reports)
    fields: dict[str, int | str] = {"workers": workers, "reporting": len(complete)}
    if len(complete) != workers:
        return fields
    fields["task_waiting"] = sum(r.task_waiting for r in complete)
    # A separate evaluation pool cannot accept training work.
    free = [r.machine_free for r in training if r.machine_free is not None]
    if free and len(free) == len(training):
        fields["machine_free"] = sum(free)
        fields["machine_in_use"] = sum(r.machine_in_use for r in training)
        fields["machine_waiting"] = sum(r.machine_waiting for r in training)
        fields["machine_queued_workers"] = sum(r.machine_waiting > 0 for r in training)
        fields["machine_max_waiting"] = max(r.machine_waiting for r in training)
    totals: dict[str, Activity] = {}
    for report in complete:
        for family, reading in report.families.items():
            if family not in totals and len(totals) >= MAX_FAMILIES:
                family = OTHER
            previous = totals.get(family, Activity(0, 0))
            totals[family] = Activity(previous.count + reading.count, max(previous.oldest_ms, reading.oldest_ms))
    fields["families"] = json.dumps(
        {name: [value.count, value.oldest_ms] for name, value in totals.items()}, separators=(",", ":")
    )
    return fields


type ActivityReader = Callable[[], Awaitable[Snapshot]]


async def monitor_responses(
    training_readers: Sequence[ActivityReader], *, evaluation_readers: Sequence[ActivityReader] = ()
) -> None:
    """Keep at most one request per worker outstanding. Never publish a late reply as current."""
    readers = [*training_readers, *evaluation_readers]
    split = len(training_readers)

    async def read(reader: ActivityReader, deadline: float) -> Snapshot | None:
        try:
            result = await reader()
        except Exception:
            return None
        return result if time.monotonic() <= deadline else None

    outstanding: dict[int, asyncio.Task[Snapshot | None]] = {}
    try:
        while True:
            deadline = time.monotonic() + DEADLINE
            # Skip a stuck worker until its previous request finishes. A late
            # reply only frees the slot for the next poll.
            current = {
                i: asyncio.create_task(read(reader, deadline))
                for i, reader in enumerate(readers)
                if i not in outstanding or outstanding[i].done()
            }
            outstanding.update(current)
            reports: list[Snapshot | None] = [None] * len(readers)
            if current:
                done, _ = await asyncio.wait(current.values(), timeout=DEADLINE)
                for index, task in current.items():
                    if task in done and not task.cancelled():
                        reports[index] = task.result()
            try:
                fields = activity_fields(reports[:split], evaluation_reports=reports[split:])
                record_event("rollout_response_activity", fields, attributes={"role": TRAINER_ROLE})
            except Exception:
                logger.exception("Could not publish rollout response activity")
            await asyncio.sleep(INTERVAL)
    finally:
        for task in outstanding.values():
            task.cancel()
        await asyncio.gather(*outstanding.values(), return_exceptions=True)
