# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sample unfinished responses on the workers, publish one snapshot from the trainer."""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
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


type Snapshot = dict[str, Activity]


class ResponseActivity:
    """Track the lifetime of one logical response across all its retries on this event loop."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._active: dict[str, dict[object, float]] = {}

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
        return {
            family: Activity(len(starts), round(1000 * (now - next(iter(starts.values())))))
            for family, starts in self._active.items()
        }


def activity_fields(reports: Sequence[Snapshot | None]) -> dict[str, int | str]:
    """Only a complete pool can report idle or a fleet-wide oldest response."""
    reporting = sum(report is not None for report in reports)
    fields: dict[str, int | str] = {"workers": len(reports), "reporting": reporting}
    if reporting != len(reports):
        return fields
    totals: dict[str, Activity] = {}
    for report in reports:
        assert report is not None
        for family, reading in report.items():
            if family not in totals and len(totals) >= MAX_FAMILIES:
                family = OTHER
            previous = totals.get(family, Activity(0, 0))
            totals[family] = Activity(previous.count + reading.count, max(previous.oldest_ms, reading.oldest_ms))
    fields["families"] = json.dumps(
        {name: [value.count, value.oldest_ms] for name, value in totals.items()}, separators=(",", ":")
    )
    return fields


async def monitor_responses(readers: Sequence[Callable[[], Awaitable[Snapshot]]]) -> None:
    """Keep at most one request per worker outstanding. Never publish a late reply as current."""

    async def read(reader: Callable[[], Awaitable[Snapshot]], deadline: float) -> Snapshot | None:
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
                record_event("rollout_response_activity", activity_fields(reports), attributes={"role": TRAINER_ROLE})
            except Exception:
                logger.exception("Could not publish rollout response activity")
            await asyncio.sleep(INTERVAL)
    finally:
        for task in outstanding.values():
            task.cancel()
        await asyncio.gather(*outstanding.values(), return_exceptions=True)
