# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Logs where long-running evaluation attempts are waiting, for a run that stops making progress."""

import asyncio
import logging
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from types import CodeType

logger = logging.getLogger(__name__)

# An agent attempt this old is slow or stuck; each report names every such attempt.
REPORT_AGE = 45 * 60.0
REPORT_INTERVAL = 15 * 60.0
MAX_REPORTED_STACKS = 40


def _await_chain(task: asyncio.Task) -> str:
    """The task's awaited coroutines, outermost first, as ``function:line`` names."""
    frames = []
    awaited = task.get_coro()
    while awaited is not None:
        frame = getattr(awaited, "cr_frame", None) or getattr(awaited, "ag_frame", None)
        if frame is None:
            break
        code: CodeType = frame.f_code
        frames.append(f"{code.co_filename.rsplit('/', 1)[-1]}:{frame.f_lineno} {code.co_name}")
        awaited = getattr(awaited, "cr_await", None) or getattr(awaited, "ag_await", None)
    return " > ".join(frames)


class AttemptWatch:
    """The agent attempts in progress. ``report`` describes the old ones and what the process's tasks await."""

    def __init__(self, age: float = REPORT_AGE):
        self._age = age
        self._started: dict[str, float] = {}

    @contextmanager
    def running(self, attempt: str) -> Iterator[None]:
        self._started[attempt] = time.monotonic()
        try:
            yield
        finally:
            del self._started[attempt]

    def report(self) -> str | None:
        now = time.monotonic()
        old = {name: now - started for name, started in self._started.items() if now - started >= self._age}
        if not old:
            return None
        attempts = ", ".join(f"{name} ({elapsed / 60:.0f} min)" for name, elapsed in sorted(old.items()))
        stacks = Counter(_await_chain(task) for task in asyncio.all_tasks())
        waits = "\n".join(f"  {count}x {chain}" for chain, count in stacks.most_common(MAX_REPORTED_STACKS))
        return f"Attempts in progress for a long time: {attempts}\nTasks wait at:\n{waits}"

    async def log_reports(self, interval: float = REPORT_INTERVAL) -> None:
        while True:
            await asyncio.sleep(interval)
            if (report := self.report()) is not None:
                logger.warning("%s", report)
