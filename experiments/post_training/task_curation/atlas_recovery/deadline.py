# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Absolute wall-clock cutoff for bounded foreground experiment roots."""

import signal
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime


def _expired(signum: int, frame: object) -> None:
    raise TimeoutError("the experiment's absolute deadline expired")


@contextmanager
def absolute_deadline(deadline: datetime) -> Iterator[None]:
    """Interrupt blocking work at the persisted deadline, including on root retry."""
    remaining = (deadline - datetime.now(UTC)).total_seconds()
    if remaining <= 0:
        raise TimeoutError("the experiment's absolute deadline expired")
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    if previous_timer[0] != 0:
        raise ValueError("the root cannot replace an existing wall-clock timer")
    signal.signal(signal.SIGALRM, _expired)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
