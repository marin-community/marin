# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bounded transient effect retries and best-effort resource cleanup."""

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable

from rigging.timing import ExponentialBackoff
from rolloutengine.cleanup import finish_cleanup

from taskforge.effects.events import Event, Note, Retrying
from taskforge.effects.issues import Restart, Transient, describe_exception

logger = logging.getLogger(__name__)

type Notify = Callable[[Event[None]], object]
MAX_ATTEMPTS = 3


async def retry_effect[T](
    event: Event[T],
    operation: Callable[[], Awaitable[T]],
    notify: Notify,
    *,
    max_attempts: int = MAX_ATTEMPTS,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Retry ``operation`` on ``Transient`` errors with exponential backoff."""
    backoff = ExponentialBackoff(initial=1.0, maximum=60.0, factor=2.0, jitter=0.0)
    attempt = 1
    while True:
        try:
            return await operation()
        except Transient as error:
            if attempt == max_attempts:
                raise Restart(f"{type(event).__name__} exhausted its retry budget: {error}") from error
            notify(Retrying(event, attempt, str(error)))
            await sleep(backoff.next_interval())
            attempt += 1


def has_cause(error: BaseException, kind: type[BaseException]) -> bool:
    """Return whether ``error`` or any chained ``__cause__`` is an instance of ``kind``."""
    seen: set[int] = set()
    cause: BaseException | None = error
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, kind):
            return True
        cause = cause.__cause__
    return False


async def close_resource(
    action: Callable[[], Awaitable[None]],
    notify: Notify,
    *,
    timeout: float | None = None,
) -> None:
    """Run cleanup within ``timeout`` and warn on failure without masking primary errors."""

    async def _run() -> None:
        await action()

    try:
        if timeout is not None:
            await finish_cleanup(_run, timeout=timeout)
        else:
            await action()
    except Exception as error:
        message = f"Cleanup failed: {describe_exception(error)}"
        logger.warning(message, exc_info=error)
        recorded = notify(Note(message))
        if inspect.isawaitable(recorded):
            await recorded
