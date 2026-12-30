# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Daytona requests that fail in transit, and their retry."""

import logging
from asyncio import sleep, timeout
from collections.abc import Awaitable, Callable

from daytona import DaytonaError
from rigging.task_errors import RetryDisposition
from rigging.timing import ExponentialBackoff

from shellbox.backends.daytona.errors import daytona_error_identity

logger = logging.getLogger(__name__)

TRANSIENT_RETRIES = 3


async def retry_transient[T](
    request: Callable[[], Awaitable[T]],
    *,
    retries: float = TRANSIENT_RETRIES,
    attempt_timeout: float | None = None,
) -> T:
    """Repeat a provider request that failed in transit up to ``retries`` times, or with ``math.inf`` until the
    caller cancels it. When ``attempt_timeout`` is set, each attempt is also bounded and retried on per-attempt
    ``TimeoutError``. The request must be safe to run twice."""
    backoff = ExponentialBackoff(initial=0.5, maximum=4, factor=2, jitter=0.5)
    attempt = 0
    while True:
        try:
            if attempt_timeout is None:
                return await request()
            async with timeout(attempt_timeout):
                return await request()
        except TimeoutError:
            if attempt_timeout is None or attempt >= retries:
                raise
            attempt += 1
            delay = backoff.next_interval()
            logger.warning("Retrying a Daytona request after per-attempt timeout: delay=%.3f", delay)
            await sleep(delay)
        except DaytonaError as error:
            failure = daytona_error_identity(error, operation="request")
            if attempt >= retries or failure.retry_disposition is not RetryDisposition.TRANSIENT:
                raise
            attempt += 1
            delay = backoff.next_interval()
            logger.warning("Retrying a Daytona request after %s: delay=%.3f", type(error).__name__, delay)
            await sleep(delay)
