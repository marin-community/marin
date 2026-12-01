# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Retry Daytona API requests that failed in transit."""

import logging
from asyncio import sleep
from collections.abc import Awaitable, Callable

from daytona.v2 import DaytonaError, LimitExceededError, RateLimitError
from rigging.task_errors import RetryDisposition
from rigging.timing import ExponentialBackoff

from shellbox.backends.daytona.errors import daytona_error_identity

logger = logging.getLogger(__name__)

TRANSIENT_RETRIES = 3


def retry_backoff() -> ExponentialBackoff:
    """The wait between repeats of a Daytona request: 0.5 s, doubling to 4 s, with jitter."""
    return ExponentialBackoff(initial=0.5, maximum=4, factor=2, jitter=0.5)


async def retry_transient[T](request: Callable[[], Awaitable[T]]) -> T:
    """Repeat a provider request that failed in transit or was throttled. The request must be safe to run twice.

    A throttled request waits for the provider's retry hint; a full limit is not a throttle and raises at once.
    """
    backoff = retry_backoff()
    for _ in range(TRANSIENT_RETRIES):
        try:
            return await request()
        except DaytonaError as error:
            failure = daytona_error_identity(error, operation="request")
            if isinstance(error, LimitExceededError) or failure.retry_disposition is not RetryDisposition.TRANSIENT:
                raise
            retry_after = error.retry_after_seconds if isinstance(error, RateLimitError) else None
            delay = max(backoff.next_interval(), retry_after or 0)
            logger.warning("Retrying a Daytona request after %s: delay=%.3f", type(error).__name__, delay)
            await sleep(delay)
    return await request()
