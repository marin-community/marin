# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A wall-clock availability window around the frozen provider transport."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from typing import override

from rigging.timing import ExponentialBackoff

from taskforge.llm.client import Attempt, Completion, ModelUnavailable
from taskforge.llm.policy import LLMPolicy
from taskforge.resources.inference import CompletionBackend

logger = logging.getLogger(__name__)


class WaitingBackend(CompletionBackend):
    def __init__(
        self,
        client: CompletionBackend,
        unavailable_wait: float,
        initial: float,
        maximum: float,
        factor: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if unavailable_wait <= 0 or initial <= 0 or maximum <= 0 or factor < 1:
            raise ValueError("Provider availability window and backoff must be positive; factor must be at least 1")
        self.client = client
        self.unavailable_wait = unavailable_wait
        self.initial = initial
        self.maximum = maximum
        self.factor = factor
        self.clock = clock
        self.sleep = sleep

    @property
    @override
    def model(self) -> str:
        return self.client.model

    @override
    async def complete(
        self,
        messages: Sequence[dict[str, object]],
        policy: LLMPolicy,
        request_fields: Mapping[str, object] | None = None,
    ) -> Completion:
        started = self.clock()
        deadline = started + self.unavailable_wait
        backoff = ExponentialBackoff(
            initial=min(self.initial, self.maximum),
            maximum=self.maximum,
            factor=self.factor,
            jitter=0.0,
        )
        attempts: list[Attempt] = []
        while (remaining := deadline - self.clock()) > 0:
            try:
                result = await self.client.complete(messages, policy, request_fields)
            except ModelUnavailable as error:
                attempts.extend(error.attempts)
                remaining = deadline - self.clock()
                if remaining <= 0:
                    raise ModelUnavailable(f"GLM unavailable for {self.unavailable_wait}s", attempts) from error
                wait = min(backoff.next_interval(), remaining)
                logger.warning("GLM unavailable; %.1fs left in availability window, retrying in %.1fs", remaining, wait)
                await self.sleep(wait)
            else:
                return replace(result, attempts=(*attempts, *result.attempts), wall_time=self.clock() - started)
        raise ModelUnavailable(f"GLM unavailable for {self.unavailable_wait}s", attempts)
