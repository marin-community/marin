# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A wall-clock availability window around the frozen provider transport."""

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import replace
from typing import override

import httpx

from taskforge.llm.client import Attempt, AttemptOutcome, Completion, ModelUnavailable
from taskforge.llm.policy import LLMPolicy
from taskforge.resources.inference import CompletionBackend

WAITING_REQUESTS = re.compile(r"^vllm:num_requests_waiting(?:\{[^\n]*\})?\s+(\S+)", re.MULTILINE)


class ModelAdmission:
    """Per-driver stream budget and cached scheduler depth shared by roles of one model."""

    def __init__(self, slots: int, metrics: str) -> None:
        self.slots = asyncio.Semaphore(slots)
        self.metrics = metrics
        self._lock = asyncio.Lock()
        self._next_check = 0.0
        self._blocked = ""

    async def check(self, read_metrics: Callable[[str], Awaitable[str]], now: float) -> None:
        if not self.metrics:
            return
        async with self._lock:
            if now >= self._next_check:
                try:
                    metrics = await read_metrics(self.metrics)
                    waiting = tuple(float(value) for value in WAITING_REQUESTS.findall(metrics))
                except (httpx.HTTPError, ValueError) as error:
                    self._blocked = f"scheduler metric read failed: {type(error).__name__}"
                else:
                    self._blocked = (
                        "scheduler metric missing"
                        if not waiting
                        else "vLLM has waiting requests" if any(value > 0 for value in waiting) else ""
                    )
                self._next_check = now + 2.0
            if self._blocked:
                attempt = Attempt(0, AttemptOutcome.BACKPRESSURE, 0, now, 0.0, None, self._blocked, ())
                raise ModelUnavailable(self._blocked, (attempt,))


class WaitingBackend(CompletionBackend):
    def __init__(
        self,
        client: CompletionBackend,
        unavailable_wait: float,
        initial: float,
        maximum: float,
        factor: float,
        *,
        admission: ModelAdmission | None = None,
        read_metrics: Callable[[str], Awaitable[str]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if unavailable_wait <= 0 or initial <= 0 or maximum <= 0 or factor < 1:
            raise ValueError("Provider availability window and backoff must be positive; factor must be at least 1")
        self.client, self.unavailable_wait = client, unavailable_wait
        self.initial, self.maximum, self.factor = initial, maximum, factor
        self.clock, self.sleep = clock, sleep
        self.admission, self.read_metrics = admission, read_metrics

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
        delay = min(self.initial, self.maximum)
        attempts: list[Attempt] = []
        while (remaining := deadline - self.clock()) > 0:
            try:
                # The deadline bounds unavailable retries, not a healthy streaming response.
                async with self.admission.slots if self.admission is not None else nullcontext():
                    if self.admission is not None:
                        assert self.read_metrics is not None
                        await self.admission.check(self.read_metrics, self.clock())
                    result = await self.client.complete(messages, policy, request_fields)
            except ModelUnavailable as error:
                attempts.extend(error.attempts)
                remaining = deadline - self.clock()
                if remaining <= 0:
                    raise ModelUnavailable(f"GLM unavailable for {self.unavailable_wait}s", attempts) from error
                wait = min(delay, remaining)
                logging.warning("GLM unavailable; %.1fs left in availability window, retrying in %.1fs", remaining, wait)
                await self.sleep(wait)
                delay = min(delay * self.factor, self.maximum)
            else:
                return replace(result, attempts=(*attempts, *result.attempts), wall_time=self.clock() - started)
        raise ModelUnavailable(f"GLM unavailable for {self.unavailable_wait}s", attempts)
