# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared endpoint resolution and availability-window retry mechanics for GLM and Clef."""

import asyncio
import contextvars
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Protocol

import httpx
from connectrpc.errors import ConnectError
from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from iris.rpc.errors import is_retryable_error
from rigging.timing import ExponentialBackoff

logger = logging.getLogger(__name__)
API_ROOT = "/v1"
RESOLVE_TIMEOUT = 30.0


class Pool(StrEnum):
    HIGH = "high"
    BULK = "bulk"


@dataclass(frozen=True, slots=True)
class GlmEndpoint:
    base_url: str
    token: str = field(repr=False)
    pool: Pool

    def __post_init__(self) -> None:
        if not self.base_url.endswith(API_ROOT):
            raise ValueError(f"base_url must end in {API_ROOT}: {self.base_url}")


class EndpointUnavailable(Exception):
    """Raised when an endpoint source cannot currently resolve a live target."""


class EndpointSource(Protocol):
    def current(self) -> GlmEndpoint: ...


@dataclass(frozen=True, slots=True)
class FixedEndpoint:
    endpoint: GlmEndpoint

    def current(self) -> GlmEndpoint:
        return self.endpoint


@dataclass(frozen=True, slots=True)
class RelayEndpoint:
    """Resolve an Iris relay job endpoint registered for ``model``."""

    job: str
    token: str = field(repr=False)
    pool: Pool
    model: str

    def current(self) -> GlmEndpoint:
        client = iris_ctx().client
        if client is None:
            raise EndpointUnavailable("Iris client is unavailable inside the task")
        try:
            endpoints = client.resolver_for_job(JobName.from_string(self.job)).resolve(self.model).endpoints
        except ConnectError as error:
            if not is_retryable_error(error):
                raise
            raise EndpointUnavailable(f"Iris endpoint lookup failed: {error}") from error
        if not endpoints:
            raise EndpointUnavailable(f"GLM relay {self.job} has no registered endpoint for {self.model}")
        url = endpoints[0].url.rstrip("/")
        return GlmEndpoint(url if url.endswith(API_ROOT) else f"{url}{API_ROOT}", self.token, self.pool)


@dataclass(frozen=True, slots=True)
class PooledEndpoint:
    source: EndpointSource
    pool: Pool

    def current(self) -> GlmEndpoint:
        return replace(self.source.current(), pool=self.pool)


def endpoint_source(base_url: str | None, relay_job: str | None, token: str, model: str, pool: str) -> EndpointSource:
    if bool(base_url) == bool(relay_job):
        raise ValueError("Pass exactly one of --glm-base-url and --glm-relay-job")
    if relay_job:
        return RelayEndpoint(relay_job, token, Pool(pool), model)
    assert base_url is not None
    return FixedEndpoint(GlmEndpoint(base_url, token, Pool(pool)))


def parse_retry_after(response: httpx.Response) -> float:
    """Parse a numeric ``Retry-After`` header in seconds, or return 0.0."""
    value = response.headers.get("retry-after", "").strip()
    return float(value) if value.replace(".", "", 1).isdigit() else 0.0


class EndpointResolver:
    """Lazy, single-flight, off-loop endpoint cache with explicit invalidation."""

    def __init__(self, source: EndpointSource, resolve_timeout: float = RESOLVE_TIMEOUT) -> None:
        self._source = source
        self._resolve_timeout = resolve_timeout
        self._endpoint: GlmEndpoint | None = None
        self._stale = True
        self._lookup: asyncio.Future[GlmEndpoint] | None = None

    def invalidate(self) -> None:
        self._stale = True

    async def resolve(self) -> GlmEndpoint:
        if not self._stale and self._endpoint is not None:
            return self._endpoint
        loop = asyncio.get_running_loop()
        if self._lookup is None or self._lookup.get_loop() is not loop:
            ctx = contextvars.copy_context()
            self._lookup = loop.run_in_executor(None, ctx.run, self._source.current)
        lookup = self._lookup
        try:
            endpoint = await asyncio.wait_for(asyncio.shield(lookup), self._resolve_timeout)
        except TimeoutError as error:
            raise EndpointUnavailable(f"no endpoint within {self._resolve_timeout}s") from error
        finally:
            if lookup.done() and self._lookup is lookup:
                self._lookup = None
        if self._endpoint is not None and endpoint != self._endpoint:
            logger.warning("Endpoint moved from %s to %s", self._endpoint.base_url, endpoint.base_url)
        self._endpoint = endpoint
        self._stale = False
        return endpoint


@dataclass(slots=True)
class AvailabilityWindow:
    """Per-call availability deadline and backoff state with optional one-time renewal."""

    retrier: "AvailabilityRetrier"
    backoff: ExponentialBackoff
    started: float
    deadline: float
    renewable: bool = True

    def remaining(self) -> float:
        return self.deadline - self.retrier.clock()

    def renew(self) -> bool:
        if not self.renewable:
            return False
        self.renewable = False
        self.deadline = self.retrier.clock() + self.retrier.unavailable_wait
        self.backoff.reset()
        return True

    async def wait(
        self,
        retry_after: float = 0.0,
        *,
        is_unavailable: Callable[[], Awaitable[bool]] | None = None,
        on_wait: Callable[[float, float], None] | None = None,
    ) -> bool:
        """Back off and optionally poll readiness; returns False once the window expires."""
        delay = max(self.backoff.next_interval(), retry_after)
        waited = False
        while (remaining := self.remaining()) > 0:
            if waited:
                if is_unavailable is None:
                    return True
                try:
                    empty = await asyncio.wait_for(is_unavailable(), remaining)
                except TimeoutError:
                    empty = False
                if self.remaining() <= 0:
                    return False
                if not empty:
                    return True
                delay = self.backoff.next_interval()
            wait_seconds = min(delay, remaining)
            if on_wait is not None:
                on_wait(remaining, wait_seconds)
            await self.retrier.sleep(wait_seconds)
            waited = True
        return False


@dataclass(frozen=True, slots=True)
class AvailabilityRetrier:
    """Reusable availability-window retrier built on ``rigging.timing.ExponentialBackoff``."""

    unavailable_wait: float
    backoff_initial: float
    backoff_maximum: float
    backoff_factor: float = 2.0
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep

    def start(self) -> AvailabilityWindow:
        now = self.clock()
        backoff = ExponentialBackoff(self.backoff_initial, self.backoff_maximum, self.backoff_factor, jitter=0.0)
        return AvailabilityWindow(self, backoff, now, now + self.unavailable_wait)
