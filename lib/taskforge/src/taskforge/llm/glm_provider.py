# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Direct httpx streaming Provider for OpenAI-compatible GLM router endpoints."""

import asyncio
import json
import logging
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Self, override

import httpx

from taskforge.llm.client import RETRYABLE_STATUSES, AttemptFailed, AttemptOutcome, Progress, Provider
from taskforge.llm.transport import (
    API_ROOT,
    EndpointResolver,
    EndpointSource,
    EndpointUnavailable,
    parse_retry_after,
)
from taskforge.models import Completion, FinishReason, ToolCall, Usage

logger = logging.getLogger(__name__)
CONTEXT_OVERFLOW = re.compile(r"context length|maximum model length", re.IGNORECASE)
ERROR_BODY_LIMIT = 2000
POOL_TIMEOUT = 30.0
POOL_RESET_INTERVAL = 30.0
HEALTH_TIMEOUT = 20.0
RERESOLVE_OUTCOMES = frozenset({AttemptOutcome.TRANSPORT_ERROR, AttemptOutcome.ROUTE_MISSING})


def _classify_status(response: httpx.Response) -> AttemptFailed:
    status = response.status_code
    body = response.text[:ERROR_BODY_LIMIT]
    if status == 404 and "route" in body.lower():
        return AttemptFailed(AttemptOutcome.ROUTE_MISSING, body, status)
    if status == 400:
        try:
            err = json.loads(body)["error"]
            code, message = err.get("code"), str(err.get("message", ""))
        except (ValueError, KeyError, TypeError, AttributeError):
            code, message = None, body
        if code == "context_length_exceeded" or CONTEXT_OVERFLOW.search(message):
            return AttemptFailed(AttemptOutcome.CONTEXT_OVERFLOW, body, status)
    if status in RETRYABLE_STATUSES or status >= 500:
        return AttemptFailed(AttemptOutcome.RETRYABLE_STATUS, body, status, parse_retry_after(response))
    return AttemptFailed(AttemptOutcome.REJECTED, body, status)


async def _parse_sse_stream(
    response: httpx.Response, progress: Progress, stall_timeout: float, clock: Callable[[], float], *, started: float
) -> Completion:
    """Parse OpenAI-compatible SSE lines directly into a ``Completion``."""
    last_progress = clock()
    ttft: float | None = None
    content: list[str] = []
    reasoning: list[str] = []
    tool_calls: dict[int, list[str]] = {}
    finish_reason: str | None = None
    usage: Usage | None = None
    saw_chunk = False
    lines = response.aiter_lines().__aiter__()
    while True:
        if (remaining := stall_timeout - (clock() - last_progress)) <= 0.0:
            raise AttemptFailed(AttemptOutcome.STALLED, f"no token for {stall_timeout}s")
        try:
            line = await asyncio.wait_for(anext(lines), timeout=remaining)
        except StopAsyncIteration:
            break
        if not line.startswith("data:"):
            continue
        if (payload := line[5:].strip()) == "[DONE]":
            break
        chunk = json.loads(payload)
        if not isinstance(chunk, dict) or ("error" in chunk and not chunk.get("choices")):
            raise AttemptFailed(AttemptOutcome.STREAM_ERROR, json.dumps(chunk)[:ERROR_BODY_LIMIT])
        saw_chunk = True
        if progress.on_chunk(chunk):
            last_progress = clock()
            ttft = last_progress - started if ttft is None else ttft
        choices = chunk.get("choices")
        if choices is not None and not isinstance(choices, list):
            raise AttemptFailed(AttemptOutcome.STREAM_ERROR, f"malformed choices field: {type(choices).__name__}")
        for choice in choices or ():
            if not isinstance(choice, dict):
                raise AttemptFailed(AttemptOutcome.STREAM_ERROR, f"malformed choice entry: {choice!r}")
            if choice.get("finish_reason") == FinishReason.ABORT:
                raise AttemptFailed(AttemptOutcome.ABORTED, "server aborted the request")
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta")
            if delta is None:
                delta = {}
            elif not isinstance(delta, dict):
                raise AttemptFailed(AttemptOutcome.STREAM_ERROR, f"malformed delta entry: {delta!r}")
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning") or delta.get("reasoning_content") or "")
            raw_tcs = delta.get("tool_calls")
            if raw_tcs is not None and not isinstance(raw_tcs, list):
                raise AttemptFailed(AttemptOutcome.STREAM_ERROR, f"malformed tool_calls field: {raw_tcs!r}")
            for tc in raw_tcs or ():
                if not isinstance(tc, dict):
                    raise AttemptFailed(AttemptOutcome.STREAM_ERROR, f"malformed tool-call entry: {tc!r}")
                idx = tc.get("index")
                if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
                    raise AttemptFailed(AttemptOutcome.STREAM_ERROR, f"invalid tool-call index: {idx!r}")
                entry = tool_calls.setdefault(idx, ["", ""])
                entry[0] = tc.get("id") or entry[0]
                fn = tc.get("function")
                if fn is None:
                    fn = {}
                elif not isinstance(fn, dict):
                    raise AttemptFailed(AttemptOutcome.STREAM_ERROR, f"malformed tool-call function: {fn!r}")
                entry[1] += fn.get("name") or ""
                if arg := fn.get("arguments"):
                    entry.append(arg)
            finish_reason = choice.get("finish_reason") or finish_reason
        if (raw := chunk.get("usage")) is not None:
            if not isinstance(raw, dict):
                raise AttemptFailed(AttemptOutcome.STREAM_ERROR, f"malformed usage entry: {raw!r}")
            comp_details = raw.get("completion_tokens_details")
            prompt_details = raw.get("prompt_tokens_details")
            usage = Usage(
                int(raw.get("prompt_tokens") or 0),
                int(raw.get("completion_tokens") or 0),
                int((comp_details if isinstance(comp_details, dict) else {}).get("reasoning_tokens") or 0),
                int((prompt_details if isinstance(prompt_details, dict) else {}).get("cached_tokens") or 0),
            )
    if not saw_chunk or finish_reason is None or usage is None:
        raise AttemptFailed(AttemptOutcome.INCOMPLETE_STREAM, "stream ended without finish_reason or usage")
    calls = []
    for idx, entry in sorted(tool_calls.items()):
        if not entry[1]:
            raise AttemptFailed(AttemptOutcome.STREAM_ERROR, f"tool-call delta at index {idx} lacked function name")
        calls.append(ToolCall(entry[0], entry[1], "".join(entry[2:])))
    return Completion(
        "".join(content), tuple(calls), FinishReason(finish_reason), usage, "".join(reasoning), ttft=ttft or 0.0
    )


@dataclass(slots=True)
class _PoolLease:
    client: httpx.AsyncClient
    active: int = 0
    retired: bool = False


class GlmProvider(Provider):
    """Direct ``httpx`` streaming transport for the GLM router."""

    def __init__(
        self,
        source: EndpointSource,
        model: str,
        stall_timeout: float,
        max_connections: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._resolver = EndpointResolver(source)
        self._model = model
        self.stall_timeout = stall_timeout
        self._max_connections = max_connections
        self._clock = clock
        self._transport = transport
        self._lease: _PoolLease | None = None
        self._retired: list[_PoolLease] = []
        self._pool_reset_at = -POOL_RESET_INTERVAL

    @property
    @override
    def model(self) -> str:
        return self._model

    def _current_lease(self) -> _PoolLease:
        if self._lease is None:
            limits = httpx.Limits(
                max_connections=self._max_connections,
                max_keepalive_connections=self._max_connections,
                keepalive_expiry=30.0,
            )
            self._lease = _PoolLease(httpx.AsyncClient(limits=limits, transport=self._transport))
        return self._lease

    @property
    def http(self) -> httpx.AsyncClient:
        return self._current_lease().client

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        leases = [*self._retired, *([self._lease] if self._lease is not None else [])]
        self._retired.clear()
        self._lease = None
        for lease in leases:
            await lease.client.aclose()

    async def _release(self, lease: _PoolLease) -> None:
        lease.active -= 1
        if lease.retired and lease.active == 0:
            if lease in self._retired:
                self._retired.remove(lease)
            await lease.client.aclose()

    async def _retire_pool(self) -> None:
        now = self._clock()
        if self._lease is None or now - self._pool_reset_at < POOL_RESET_INTERVAL:
            return
        self._pool_reset_at = now
        logger.warning("GLM read stalled; replacing connection pool")
        lease, self._lease = self._lease, None
        lease.retired = True
        if lease.active == 0:
            await lease.client.aclose()
        else:
            self._retired.append(lease)

    @override
    async def stream(self, body: Mapping[str, Any], progress: Progress) -> Completion:
        timeout = httpx.Timeout(connect=10.0, read=self.stall_timeout, write=30.0, pool=POOL_TIMEOUT)
        payload = {**body, "stream": True, "stream_options": {"include_usage": True}}
        failure: AttemptFailed | None = None
        lease = self._current_lease()
        lease.active += 1
        try:
            endpoint = await self._resolver.resolve()
            headers = {"Authorization": f"Bearer {endpoint.token}"}
            started = self._clock()
            async with lease.client.stream(
                "POST", f"{endpoint.base_url}/chat/completions", json=payload, headers=headers, timeout=timeout
            ) as response:
                if not response.is_success:
                    await asyncio.wait_for(response.aread(), self.stall_timeout)
                    raise _classify_status(response)
                progress.admit()
                return await _parse_sse_stream(response, progress, self.stall_timeout, self._clock, started=started)
        except AttemptFailed as error:
            failure = error
        except EndpointUnavailable as error:
            failure = AttemptFailed(AttemptOutcome.TRANSPORT_ERROR, f"no endpoint: {error}")
            failure.__cause__ = error
        except httpx.PoolTimeout as error:
            failure = AttemptFailed(AttemptOutcome.TRANSPORT_ERROR, f"no free connection in {POOL_TIMEOUT}s")
            failure.__cause__ = error
        except (httpx.ReadTimeout, TimeoutError) as error:
            failure = AttemptFailed(AttemptOutcome.STALLED, f"no token for {self.stall_timeout}s")
            failure.__cause__ = error
        except httpx.TransportError as error:
            failure = AttemptFailed(AttemptOutcome.TRANSPORT_ERROR, f"{type(error).__name__}: {error}")
            failure.__cause__ = error
        except json.JSONDecodeError as error:
            failure = AttemptFailed(AttemptOutcome.STREAM_ERROR, f"malformed SSE data: {error}")
            failure.__cause__ = error
        finally:
            if failure is not None and failure.outcome is AttemptOutcome.STALLED:
                await self._retire_pool()
            await self._release(lease)
        if failure.outcome in RERESOLVE_OUTCOMES:
            self._resolver.invalidate()
        raise failure

    @override
    async def no_workers(self) -> bool:
        """Return True only when ``/health`` returns 200 with integer 0 workers for this pool."""
        lease = self._current_lease()
        lease.active += 1
        try:
            async with asyncio.timeout(HEALTH_TIMEOUT):
                endpoint = await self._resolver.resolve()
                response = await lease.client.get(
                    f"{endpoint.base_url.removesuffix(API_ROOT)}/health",
                    headers={"Authorization": f"Bearer {endpoint.token}"},
                    timeout=HEALTH_TIMEOUT,
                )
        except (EndpointUnavailable, httpx.TransportError, TimeoutError):
            return False
        finally:
            await self._release(lease)
        if response.status_code != 200:
            return False
        try:
            workers = response.json()["workers"][str(endpoint.pool)]
        except (ValueError, KeyError, TypeError):
            return False
        return type(workers) is int and workers == 0
