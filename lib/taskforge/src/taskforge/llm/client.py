# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Model client owning retries, availability backoff, and sustained-generation time limits."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Protocol

from taskforge.llm.policy import LLMPolicy, RetryPolicy, WireMessage
from taskforge.llm.transport import AvailabilityRetrier
from taskforge.models import Completion, FinishReason

logger = logging.getLogger(__name__)
RETRYABLE_STATUSES = frozenset({408, 429})
TOKEN_LIMIT_FIELDS = ("max_tokens", "max_completion_tokens")
CONFIRMATION_INTERVAL = 1.0


class AttemptOutcome(StrEnum):
    COMPLETED = "completed"
    RETRYABLE_STATUS = "retryable_status"
    ROUTE_MISSING = "route_missing"
    CONTEXT_OVERFLOW = "context_overflow"
    TRANSPORT_ERROR = "transport_error"
    STALLED = "stalled"
    INCOMPLETE_STREAM = "incomplete_stream"
    STREAM_ERROR = "stream_error"
    ABORTED = "aborted"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class Attempt:
    outcome: AttemptOutcome
    http_status: int | None
    duration: float
    detail: str


class AttemptFailed(Exception):
    def __init__(
        self, outcome: AttemptOutcome, detail: str, http_status: int | None = None, retry_after: float = 0.0
    ) -> None:
        super().__init__(f"{outcome}: {detail}")
        self.outcome = outcome
        self.detail = detail
        self.http_status = http_status
        self.retry_after = retry_after


class ModelRequestRejected(Exception):
    """Non-retryable client error (e.g. 401/403/422 or unrecognized 400)."""

    def __init__(self, status: int, body: str, attempts: Sequence[Attempt]) -> None:
        super().__init__(f"model server rejected request with HTTP {status}: {body}")
        self.status = status
        self.body = body
        self.attempts = tuple(attempts)


class ModelUnavailable(Exception):
    """Provider remained unavailable across the retry policy's availability window."""

    def __init__(self, message: str, attempts: Sequence[Attempt]) -> None:
        super().__init__(message)
        self.attempts = tuple(attempts)


class ModelContextExceeded(Exception):
    """Model server rejected the prompt because it exceeded the context window."""

    def __init__(self, body: str, attempts: Sequence[Attempt]) -> None:
        super().__init__(f"model prompt exceeded context window: {body}")
        self.body = body
        self.attempts = tuple(attempts)


class GenerationTimedOut(Exception):
    """Model sustained active generation past ``RetryPolicy.time_limit`` without finishing."""


class _BoundReached(Exception):
    pass


def progressed(chunk: Mapping[str, Any]) -> bool:
    """Return True if a parsed SSE chunk carries nonempty content, reasoning, or tool-call text."""
    choices = chunk.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, Mapping):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, Mapping):
            continue
        if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
            return True
        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list) and any(
            isinstance(c, Mapping)
            and isinstance(fn := c.get("function"), Mapping)
            and (fn.get("name") or fn.get("arguments"))
            for c in tool_calls
        ):
            return True
    return False


class Progress:
    """Track admission, generated-token progress, and confirmed ``time_limit`` cutoff."""

    def __init__(self, clock: Callable[[], float], time_limit: float | None) -> None:
        self._clock = clock
        self._time_limit = time_limit
        self.admitted: float | None = None
        self.first_token: float | None = None
        self._past_bound: float | None = None

    def admit(self) -> None:
        if self.admitted is None:
            self.admitted = self._clock()

    def on_chunk(self, chunk: Mapping[str, Any]) -> bool:
        self.admit()
        if not progressed(chunk):
            return False
        now = self._clock()
        if self.first_token is None:
            self.first_token = now
        if self._time_limit is None or now - self.first_token < self._time_limit:
            return True
        choices = chunk.get("choices")
        if isinstance(choices, list) and any(isinstance(c, Mapping) and c.get("finish_reason") for c in choices):
            return True
        if self._past_bound is None:
            self._past_bound = now
        elif now - self._past_bound >= CONFIRMATION_INTERVAL:
            raise _BoundReached
        return True


class Provider(Protocol):
    @property
    def model(self) -> str: ...
    async def stream(self, body: Mapping[str, Any], progress: Progress) -> Completion: ...
    async def no_workers(self) -> bool:
        return False


def format_retries(attempts: Sequence[Attempt]) -> tuple[str, ...]:
    """Summarize failed attempts as compact telemetry tokens without leaking response bodies."""
    return tuple(f"{a.outcome}:{a.http_status}" for a in attempts if a.outcome is not AttemptOutcome.COMPLETED)


def _request_body(
    model: str, messages: Sequence[WireMessage], policy: LLMPolicy, request_fields: Mapping[str, object]
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        **policy.sampling_params(),
        "chat_template_kwargs": policy.template_kwargs(),
        **request_fields,
    }
    if policy.max_tokens is None:
        for key in TOKEN_LIMIT_FIELDS:
            body.pop(key, None)
    else:
        body.setdefault("max_tokens", policy.max_tokens)
        for key in TOKEN_LIMIT_FIELDS:
            if key in body:
                body[key] = min(int(body[key]), policy.max_tokens)
    return body


class ModelClient:
    """Single owner of retries, availability backoff, and sustained-generation time limits."""

    def __init__(
        self,
        provider: Provider,
        retry: RetryPolicy,
        *,
        role: str,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.provider = provider
        self.retry = retry
        self.role = role
        self._clock = clock
        self._retrier = AvailabilityRetrier(
            retry.unavailable_wait, retry.backoff_initial, retry.backoff_maximum, retry.backoff_factor, clock, sleep
        )

    @property
    def model(self) -> str:
        return self.provider.model

    async def complete(
        self,
        messages: Sequence[WireMessage],
        policy: LLMPolicy,
        request_fields: Mapping[str, object] | None = None,
    ) -> Completion:
        """Stream one completion, retrying outages within the availability window."""
        body = _request_body(self.model, messages, policy, request_fields or {})
        limit = min((body[key] for key in TOKEN_LIMIT_FIELDS if key in body), default=None)
        label = f"MODEL role={self.role} model={self.model}"
        window = self._retrier.start()
        attempts: list[Attempt] = []
        while True:
            progress = Progress(self._clock, self.retry.time_limit)
            started = self._clock()
            try:
                result = await self.provider.stream(body, progress)
            except _BoundReached as reached:
                raise GenerationTimedOut(
                    f"{label} generated for {self.retry.time_limit}s without finishing"
                ) from reached
            except AttemptFailed as failure:
                if failure.outcome is AttemptOutcome.CONTEXT_OVERFLOW:
                    raise ModelContextExceeded(failure.detail, attempts) from failure
                attempts.append(Attempt(failure.outcome, failure.http_status, self._clock() - started, failure.detail))
                if failure.outcome is AttemptOutcome.REJECTED:
                    assert failure.http_status is not None
                    raise ModelRequestRejected(failure.http_status, failure.detail, attempts) from failure
                if progress.first_token is not None and failure.outcome is not AttemptOutcome.STALLED:
                    window.renew()
                admitted = progress.admitted is not None
                detail = str(failure)[:300]

                def _log_wait(rem: float, wait: float, *, _admitted: bool = admitted, _detail: str = detail) -> None:
                    logger.warning(
                        "%s unavailable (admitted=%s); %.1fs left, retry in %.1fs: %s",
                        label,
                        _admitted,
                        rem,
                        wait,
                        _detail,
                    )

                if not await window.wait(
                    retry_after=failure.retry_after, is_unavailable=self.provider.no_workers, on_wait=_log_wait
                ):
                    msg = f"{label} unavailable for {self.retry.unavailable_wait}s"
                    raise ModelUnavailable(msg, attempts) from failure
                continue
            finish = FinishReason(result.finish_reason)
            if limit is not None and finish is FinishReason.TOOL_CALLS and result.usage.completion_tokens >= limit:
                finish = FinishReason.LENGTH
            return replace(
                result, finish_reason=finish, retries=format_retries(attempts), wall_time=self._clock() - window.started
            )
