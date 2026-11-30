# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for GlmProvider SSE parsing, HTTP status handling, stall/pool reset, and endpoint resolution."""

import asyncio
import json
import threading
from collections import deque
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
import pytest

from taskforge.llm.client import ModelClient, ModelContextExceeded, ModelRequestRejected
from taskforge.llm.glm_provider import GlmProvider
from taskforge.llm.policy import LLMPolicy, RetryPolicy, WireMessage
from taskforge.llm.transport import EndpointResolver, EndpointUnavailable, FixedEndpoint, GlmEndpoint, Pool
from taskforge.models import Completion, FinishReason, ToolCall
from taskforge.test_support import VirtualClock

MESSAGES: list[WireMessage] = [{"role": "user", "content": "hi"}]
FAST_RETRY = RetryPolicy(60.0, 1.0, 4.0, 2.0)


def _sse(chunks: Sequence[Mapping[str, Any] | str], *, done: bool = True) -> bytes:
    body = "".join(f"data: {c if isinstance(c, str) else json.dumps(c)}\n\n" for c in chunks)
    return (body + ("data: [DONE]\n\n" if done else "")).encode()


def _chunks(
    *,
    content: str = "",
    reasoning: str = "",
    reasoning_key: str = "reasoning",
    tool_calls: Sequence[Mapping[str, Any]] = (),
    finish: str | None = "stop",
    completion_tokens: int = 7,
) -> list[dict[str, Any]]:
    deltas: list[dict[str, Any]] = [{"role": "assistant", "content": ""}]
    for key, text in ((reasoning_key, reasoning), ("content", content)):
        if text:
            mid = max(1, len(text) // 2)
            deltas.extend([{key: text[:mid]}, {key: text[mid:]}])
    deltas.extend({"tool_calls": [tc]} for tc in tool_calls)
    events: list[dict[str, Any]] = [{"choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
    events[-1]["choices"][0]["finish_reason"] = finish
    if finish is not None:
        events.append(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": completion_tokens,
                    "completion_tokens_details": {"reasoning_tokens": 1},
                    "prompt_tokens_details": {"cached_tokens": 2},
                },
            }
        )
    return events


class _TimedStream(httpx.AsyncByteStream):
    def __init__(self, frames: Sequence[tuple[float, bytes]], clock: VirtualClock) -> None:
        self._frames = frames
        self._clock = clock

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for delay, data in self._frames:
            self._clock.now += delay
            await asyncio.sleep(0)
            yield data


class _Router:
    def __init__(self, clock: VirtualClock) -> None:
        self.clock = clock
        self.responses: deque[httpx.Response] = deque()
        self.health: deque[httpx.Response] = deque()
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.health_polls = 0

    def transport(self) -> httpx.MockTransport:
        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                self.health_polls += 1
                return (
                    self.health.popleft()
                    if len(self.health) > 1
                    else (self.health[0] if self.health else httpx.Response(200, json={"workers": {"high": 1}}))
                )
            self.requests.append((str(request.url), json.loads(request.content)))
            return self.responses.popleft()

        return httpx.MockTransport(handle)


@dataclass
class _MovingSource:
    endpoints: list[GlmEndpoint | None]
    calls: int = 0

    def current(self) -> GlmEndpoint:
        self.calls += 1
        ep = self.endpoints[min(self.calls, len(self.endpoints)) - 1]
        if ep is None:
            raise EndpointUnavailable("relay not registered")
        return ep


async def _run(
    router: _Router,
    *,
    policy: LLMPolicy = LLMPolicy(),
    request_fields: dict[str, object] | None = None,
    source: _MovingSource | FixedEndpoint | None = None,
) -> Completion:
    ep = source or FixedEndpoint(GlmEndpoint("http://glm.local/v1", "secret", Pool.HIGH))
    async with GlmProvider(ep, "glm-5.3", 10.0, 8, clock=router.clock, transport=router.transport()) as provider:
        client = ModelClient(provider, FAST_RETRY, role="test", clock=router.clock, sleep=router.clock.sleep)
        return await client.complete(MESSAGES, policy, request_fields)


@pytest.mark.parametrize("reasoning_key", ["reasoning", "reasoning_content"])
async def test_sse_assembly_and_request_body_fields(reasoning_key: str) -> None:
    router = _Router(VirtualClock())
    chunks = _chunks(content="Hello world", reasoning="step by step", reasoning_key=reasoning_key)
    router.responses.append(httpx.Response(200, content=b": keep-alive\n\n" + _sse(chunks)))
    result = await _run(router, request_fields={"tools": [{"type": "function"}], "max_tokens": 999})
    assert (result.content, result.reasoning, result.finish_reason) == ("Hello world", "step by step", FinishReason.STOP)
    assert result.usage.prompt_tokens == 12 and result.usage.completion_tokens == 7
    assert result.usage.reasoning_tokens == 1 and result.usage.cached_tokens == 2
    _, req = router.requests[0]
    assert (req["stream"], req["stream_options"]) == (True, {"include_usage": True})
    assert "max_tokens" not in req and "max_completion_tokens" not in req


async def test_tool_call_deltas_join_including_out_of_order_indices() -> None:
    router = _Router(VirtualClock())
    deltas: list[dict[str, Any]] = [
        {"index": 1, "id": "call-1", "function": {"name": "read", "arguments": '{"path":'}},
        {"index": 0, "id": "call-0", "function": {"name": "shell", "arguments": '{"cmd": "ls"}'}},
        {"index": 1, "function": {"arguments": ' "a.py"}'}},
    ]
    body = _sse(_chunks(tool_calls=deltas, finish="tool_calls", completion_tokens=64))
    router.responses.append(httpx.Response(200, content=body))
    result = await _run(router, policy=LLMPolicy(max_tokens=64))
    assert result.tool_calls == (
        ToolCall("call-0", "shell", '{"cmd": "ls"}'),
        ToolCall("call-1", "read", '{"path": "a.py"}'),
    )
    assert result.finish_reason is FinishReason.LENGTH and router.requests[0][1]["max_tokens"] == 64


@pytest.mark.parametrize(
    "bad_body",
    [
        _sse(_chunks(content="partial", finish="abort")),
        _sse(["{not json"]),
        _sse([{"choices": [None]}]),
        _sse([{"choices": [{"index": 0, "delta": {"tool_calls": [None]}}]}]),
        _sse([{"error": {"message": "engine died", "code": 500}}]),
        _sse(_chunks(tool_calls=[{"index": 1, "function": {"arguments": "x"}}], finish="tool_calls")),
        _sse(_chunks(content="cut", finish=None), done=False),
    ],
    ids=[
        "abort",
        "malformed-json",
        "null-choice",
        "null-tool-call",
        "error-event",
        "orphan-tool-delta",
        "incomplete-stream",
    ],
)
async def test_bad_or_aborted_streams_retry_and_recover(bad_body: bytes) -> None:
    router = _Router(VirtualClock())
    ok = httpx.Response(200, content=_sse(_chunks(content="ok")))
    router.responses.extend([httpx.Response(200, content=bad_body), ok])
    result = await _run(router)
    assert result.content == "ok" and len(result.retries) == 1


@pytest.mark.parametrize("reason", ["context_exceeded", "unknown_wire_reason"])
async def test_invalid_or_internal_finish_reason_raises_value_error(reason: str) -> None:
    router = _Router(VirtualClock())
    router.responses.append(httpx.Response(200, content=_sse(_chunks(content="x", finish=reason))))
    with pytest.raises(ValueError, match=f"'{reason}' is not a valid FinishReason"):
        await _run(router)
    assert len(router.requests) == 1


async def test_retryable_statuses_respect_retry_after_and_rejections_do_not_retry() -> None:
    clock = VirtualClock()
    router = _Router(clock)
    router.responses.extend(
        [
            httpx.Response(429, text="slow", headers={"Retry-After": "7.5"}),
            httpx.Response(503, text="busy"),
            httpx.Response(529, text="overloaded"),
            httpx.Response(200, content=_sse(_chunks(content="ok"))),
        ]
    )
    result = await _run(router)
    assert result.retries == ("retryable_status:429", "retryable_status:503", "retryable_status:529")
    assert clock.waits == [7.5, 2.0, 4.0]

    for status in (400, 401, 403, 404, 422):
        rej_clock = VirtualClock()
        rej_router = _Router(rej_clock)
        rej_router.responses.append(httpx.Response(status, text="bad"))
        with pytest.raises(ModelRequestRejected) as caught:
            await _run(rej_router)
        assert caught.value.status == status and not rej_clock.waits


@pytest.mark.parametrize(
    "body",
    [
        json.dumps({"error": {"message": "maximum context length is 262144 tokens", "code": 400}}),
        json.dumps({"error": {"message": "prompt is longer than the maximum model length of 262144"}}),
        json.dumps({"error": {"message": "too many tokens", "code": "context_length_exceeded"}}),
    ],
    ids=["vllm-context-length", "vllm-max-model-length", "openai-code"],
)
async def test_context_overflow_raises_model_context_exceeded_preserving_prior_retries(body: str) -> None:
    router = _Router(VirtualClock())
    router.responses.extend([httpx.Response(503, text="busy"), httpx.Response(400, text=body)])
    with pytest.raises(ModelContextExceeded) as caught:
        await _run(router)
    assert caught.value.body == body and len(caught.value.attempts) == 1 and len(router.requests) == 2


async def test_route_404_and_unregistered_relay_follow_moved_endpoint() -> None:
    router = _Router(VirtualClock())
    router.responses.extend(
        [
            httpx.Response(404, text='{"error": "no route for model glm-5.3"}'),
            httpx.Response(200, content=_sse(_chunks(content="moved"))),
        ]
    )
    ep1 = GlmEndpoint("http://old.local/v1", "t", Pool.HIGH)
    ep2 = GlmEndpoint("http://new.local/v1", "t", Pool.HIGH)
    result = await _run(router, source=_MovingSource([None, ep1, ep2]))
    assert result.content == "moved" and result.retries == ("transport_error:None", "route_missing:404")
    assert [u for u, _ in router.requests] == [
        "http://old.local/v1/chat/completions",
        "http://new.local/v1/chat/completions",
    ]


async def test_stall_replaces_pool_health_polls_empty_pool_and_blocked_lookup_times_out() -> None:
    clock = VirtualClock()
    router = _Router(clock)
    env = f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0}]}}]})}\n\n".encode()
    router.responses.extend(
        [
            httpx.Response(200, stream=_TimedStream([(4.0, env)] * 3, clock)),
            httpx.Response(200, content=_sse(_chunks(content="ok"))),
        ]
    )
    router.health.extend(
        [httpx.Response(200, json={"workers": {"high": 0}}), httpx.Response(200, json={"workers": {"high": 2}})]
    )
    ep = FixedEndpoint(GlmEndpoint("http://glm.local/v1", "tok", Pool.HIGH))
    async with GlmProvider(ep, "glm-5.3", 10.0, 4, clock=clock, transport=router.transport()) as provider:
        before = provider.http
        client = ModelClient(provider, FAST_RETRY, role="test", clock=clock, sleep=clock.sleep)
        result = await client.complete(MESSAGES, LLMPolicy())
        assert result.content == "ok" and result.retries == ("stalled:None",) and router.health_polls == 2
        assert provider.http is not before and before.is_closed
    assert before.is_closed

    for resp, expected in (
        (httpx.Response(200, json={"workers": {"high": 0}}), True),
        (httpx.Response(200, json={"workers": {"high": False}}), False),
        (httpx.Response(500, json={"workers": {"high": 0}}), False),
        (httpx.Response(200, text="<html>gateway</html>"), False),
    ):
        probe = _Router(clock)
        probe.health.append(resp)
        async with GlmProvider(ep, "glm-5.3", 10.0, 4, transport=probe.transport()) as provider:
            assert await provider.no_workers() is expected

    released = threading.Event()

    class _BlockingSource:
        def current(self) -> GlmEndpoint:
            released.wait(timeout=5.0)
            raise EndpointUnavailable("released")

    try:
        with pytest.raises(EndpointUnavailable, match=r"no endpoint within 0\.05s"):
            await EndpointResolver(_BlockingSource(), resolve_timeout=0.05).resolve()
    finally:
        released.set()
