# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import override

import httpx
import pytest

from taskforge import wiring
from taskforge.llm import glm_client
from taskforge.llm.client import Attempt, AttemptOutcome, ModelRequestRejected, ModelUnavailable
from taskforge.llm.client import Completion as ProviderCompletion
from taskforge.llm.client import FinishReason as ProviderFinish
from taskforge.llm.client import Usage as ProviderUsage
from taskforge.llm.glm_client import FixedEndpoint, GlmClient, GlmEndpoint, Pool
from taskforge.llm.policy import LLMPolicy, LLMProviderConfig
from taskforge.models import Message, Role
from taskforge.policy import DEFAULT_POLICY
from taskforge.resources.inference import CompletionBackend, InferenceRequest
from taskforge.resources.provider import WaitingBackend
from taskforge.test_support import VirtualClock


class _Backend(CompletionBackend):
    model = "test-model"

    def __init__(self, script: Sequence[ProviderCompletion | ModelRequestRejected | ModelUnavailable]) -> None:
        self.script = tuple(script)
        self.calls = 0

    @override
    async def complete(
        self,
        messages: Sequence[dict[str, object]],
        policy: LLMPolicy,
        request_fields: Mapping[str, object] | None = None,
    ) -> ProviderCompletion:
        value = self.script[self.calls]
        self.calls += 1
        if isinstance(value, ModelRequestRejected | ModelUnavailable):
            raise value
        return value


def _ok() -> ProviderCompletion:
    return ProviderCompletion("answer", "", (), ProviderFinish.STOP, ProviderUsage(10, 20, 0, 0), 1, 0.1, 0.9, 0, ())


def _unavailable(outcome: AttemptOutcome = AttemptOutcome.RETRYABLE_STATUS) -> ModelUnavailable:
    return ModelUnavailable("busy", (Attempt(0, outcome, 0, 0, 0, 503, "busy", ()),))


async def test_busy_provider_waits_with_capped_backoff_and_stops_at_window() -> None:
    failures = [
        _unavailable(o) for o in (AttemptOutcome.RETRYABLE_STATUS, AttemptOutcome.STALLED, AttemptOutcome.ABORTED)
    ] * 4
    backend = _Backend((*failures, _ok()))
    clock = VirtualClock()
    result = await WaitingBackend(backend, 3600, 1, 120, 2, clock=clock, sleep=clock.sleep).complete((), LLMPolicy())
    assert result.content == "answer" and backend.calls == 13 and max(clock.waits) == 120

    clock2 = VirtualClock()
    with pytest.raises(ModelUnavailable, match="5s"):
        await WaitingBackend(_Backend((_unavailable(),) * 10), 5, 1, 60, 2, clock=clock2, sleep=clock2.sleep).complete(
            (), LLMPolicy()
        )
    assert clock2.now == 5 and clock2.waits == [1, 2, 2]

    rejection = ModelRequestRejected(400, "maximum context length", ())
    clock3 = VirtualClock()
    with pytest.raises(ModelRequestRejected) as caught:
        await WaitingBackend(_Backend((rejection,)), 3600, 1, 60, 2, clock=clock3, sleep=clock3.sleep).complete(
            (), LLMPolicy()
        )
    assert caught.value is rejection and not clock3.waits


async def test_endpoint_request_body_has_no_client_output_allowance(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies: list[dict[str, object]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        chunks = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 200000, "total_tokens": 200001}},
        ]
        body = "".join(
            "data: "
            + json.dumps({"id": "test", "object": "chat.completion.chunk", "created": 0, "model": "test", **chunk})
            + "\n\n"
            for chunk in chunks
        )
        return httpx.Response(200, text=body + "data: [DONE]\n\n", headers={"content-type": "text/event-stream"})

    original = httpx.AsyncClient

    class MockClient(original):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(transport=httpx.MockTransport(respond), **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(glm_client.httpx, "AsyncClient", MockClient)
    provider = LLMProviderConfig("test", 1, 3600, 1, 60, 2, 600, 10)
    source = FixedEndpoint(GlmEndpoint("http://fake/v1", "fake", Pool.BULK))
    async with GlmClient(source, provider, limit_output=False) as client:
        assert (await client.complete(({"role": "user", "content": "hello"},), LLMPolicy(max_tokens=1))).content == "ok"
    monkeypatch.setattr(wiring, "get_job_info", lambda: SimpleNamespace(controller_address="http://unused"))
    req = InferenceRequest((Message(Role.USER, "hi"),), (), LLMPolicy(max_tokens=100))
    async with wiring.runtime(DEFAULT_POLICY, source, "fake") as (_, resources):
        for role in ("author", "solver", "adversary"):
            await resources.inference_for(role).complete(req)
        assert resources.inference_for("author") is resources.inference
        assert resources.inference_for("author").fingerprint() != resources.inference_for("adversary").fingerprint()
    assert [body["model"] for body in bodies[1:]] == ["deepseek-v4.1-flash", "glm-5.3", "glm-5.3"]
    assert all("max_tokens" not in body for body in bodies)
