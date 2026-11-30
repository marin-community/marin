# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import override

import pytest

from taskforge.effects.events import Event, Retrying
from taskforge.effects.issues import ContextExceeded, Restart
from taskforge.llm.client import Attempt, AttemptOutcome, ContextExhausted, ModelRequestRejected, ModelUnavailable
from taskforge.llm.client import Completion as ProviderCompletion
from taskforge.llm.client import FinishReason as ProviderFinish
from taskforge.llm.client import ToolCall as ProviderToolCall
from taskforge.llm.client import Usage as ProviderUsage
from taskforge.llm.policy import LLMPolicy
from taskforge.models import Message, Role, ToolCall, ToolSchema
from taskforge.resources.inference import CompletionBackend, GlmInference, InferenceRequest, complete


class _Backend(CompletionBackend):
    model = "test-model"

    def __init__(self, script: Sequence[ProviderCompletion | ModelRequestRejected | ModelUnavailable]) -> None:
        self.script = tuple(script)
        self.calls: list[tuple[Sequence[dict[str, object]], LLMPolicy, Mapping[str, object] | None]] = []

    @override
    async def complete(
        self,
        messages: Sequence[dict[str, object]],
        policy: LLMPolicy,
        request_fields: Mapping[str, object] | None = None,
    ) -> ProviderCompletion:
        value = self.script[len(self.calls)]
        self.calls.append((messages, policy, request_fields))
        if isinstance(value, ModelRequestRejected | ModelUnavailable):
            raise value
        return value


def _completion(attempts: tuple[Attempt, ...] = ()) -> ProviderCompletion:
    return ProviderCompletion(
        "answer",
        "reason",
        (ProviderToolCall("id", "shell", "{}"),),
        ProviderFinish.TOOL_CALLS,
        ProviderUsage(10, 20, 3, 4),
        1,
        0.1,
        0.9,
        2,
        attempts,
    )


def _request() -> InferenceRequest:
    return InferenceRequest(
        (
            Message(Role.ASSISTANT, "prefix", (ToolCall("previous", "shell", "{}"),), reasoning="thought"),
            Message(Role.TOOL, "result", tool_call_id="previous"),
        ),
        (ToolSchema("shell", "Run command", {"type": "object"}),),
        LLMPolicy(max_tokens=100),
    )


@pytest.mark.parametrize("transport_retry", [True, False])
async def test_retry_telemetry_preserves_wire_and_completion_values(transport_retry: bool) -> None:
    attempts = (
        Attempt(0, AttemptOutcome.RETRYABLE_STATUS, 10, 0, 1, 503, "private", ()),
        Attempt(0, AttemptOutcome.COMPLETED, 10, 1, 1, 200, "", ()),
    )
    completion = _completion(() if transport_retry else attempts)
    backend = _Backend((ModelRequestRejected(503, "private", ()), completion) if transport_retry else (completion,))
    broken = '{"findings": '
    event = _request()
    event = replace(
        event,
        messages=(replace(event.messages[0], tool_calls=(ToolCall("previous", "report", broken),)), event.messages[1]),
    )
    retries: list[Retrying] = []

    def record(e: Event[None]) -> None:
        assert isinstance(e, Retrying)
        retries.append(e)

    result = await complete(event, GlmInference(backend, "provider"), notify=record)
    assert (result.content, result.reasoning, result.tool_calls) == (
        "answer",
        "reason",
        (ToolCall("id", "shell", "{}"),),
    )
    assert result.usage.cached_tokens == 4 and result.continuations == 2
    messages, policy, fields = backend.calls[-1]
    assert messages[0]["reasoning_content"] == "thought" and messages[1]["tool_call_id"] == "previous"
    assert broken in json.loads(json.loads(json.dumps(messages[0]))["tool_calls"][0]["function"]["arguments"]).values()
    assert policy.max_tokens == 100 and fields is not None
    assert [(r.request, r.attempt) for r in retries] == [(event, 1)] and "private" not in retries[0].cause


@pytest.mark.parametrize(
    "error,expected,calls,retry_count",
    [
        (ModelRequestRejected(429, "private", ()), Restart, 3, 2),
        (ModelRequestRejected(503, "private", ()), Restart, 3, 2),
        (
            ModelUnavailable(
                "private", (Attempt(0, AttemptOutcome.RETRYABLE_STATUS, 10, 0, 1, 503, "private", ()),) * 2
            ),
            Restart,
            1,
            1,
        ),
        (ContextExhausted("maximum context length", ()), ContextExceeded, 1, 0),
        (ModelRequestRejected(400, "malformed request", ()), ModelRequestRejected, 1, 0),
        (ModelRequestRejected(401, "unauthorized", ()), ModelRequestRejected, 1, 0),
    ],
)
async def test_provider_failures_preserve_classification_and_retry_bound(
    error: ModelRequestRejected | ModelUnavailable, expected: type[Exception], calls: int, retry_count: int
) -> None:
    backend = _Backend((error,) * calls + (_completion(),))
    retries: list[Event[None]] = []
    with pytest.raises(expected) as caught:
        await complete(_request(), GlmInference(backend, "provider"), notify=retries.append)
    assert len(backend.calls) == calls and len(retries) == retry_count
    if expected is ModelRequestRejected:
        assert caught.value is error
