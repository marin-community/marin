# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for GlmInference, wire serialization, and retry telemetry."""

import json
from collections.abc import Mapping, Sequence
from typing import override

import pytest
from rolloutengine.models import LENGTH_STOP_REASON

from taskforge.effects.events import Event, Retrying
from taskforge.effects.issues import ContextExceeded, Restart
from taskforge.llm.client import Attempt, AttemptOutcome, ModelContextExceeded, ModelUnavailable
from taskforge.llm.policy import LLMPolicy, WireMessage
from taskforge.llm.wire import model_turn, replay_arguments, wire_message
from taskforge.models import Completion, FinishReason, Message, Role, ToolCall, ToolSchema, Usage
from taskforge.resources.inference import CompletionBackend, GlmInference, InferenceRequest, complete


class _FakeBackend(CompletionBackend):
    model = "glm-5.3"

    def __init__(self, script: Sequence[Completion | ModelContextExceeded | ModelUnavailable]) -> None:
        self._script = list(script)
        self.calls: list[tuple[Sequence[WireMessage], LLMPolicy, Mapping[str, object] | None]] = []

    @override
    async def complete(
        self, messages: Sequence[WireMessage], policy: LLMPolicy, request_fields: Mapping[str, object] | None = None
    ) -> Completion:
        self.calls.append((messages, policy, request_fields))
        item = self._script.pop(0)
        if isinstance(item, ModelContextExceeded | ModelUnavailable):
            raise item
        return item


def _sample_request() -> InferenceRequest:
    return InferenceRequest(
        (
            Message(Role.ASSISTANT, "prefix", (ToolCall("c1", "shell", '{"cmd": "ls"}'),), reasoning="thought"),
            Message(Role.TOOL, "ok", tool_call_id="c1"),
        ),
        (ToolSchema("shell", "Run command", {"type": "object"}),),
        LLMPolicy(max_tokens=100),
    )


def test_wire_message_replay_arguments_and_model_turn() -> None:
    assert replay_arguments('{"a": 1}') == '{"a": 1}'
    assert json.loads(replay_arguments("not json")) == {"invalid_arguments": "not json"}
    assert json.loads(replay_arguments("[1, 2]")) == {"invalid_arguments": "[1, 2]"}

    msg = Message(Role.ASSISTANT, "hi", (ToolCall("c1", "run", '{"x":1}'),), reasoning="plan")
    assert wire_message(msg) == {
        "role": "assistant",
        "content": "hi",
        "reasoning_content": "plan",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run", "arguments": '{"x":1}'}}],
    }

    comp = Completion(
        "out",
        finish_reason=FinishReason.LENGTH,
        usage=Usage(10, 20),
        retries=("retryable_status:503",),
        wall_time=2.5,
        ttft=0.4,
    )
    turn = model_turn(comp)
    assert turn.stop_reason == LENGTH_STOP_REASON and turn.usage is not None
    assert (turn.usage.prompt_tokens, turn.usage.completion_tokens) == (10, 20)
    assert turn.metadata["retries"] == ["retryable_status:503"]
    assert (turn.metadata["wall_time"], turn.metadata["ttft"]) == (2.5, 0.4)


async def test_glm_inference_returns_canonical_completion_and_handles_failures() -> None:
    expected = Completion(
        "answer",
        (ToolCall("id", "shell", "{}"),),
        FinishReason.TOOL_CALLS,
        Usage(10, 20, 3, 4),
        reasoning="reason",
        retries=("retryable_status:503",),
    )
    backend = _FakeBackend([expected])
    notes: list[Retrying] = []

    def notify(event: Event[None]) -> None:
        if isinstance(event, Retrying):
            notes.append(event)

    req = _sample_request()
    assert await complete(req, GlmInference(backend, "author"), notify=notify) is expected
    messages, policy, fields = backend.calls[0]
    assert messages[0]["reasoning_content"] == "thought" and messages[1]["tool_call_id"] == "c1"
    assert policy.max_tokens == 100 and fields is not None and "tools" in fields
    assert [(n.request, n.attempt, n.cause) for n in notes] == [(req, 1, "retryable_status:503")]

    # Context overflow translates to ContextExceeded while emitting prior retry notices.
    overflow = ModelContextExceeded("context full", (Attempt(AttemptOutcome.RETRYABLE_STATUS, 503, 1.0, "busy"),))
    notes.clear()
    with pytest.raises(ContextExceeded) as caught_overflow:
        await complete(req, GlmInference(_FakeBackend([overflow]), "author"), notify=notify)
    assert caught_overflow.value.retries == ("retryable_status:503",)
    assert [n.cause for n in notes] == ["retryable_status:503"]

    # Outage translates to Restart with sanitized retry notices.
    unavailable = ModelUnavailable("private detail", (Attempt(AttemptOutcome.RETRYABLE_STATUS, 503, 1.0, "private"),))
    notes.clear()
    with pytest.raises(Restart) as caught_restart:
        await complete(req, GlmInference(_FakeBackend([unavailable]), "author"), notify=notify)
    assert caught_restart.value.retries == ("retryable_status:503",)
    assert [n.cause for n in notes] == ["retryable_status:503"] and all("private" not in n.cause for n in notes)
