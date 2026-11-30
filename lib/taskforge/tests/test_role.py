# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import override

import pytest

from taskforge.effects.cache import MemoryTraceSink
from taskforge.effects.context import Context
from taskforge.effects.issues import OutputBudgetExhausted
from taskforge.harness.protocol import Stopped, ToolResult
from taskforge.harness.role import Answer, Fresh, Visit, sitting
from taskforge.harness.tools.standard import ValidatedTool
from taskforge.models import Completion, Conversation, FinishReason, Message, Role, ToolCall
from taskforge.policy import DEFAULT_POLICY
from taskforge.resources.env import WriteFile
from taskforge.test_support import FakeEnvFactory, FakeInference, fake_resources
from taskforge.wiring import build_config


@dataclass(frozen=True, slots=True)
class _NoArgs:
    pass


@dataclass(frozen=True, slots=True)
class _LoudTool(ValidatedTool[_NoArgs]):
    name = "loud"
    description = "Return an oversized reply."
    args_type = _NoArgs

    @override
    async def run(self, ctx: Context, args: _NoArgs) -> ToolResult:
        return ToolResult("x" * 50_000)


def _finish(call_id: str) -> Completion:
    return Completion("", (ToolCall(call_id, "finish", json.dumps({"reason": "done"})),), FinishReason.TOOL_CALLS)


async def test_machine_less_visit_clips_replies_without_opening_sandbox() -> None:
    trace = MemoryTraceSink()
    ctx = Context(trace=trace)
    client = FakeInference(
        (
            Completion("", (ToolCall("u", "x" * 50_000, "{}"),), FinishReason.TOOL_CALLS),
            Completion("", (ToolCall("l", "loud", "{}"),), FinishReason.TOOL_CALLS),
            _finish("f"),
        )
    )
    bundle = replace(fake_resources(ctx), role_inference={"adversary": client})
    role = build_config(DEFAULT_POLICY, {}).adversary
    chars = DEFAULT_POLICY.settings.tools.output_chars
    async with sitting(ctx, role, Visit("review", None, tools={"loud": _LoudTool()}), bundle) as session:
        outcome = await session(Fresh("system", "user"))
    assert isinstance(bundle.envs, FakeEnvFactory) and not bundle.envs.created
    assert isinstance(outcome, Stopped) and outcome.detail == "done"
    replies = [m.content for m in client.requests[-1].conversation if m.role == "tool"]
    assert len(replies) == 2 and all(len(r) <= chars and "no machine" in r for r in replies)
    assert not [r for r in trace.rows if r.kind == WriteFile.kind]
    with pytest.raises(ValueError, match="has no machine"):
        async with sitting(ctx, role, Visit("review", None, lambda: ((PurePosixPath("/x"), b""),)), bundle):
            pass


async def test_answer_replies_to_pending_tool_call_and_rejects_missing_call() -> None:
    trace = MemoryTraceSink()
    ctx = Context(trace=trace)
    client = FakeInference((_finish("again"),))
    bundle = replace(fake_resources(ctx), role_inference={"adversary": client})
    role = build_config(DEFAULT_POLICY, {}).adversary
    pending = Message(Role.ASSISTANT, "", (ToolCall("report-1", "report", "{}"),))
    saved = Conversation((Message(Role.SYSTEM, "s"), Message(Role.USER, "u"), pending), ())
    async with sitting(ctx, role, Visit("adversary:finder", None), bundle) as session:
        await session(Answer(saved, "did not reproduce"))
    (request,) = client.requests
    assert request.conversation[-1] == Message(Role.TOOL, "did not reproduce", tool_call_id="report-1")
    assert request.conversation[:3] == saved.messages
    assert any(r.kind == "scope.enter" and r.name == "adversary:finder" for r in trace.rows)
    with pytest.raises(ValueError, match="pending tool call"):
        async with sitting(ctx, role, Visit("x", None), bundle) as session:
            await session(Answer(Conversation(saved.messages[:2], ()), "late"))


async def test_output_budget_exhausted_propagates_from_role_harness() -> None:
    @dataclass(frozen=True, slots=True)
    class _ExhaustTool(ValidatedTool[_NoArgs]):
        name = "boom"
        description = "Exhaust output budget."
        args_type = _NoArgs

        @override
        async def run(self, ctx: Context, args: _NoArgs) -> ToolResult:
            raise OutputBudgetExhausted("output budget exhausted")

    cfg = build_config(DEFAULT_POLICY, {})
    call = (Completion("", (ToolCall("b", "boom", "{}"),), FinishReason.TOOL_CALLS),)
    ctx = Context()
    bundle = replace(fake_resources(ctx), role_inference={"author": FakeInference(call)})
    with pytest.raises(OutputBudgetExhausted):
        async with sitting(ctx, cfg.author, Visit("author", None, tools={"boom": _ExhaustTool()}), bundle) as run:
            await run(Fresh("sys", "user"))
