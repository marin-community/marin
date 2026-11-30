# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Scoped agentic tool loop bounded by the model context window."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
from pathlib import PurePosixPath
from typing import override

from taskforge.content_hash import digest
from taskforge.effects.context import Context
from taskforge.effects.issues import ContextExceeded, Hold
from taskforge.harness.protocol import (
    FinishRequest,
    Harness,
    Returned,
    ReturnRequest,
    Stopped,
    StopReason,
    SubmitRequest,
    Submitted,
    Tool,
    ToolInvoked,
    ToolResult,
    ToolReturned,
)
from taskforge.llm.policy import LLMPolicy
from taskforge.llm.wire import replay_arguments
from taskforge.models import Conversation, Exit, FinishReason, Message, Role
from taskforge.resources.env import WriteFile
from taskforge.resources.inference import InferenceClient, InferenceRequest, complete

MAX_EMPTY_COMPLETIONS = 3
"""Consecutive empty completions treated as a provider failure."""


@dataclass(frozen=True, slots=True)
class AgenticHarness(Harness):
    max_prompt_tokens: int
    sampling: LLMPolicy
    nudge: str
    output_chars: int

    def __post_init__(self) -> None:
        if self.output_chars < 1:
            raise ValueError("Tool output cap must be positive")

    @override
    async def run(
        self,
        ctx: Context,
        session: Conversation,
        client: InferenceClient,
        tools: Mapping[str, Tool[object]],
        *,
        spill: bool = True,
    ) -> Exit:
        prompt_tokens = 0
        empty_completions = 0
        degenerate_completions = 0
        turns = sum(message.role == Role.ASSISTANT for message in session.messages)
        previous: InferenceRequest | None = None
        consumed = 0
        schemas = tuple(tool.schema for tool in tools.values())
        session = Conversation(session.messages, schemas)
        async with ctx.scope("harness"):
            ctx.handle(InferenceRequest, partial(complete, notify=ctx.notify), client)
            while True:
                await ctx.check()
                if prompt_tokens >= self.max_prompt_tokens:
                    return Stopped(
                        StopReason.CONTEXT_LIMIT,
                        session,
                        f"estimated prompt {prompt_tokens} tokens reaches model window {self.max_prompt_tokens}",
                        turns,
                    )
                turns += 1
                try:
                    request = InferenceRequest(
                        session.messages[consumed:], schemas, self.sampling, previous, sample=degenerate_completions
                    )
                    result = await ctx.emit(request)
                    previous = request
                    consumed = len(session.messages)
                except ContextExceeded as error:
                    return Stopped(StopReason.CONTEXT_LIMIT, session, str(error), turns)
                if result.finish_reason == FinishReason.LENGTH and not result.content and not result.tool_calls:
                    degenerate_completions += 1
                    if degenerate_completions == 2:
                        return Stopped(
                            StopReason.DEGENERATE_OUTPUT,
                            session,
                            f"{result.usage.reasoning_tokens} reasoning tokens, finish=length",
                            turns,
                        )
                    continue
                degenerate_completions = 0
                prompt_tokens = result.usage.prompt_tokens + result.usage.completion_tokens
                calls = tuple(replace(call, arguments=replay_arguments(call.arguments)) for call in result.tool_calls)
                message = Message(Role.ASSISTANT, result.content, calls, reasoning=result.reasoning)
                session = replace(session, messages=(*session.messages, message))
                empty_completions = empty_completions + 1 if not result.content and not result.tool_calls else 0
                if empty_completions == MAX_EMPTY_COMPLETIONS:
                    raise Hold(f"provider returned {MAX_EMPTY_COMPLETIONS} empty completions")
                for call in result.tool_calls:
                    ctx.notify(ToolInvoked(call.id, call.name, call.arguments))
                    tool = tools.get(call.name)
                    outcome = (
                        ToolResult(f"Unknown tool: {call.name}") if tool is None else await tool(ctx, call.arguments)
                    )
                    if len(result.tool_calls) > 1 and isinstance(outcome, (SubmitRequest, ReturnRequest, FinishRequest)):
                        outcome = ToolResult("Session-returning tools must be called alone. Retry this call by itself.")
                    if isinstance(outcome, SubmitRequest):
                        return Submitted(outcome.submission, session)
                    if isinstance(outcome, ReturnRequest):
                        return Returned(outcome.tool, outcome.payload, session)
                    if isinstance(outcome, FinishRequest):
                        return Stopped(StopReason.FINISHED, session, outcome.reason, turns)
                    content = await self._format_output(ctx, call.id, outcome.content, spill=spill)
                    prompt_tokens += (len(content) + 3) // 4
                    ctx.notify(ToolReturned(call.id, call.name, content))
                    session = replace(
                        session, messages=(*session.messages, Message(Role.TOOL, content, tool_call_id=call.id))
                    )
                if not result.tool_calls and result.finish_reason == FinishReason.STOP:
                    prompt_tokens += (len(self.nudge) + 3) // 4
                    session = replace(session, messages=(*session.messages, Message(Role.USER, self.nudge)))

    async def _format_output(self, ctx: Context, call_id: str, content: str, *, spill: bool) -> str:
        if len(content) <= self.output_chars:
            return content
        if not spill:
            cut = f"\n[reply cut at {self.output_chars} characters: this session has no machine to hold the rest]"
            return content[: max(self.output_chars - len(cut), 0)] + cut[: self.output_chars]
        path = PurePosixPath(".tool-output") / f"{digest((call_id, content))}.txt"
        data = content.encode()
        await ctx.emit(WriteFile(path, data))
        marker = (
            f"\n[Full output saved to {path}: {len(content)} characters, {len(data)} bytes. "
            "Use read_file with byte offset and limit to read slices.]"
        )
        return content[: self.output_chars] + marker
