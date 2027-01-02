# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A scoped tool loop with no transport retry policy.

By design there is no turn, token or wall-clock bound: the model's context window bounds a session,
which otherwise ends through an exit tool or repeated empty or degenerate completions.
"""

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
from pathlib import PurePosixPath
from typing import override

from taskforge.effects.context import Context
from taskforge.effects.issues import ContextExceeded, Hold
from taskforge.harness.events import ToolInvoked, ToolReturned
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
    ToolResult,
)
from taskforge.llm.policy import LLMPolicy
from taskforge.llm.wire import replay_arguments
from taskforge.model.content_hash import digest
from taskforge.model.llm import FinishReason, Message, Role
from taskforge.model.stage import Exit
from taskforge.model.workpiece import Conversation
from taskforge.resources.env import WriteFile
from taskforge.resources.inference import InferenceClient, InferenceRequest, complete

# A session ends only through an exit tool, so an empty completion gets a nudge. This many empty
# completions in a row mean the provider is failing.
MAX_EMPTY_COMPLETIONS = 3
# A repeated draft failure or unchanged grade provides no new evidence.
NUDGE_AFTER_UNCHANGED_GRADES = 3
MAX_UNCHANGED_GRADES = 6
GRADE_PROGRESS_NUDGE = (
    "Grading returned the same result again. Read that result and change the draft or candidate "
    "if it needs repair. If the result is sufficient, proceed to the next action."
)
FINAL_REPORT_NUDGE = (
    "Finish the audit by calling report with the defects you demonstrated and their observed grades. "
    "If your tests demonstrated no defect, call report with an empty findings list."
)
FINAL_SUBMIT_NUDGE = (
    "The draft earned full credit and repeating the grade adds no evidence. Submit the task with its controls. "
    "Submission still runs all task and control checks."
)


class _GradeProgress:
    def __init__(self) -> None:
        self.evidence: Counter[str] = Counter()
        self.calls: Counter[str] = Counter()
        self.draft_grades: set[str] = set()
        self.draft_repeat_turns = 0

    def repeats(self, grades: list[tuple[str, ToolResult]], tool_calls: int) -> tuple[list[int], int]:
        exact_keys = {key for _, outcome in grades if (key := outcome.exact_draft_grade_key) is not None}
        unchanged_draft_turn = (
            bool(exact_keys)
            and len(grades) == tool_calls
            and all(outcome.exact_draft_grade_key in self.draft_grades for _, outcome in grades)
        )
        self.draft_grades.update(exact_keys)
        self.draft_repeat_turns = self.draft_repeat_turns + 1 if unchanged_draft_turn else 0
        # Only the evidence key can distinguish edits to files from unrelated tool activity.
        if len(grades) != 1 or tool_calls != 1 or grades[0][1].grade_key is not None:
            self.calls.clear()
        counts: list[int] = []
        for arguments, outcome in grades:
            if outcome.grade_key is not None:
                self.evidence[outcome.grade_key] += 1
                counts.append(self.evidence[outcome.grade_key])
            elif outcome.exact_draft_grade_key is None and tool_calls == 1:
                key = digest((replay_arguments(arguments), outcome.content))
                self.calls[key] += 1
                counts.append(self.calls[key])
        return counts, self.draft_repeat_turns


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
        self, ctx: Context, session: Conversation, client: InferenceClient, tools: Mapping[str, Tool[object]]
    ) -> Exit:
        prompt_tokens, empty_completions, degenerate_completions = 0, 0, 0
        turns = sum(message.role == Role.ASSISTANT for message in session.messages)
        previous: InferenceRequest | None = None
        grade_progress = _GradeProgress()
        final_tool: str | None = None
        consumed = 0
        schemas = tuple(tool.schema for tool in tools.values())
        session = Conversation(session.messages, schemas)
        async with ctx.scope("harness"):
            ctx.resource(client, client.fingerprint)
            ctx.handle(InferenceRequest, partial(complete, notify=ctx.emit), uses=(client,))
            while True:
                await ctx.check(Hold)
                if prompt_tokens >= self.max_prompt_tokens:
                    if final_tool:
                        break
                    return Stopped(
                        StopReason.CONTEXT_LIMIT,
                        session,
                        f"estimated prompt {prompt_tokens} tokens reaches model window {self.max_prompt_tokens}",
                        turns,
                    )
                turns += 1
                try:
                    offered_schemas = (tools[final_tool].schema,) if final_tool else schemas
                    request = InferenceRequest(
                        session.messages[consumed:],
                        offered_schemas,
                        self.sampling,
                        previous,
                        sample=degenerate_completions,
                        require_tool_call=final_tool is not None,
                    )
                    result = await ctx.emit(request)
                    previous, consumed = request, len(session.messages)
                except ContextExceeded as error:
                    if final_tool:
                        break
                    return Stopped(StopReason.CONTEXT_LIMIT, session, str(error), turns)
                if final_tool and (len(result.tool_calls) != 1 or result.tool_calls[0].name != final_tool):
                    break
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
                # Provider prompt_tokens already includes the cached portion.
                prompt_tokens = result.usage.prompt_tokens + result.usage.completion_tokens
                calls = tuple(replace(call, arguments=replay_arguments(call.arguments)) for call in result.tool_calls)
                message = Message(Role.ASSISTANT, result.content, calls, reasoning=result.reasoning)
                session = replace(session, messages=(*session.messages, message))
                empty_completions = empty_completions + 1 if not result.content and not result.tool_calls else 0
                if empty_completions == MAX_EMPTY_COMPLETIONS:
                    raise Hold(f"provider returned {MAX_EMPTY_COMPLETIONS} empty completions")
                grades: list[tuple[str, ToolResult]] = []
                for call in result.tool_calls:
                    await ctx.emit(ToolInvoked(call.id, call.name, call.arguments))
                    try:
                        args = json.loads(call.arguments)
                        if not isinstance(args, dict):
                            raise ValueError("Tool arguments must be a JSON object")
                    except ValueError as error:
                        outcome = ToolResult(
                            f"{call.name} arguments were not a valid JSON object: {error}; call {call.name} again."
                        )
                    else:
                        tool = tools.get(call.name)
                        outcome = ToolResult(f"Unknown tool: {call.name}") if tool is None else await tool(ctx, args)
                    if len(result.tool_calls) > 1 and isinstance(outcome, (SubmitRequest, ReturnRequest, FinishRequest)):
                        outcome = ToolResult("Session-returning tools must be called alone. Retry this call by itself.")
                    if isinstance(outcome, SubmitRequest):
                        return Submitted(outcome.submission, session)
                    if isinstance(outcome, ReturnRequest):
                        return Returned(outcome.tool, outcome.payload, session)
                    if isinstance(outcome, FinishRequest):
                        return Stopped(StopReason.FINISHED, session, outcome.reason, turns)
                    content = outcome.content
                    if call.name == "grade":
                        grades.append((call.arguments, outcome))
                    if len(content) > self.output_chars:
                        path = PurePosixPath(".tool-output") / f"{digest((call.id, content))}.txt"
                        data = content.encode()
                        await ctx.emit(WriteFile(path, data))
                        marker = (
                            f"\n[Full output saved to {path}: {len(content)} characters, {len(data)} bytes. "
                            "Use read_file with byte offset and limit to read slices.]"
                        )
                        content = content[: self.output_chars] + marker
                    # Estimate only appended text; the provider counted the prior prompt and reply.
                    prompt_tokens += (len(content) + 3) // 4
                    await ctx.emit(ToolReturned(call.id, call.name, content))
                    session = replace(
                        session, messages=(*session.messages, Message(Role.TOOL, content, tool_call_id=call.id))
                    )
                if final_tool:
                    break
                grade_repeats, draft_repeat_turns = grade_progress.repeats(grades, len(result.tool_calls))
                if draft_repeat_turns >= 2 or max(grade_repeats, default=0) >= MAX_UNCHANGED_GRADES:
                    if "report" in tools:
                        final_tool, guidance = "report", FINAL_REPORT_NUDGE
                    elif "submit" in tools and any(
                        outcome.grade_key is not None and outcome.exact_draft_grade_key is not None
                        for _, outcome in grades
                    ):
                        final_tool, guidance = "submit", FINAL_SUBMIT_NUDGE
                    else:
                        break
                    prompt_tokens += (len(guidance) + 3) // 4
                    session = replace(session, messages=(*session.messages, Message(Role.USER, guidance)))
                    continue
                if draft_repeat_turns == 1 or NUDGE_AFTER_UNCHANGED_GRADES in grade_repeats:
                    guidance = GRADE_PROGRESS_NUDGE
                    if "report" in tools:
                        guidance += (
                            " Call report with the candidate and observed result for each reproduced defect. "
                            "If your completed probes found no reproducible defect, call report with an empty "
                            "findings list."
                        )
                    elif "submit" in tools:
                        guidance += " Once the positive and negative controls earn their expected rewards, call submit."
                    prompt_tokens += (len(guidance) + 3) // 4
                    session = replace(session, messages=(*session.messages, Message(Role.USER, guidance)))
                if not result.tool_calls and result.finish_reason == FinishReason.STOP:
                    prompt_tokens += (len(self.nudge) + 3) // 4
                    session = replace(session, messages=(*session.messages, Message(Role.USER, self.nudge)))
        return Stopped(StopReason.DEGENERATE_OUTPUT, session, "grade kept repeating after feedback", turns)
