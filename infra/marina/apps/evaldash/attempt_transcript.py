# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A curated evaluation attempt's recorded conversation as an ATIF trajectory.

Curated runs keep each attempt's full exchange in an evidence blob, with the model's reasoning and
token usage on the turn that produced each reply. The sample viewer reads trajectories, so this
puts that evidence into the same shape as an agent run's.
"""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

ATIF_SCHEMA_VERSION = "ATIF-v1.2"
TERMINUS_HARNESS = "terminus-2"
TERMINUS_COMMAND_TOOL = "bash_command"
MINI_SWE_HARNESS = "mini-swe-agent"


@dataclass(frozen=True)
class NotRunRule:
    """How a harness tells the model that it ran nothing from the reply before."""

    opening: str
    """How the harness's next prompt starts."""
    reason: str
    """What the transcript says about the reply."""
    stated_error: re.Pattern[str]
    """Finds the harness's own error in that prompt, as the first group."""


# EvalDash's image does not carry the rollout engine, so these restate the prompts its harnesses send.
REPLY_NOT_RUN = {
    TERMINUS_HARNESS: (
        NotRunRule(
            opening="Previous response had parsing errors:",
            reason="the harness could not parse this reply",
            # The parser's error, without the preview of the reply it appends.
            stated_error=re.compile(r"^ERROR: (.*?)(?: \| Content(?: preview)?: .*)?$", re.MULTILINE),
        ),
        NotRunRule(
            opening="ERROR!! NONE of the actions you just requested were performed",
            reason="this reply ran past the output limit",
            stated_error=re.compile(r"because you (exceeded [^.]*)\."),
        ),
    ),
    MINI_SWE_HARNESS: (
        NotRunRule(
            opening="Tool call error:",
            reason="this reply has no valid tool call",
            stated_error=re.compile(r"<error>\s*(.*?)\s*</error>", re.DOTALL),
        ),
    ),
}


def _tool_calls(message: Mapping[str, Any]) -> list[dict[str, Any]]:
    """OpenAI-style tool calls on an assistant message as ATIF tool calls."""
    calls = []
    for call in message.get("tool_calls") or ():
        function = call.get("function") or {}
        arguments = function.get("arguments") or {}
        if isinstance(arguments, str):
            # Chat APIs carry arguments as JSON text; text that is not an object is kept as written.
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError:
                parsed = None
            arguments = parsed if isinstance(parsed, dict) else {"arguments": arguments}
        calls.append(
            {"tool_call_id": call.get("id"), "function_name": function.get("name") or "", "arguments": arguments}
        )
    return calls


def _not_run_reason(harness: object, answer: object) -> str | None:
    """Why the harness ran nothing from a reply, read from the prompt it sent next, or None if it ran."""
    if not isinstance(answer, str):
        return None
    for rule in REPLY_NOT_RUN.get(harness, ()):
        if answer.startswith(rule.opening):
            error = rule.stated_error.search(answer)
            return f"{rule.reason} ({error.group(1)})" if error else rule.reason
    return None


def _terminus_reply(content: object) -> dict[str, Any] | None:
    """A Terminus reply as its analysis, plan and commands, or None when it is shown as written.

    Terminus asks for one JSON object per reply and types each command's keystrokes into a terminal.
    A reply with no readable command list is not interpreted here and keeps its text.
    """
    if not isinstance(content, str):
        return None
    start = content.find("{")
    if start < 0:
        return None
    try:
        reply, end = json.JSONDecoder().raw_decode(content, start)
    except ValueError:
        return None
    commands = reply.get("commands")
    if not isinstance(commands, list):
        return None
    if not all(isinstance(command, dict) and isinstance(command.get("keystrokes"), str) for command in commands):
        return None
    # The harness reads the first JSON object and ignores text around it, which stays in the message.
    around = [content[:start].strip(), *(reply.get(name) for name in ("analysis", "plan")), content[end:].strip()]
    titles = ("Before the JSON", "Analysis", "Plan", "After the JSON")
    step: dict[str, Any] = {
        "message": "\n\n".join(
            f"**{title}**\n\n{text}"
            for title, text in zip(titles, around, strict=True)
            if isinstance(text, str) and text
        ),
        "tool_calls": [
            {"tool_call_id": None, "function_name": TERMINUS_COMMAND_TOOL, "arguments": command} for command in commands
        ],
    }
    if reply.get("task_complete"):
        step["annotations"] = {"task_complete": json.dumps(reply["task_complete"])}
    # The reply as the model wrote it, for a reader who wants the exact text.
    step["extra"] = {"raw_message": content}
    return step


def _turns(conversation: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    """Each recorded model turn by the index of the message it produced.

    A step records the conversation up to and including its reply, so the reply is its last message.
    An assistant message with no turn came from the task's prompt.
    """
    return {len(step["messages"]) - 1: step.get("turn") or {} for step in conversation.get("steps") or ()}


def _step_ranges(step_ids: Sequence[int]) -> str:
    """Step numbers as ranges, such as ``steps 4-9, 12``."""
    ranges: list[list[int]] = []
    for step_id in sorted(set(step_ids)):
        if ranges and step_id == ranges[-1][1] + 1:
            ranges[-1][1] = step_id
        else:
            ranges.append([step_id, step_id])
    return "steps " + ", ".join(str(first) if first == last else f"{first}-{last}" for first, last in ranges)


def _digests(messages: Sequence[Mapping[str, Any]]) -> tuple[list[bytes], list[bytes]]:
    """A digest of each message, and of each leading run of the messages, shortest first.

    A message counts by what it says, since a harness sending one back may add fields such as the
    reply's reasoning, write empty content as null, and serialize tool arguments again.
    """
    each, leading = [], []
    running = hashlib.blake2b(digest_size=16)
    for message in messages:
        said = [message.get("role"), message.get("content") or "", _tool_calls(message), message.get("tool_call_id")]
        each.append(hashlib.blake2b(json.dumps(said, sort_keys=True).encode(), digest_size=16).digest())
        running.update(each[-1])
        leading.append(running.digest())
    return each, leading


def attempt_trajectory(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Build the trajectory of an attempt's conversations from its evidence blob.

    Each assistant message becomes an agent step, carrying its turn's reasoning, token usage and stop
    reason when the model produced it. A tool message joins the agent step that called it; every
    other message is its own step.

    A harness starts a conversation whenever it opens a model session: one per request when it sends
    the whole history each time, or one per context handoff. Such a conversation opens with messages
    an earlier one already holds. Those appear once, and a conversation that does not simply carry on
    from the one before it says on its first step which earlier step its context resumes from. A
    harness that compacts its context sends a summary followed by the recent messages it kept; those
    appear once too, and the summary says which steps follow it.
    """
    steps: list[dict[str, Any]] = []
    harness = (((evidence.get("item") or {}).get("operation") or {}).get("harness") or {}).get("kind")
    # The step that shows the last message of each leading run of messages seen so far.
    shown: dict[bytes, int] = {}
    # The step that last showed each message.
    said: dict[bytes, int] = {}
    for conversation in evidence.get("conversations") or ():
        messages = conversation.get("messages") or ()
        turns = _turns(conversation)
        each, digests = _digests(messages)
        kept: list[int] = []
        # The messages sent before this conversation's first reply. A reply it recorded is always shown.
        opening = min(turns, default=len(messages))
        restated = next((count for count in range(opening, 0, -1) if digests[count - 1] in shown), 0)
        resumed = shown[digests[restated - 1]] if restated else None
        carries_on = not steps or resumed == len(steps)
        # The step showing the message before the current one, which a tool result answers.
        before = resumed
        context = (
            None
            if carries_on
            else "new conversation" if resumed is None else f"resumes the conversation as of step {resumed}"
        )
        for index, message in enumerate(messages):
            if index < restated:
                continue
            role = message.get("role")
            if restated < index < opening and each[index] in said and steps:
                # Sent after new context, as a compaction keeps recent messages after its summary.
                shown[digests[index]] = before = said[each[index]]
                kept.append(before)
                steps[-1].setdefault("annotations", {})["then_sent_again"] = _step_ranges(kept)
                continue
            not_run = _not_run_reason(harness, message.get("content")) if role == "user" else None
            if not_run and steps and steps[-1]["source"] == "agent":
                steps[-1].setdefault("annotations", {})["not_run"] = not_run
            # A tool result or terminal output is shown on the step it answers, and anything else on a new one.
            if role == "tool" and before and steps[before - 1]["source"] == "agent":
                results = steps[before - 1].setdefault("observation", {"results": []})["results"]
                results.append({"source_call_id": message.get("tool_call_id"), "content": message.get("content")})
                shown[digests[index]] = said[each[index]] = before
                continue
            shown[digests[index]] = said[each[index]] = before = len(steps) + 1
            answers_reply = (
                index > 0
                and messages[index - 1].get("role") == "assistant"
                and (index > restated or carries_on)
                and bool(steps)
                and steps[-1]["source"] == "agent"
            )
            if harness == TERMINUS_HARNESS and role == "user" and answers_reply:
                # Terminus has no tool messages: its next prompt is the terminal after the reply's commands.
                results = steps[-1].setdefault("observation", {"results": []})["results"]
                results.append({"content": message.get("content")})
                shown[digests[index]] = said[each[index]] = before = len(steps)
                continue
            step: dict[str, Any] = {
                "step_id": len(steps) + 1,
                "source": "agent" if role == "assistant" else role or "user",
                "message": message.get("content"),
            }
            if context is not None:
                step["annotations"] = {"context": context}
                context = None
            if role == "assistant":
                if index not in turns:
                    step.setdefault("annotations", {})["origin"] = "prompt, not a model turn"
                turn = turns.get(index, {})
                step["reasoning_content"] = (turn.get("metadata") or {}).get("reasoning")
                step["tool_calls"] = _tool_calls(message)
                step["metrics"] = dict(turn.get("usage") or {})
                if turn.get("stop_reason"):
                    step.setdefault("annotations", {})["stop_reason"] = turn["stop_reason"]
            steps.append(step)
    if harness == TERMINUS_HARNESS:
        for step in steps:
            # A reply the harness ran nothing from keeps its text: no command in it reached the terminal.
            if step["source"] == "agent" and "not_run" not in step.get("annotations", {}):
                reply = _terminus_reply(step["message"]) or {}
                step.setdefault("annotations", {}).update(reply.pop("annotations", {}))
                step.update(reply)
    usage = [step.get("metrics") or {} for step in steps]
    return {
        "schema_version": ATIF_SCHEMA_VERSION,
        **({"agent": {"name": harness}} if harness else {}),
        "steps": steps,
        "final_metrics": {
            "total_prompt_tokens": sum(used.get("prompt_tokens") or 0 for used in usage),
            "total_completion_tokens": sum(used.get("completion_tokens") or 0 for used in usage),
        },
    }
