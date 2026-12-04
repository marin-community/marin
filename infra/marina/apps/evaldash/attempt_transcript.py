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
from typing import Any

ATIF_SCHEMA_VERSION = "ATIF-v1.2"
TERMINUS_HARNESS = "terminus-2"
TERMINUS_COMMAND_TOOL = "bash_command"
MINI_SWE_HARNESS = "mini-swe-agent"
# How each harness opens its next prompt when it ran nothing from a reply, the reason shown for it,
# and where that prompt states the harness's own error.
REPLY_NOT_RUN = {
    TERMINUS_HARNESS: (
        (
            "Previous response had parsing errors:",
            "the harness could not parse this reply",
            # The parser's error, without the preview of the reply it appends.
            re.compile(r"^ERROR: (.*?)(?: \| Content(?: preview)?: .*)?$", re.MULTILINE),
        ),
        (
            "ERROR!! NONE of the actions you just requested were performed",
            "this reply ran past the output limit",
            re.compile(r"because you (exceeded [^.]*)\."),
        ),
    ),
    MINI_SWE_HARNESS: (
        ("Tool call error:", "this reply has no valid tool call", re.compile(r"<error>\s*(.*?)\s*</error>", re.DOTALL)),
    ),
}
_SENT_KEYS = ("role", "content", "tool_calls", "tool_call_id")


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


def _not_run(harness: object, answer: object) -> str | None:
    """Why the harness ran nothing from a reply, read from the prompt it sent next, or None if it ran."""
    if not isinstance(answer, str):
        return None
    for opening, reason, stated in REPLY_NOT_RUN.get(harness, ()):
        if answer.startswith(opening):
            error = stated.search(answer)
            return f"{reason} ({error.group(1)})" if error else reason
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


def _prefix_digests(messages: Sequence[Mapping[str, Any]]) -> list[bytes]:
    """A digest of each leading run of a conversation's messages, shortest first.

    A message counts by what it says, since a harness may add fields, such as the reply's reasoning,
    when it sends a message back.
    """
    digests = []
    running = hashlib.blake2b(digest_size=16)
    for message in messages:
        said = [message.get(key) for key in _SENT_KEYS]
        running.update(hashlib.blake2b(json.dumps(said, sort_keys=True).encode(), digest_size=16).digest())
        digests.append(running.digest())
    return digests


def attempt_trajectory(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Build the trajectory of an attempt's conversations from its evidence blob.

    Each assistant message becomes an agent step, carrying its turn's reasoning, token usage and stop
    reason when the model produced it. A tool message joins the agent step that called it; every
    other message is its own step.

    A harness starts a conversation whenever it opens a model session: one per request when it sends
    the whole history each time, or one per context handoff. Such a conversation opens with messages
    an earlier one already holds. Those appear once, and a conversation that does not simply carry on
    from the one before it says on its first step which earlier step its context resumes from.
    """
    steps: list[dict[str, Any]] = []
    prompt_tokens = completion_tokens = 0
    harness = (((evidence.get("item") or {}).get("operation") or {}).get("harness") or {}).get("kind")
    # The step that shows the last message of each leading run of messages seen so far.
    shown: dict[bytes, int] = {}
    for conversation in evidence.get("conversations") or ():
        messages = conversation.get("messages") or ()
        turns = _turns(conversation)
        digests = _prefix_digests(messages)
        restated = next((count for count in range(len(messages), 0, -1) if digests[count - 1] in shown), 0)
        resumed = shown[digests[restated - 1]] if restated else None
        carries_on = not steps or resumed == len(steps)
        context = (
            None
            if carries_on
            else "new conversation" if resumed is None else f"resumes the conversation as of step {resumed}"
        )
        for index, message in enumerate(messages):
            if index < restated:
                continue
            role = message.get("role")
            not_run = _not_run(harness, message.get("content")) if role == "user" else None
            if not_run and steps and steps[-1]["source"] == "agent":
                # The reply keeps its text: nothing read out of it reached the terminal.
                refused = steps[-1]
                if "extra" in refused:
                    refused.update(message=refused.pop("extra")["raw_message"], tool_calls=[])
                    refused.get("annotations", {}).pop("task_complete", None)
                refused.setdefault("annotations", {})["not_run"] = not_run
            # A tool result or terminal output is shown on the step it answers, and anything else on a new one.
            shown[digests[index]] = len(steps) + 1
            if role == "tool" and steps and steps[-1]["source"] == "agent":
                results = steps[-1].setdefault("observation", {"results": []})["results"]
                results.append({"source_call_id": message.get("tool_call_id"), "content": message.get("content")})
                shown[digests[index]] = len(steps)
                continue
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
                shown[digests[index]] = len(steps)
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
                usage = turn.get("usage") or {}
                prompt_tokens += usage.get("prompt_tokens") or 0
                completion_tokens += usage.get("completion_tokens") or 0
                step["reasoning_content"] = (turn.get("metadata") or {}).get("reasoning")
                step["tool_calls"] = _tool_calls(message)
                step["metrics"] = dict(usage)
                if turn.get("stop_reason"):
                    step.setdefault("annotations", {})["stop_reason"] = turn["stop_reason"]
                if harness == TERMINUS_HARNESS:
                    reply = _terminus_reply(message.get("content")) or {}
                    step.setdefault("annotations", {}).update(reply.pop("annotations", {}))
                    step.update(reply)
            steps.append(step)
    return {
        "schema_version": ATIF_SCHEMA_VERSION,
        **({"agent": {"name": harness}} if harness else {}),
        "steps": steps,
        "final_metrics": {"total_prompt_tokens": prompt_tokens, "total_completion_tokens": completion_tokens},
    }
