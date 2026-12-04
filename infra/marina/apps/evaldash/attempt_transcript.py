# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A curated evaluation attempt's recorded conversation as an ATIF trajectory.

Curated runs keep each attempt's full exchange in an evidence blob, with the model's reasoning and
token usage on the turn that produced each reply. The sample viewer reads trajectories, so this
puts that evidence into the same shape as an agent run's.
"""

import json
from collections.abc import Mapping
from typing import Any

ATIF_SCHEMA_VERSION = "ATIF-v1.2"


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


def _turns(conversation: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    """Each recorded model turn by the index of the message it produced.

    Steps store ``message_index`` directly; older archived blobs repeated the conversation prefix
    in ``messages``, where the reply is the last entry. An assistant message with no turn came
    from the task's prompt.
    """
    return {
        step["message_index"] if "message_index" in step else len(step["messages"]) - 1: step.get("turn") or {}
        for step in conversation.get("steps") or ()
    }


def attempt_trajectory(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Build the trajectory of an attempt's conversations from its evidence blob.

    Each assistant message becomes an agent step, carrying its turn's reasoning, token usage and stop
    reason when the model produced it. A tool message joins the agent step that called it; every
    other message is its own step.
    """
    steps: list[dict[str, Any]] = []
    prompt_tokens = completion_tokens = 0
    for conversation in evidence.get("conversations") or ():
        messages = conversation.get("messages") or ()
        turns = _turns(conversation)
        for index, message in enumerate(messages):
            role = message.get("role")
            if role == "tool" and steps and steps[-1]["source"] == "agent":
                results = steps[-1].setdefault("observation", {"results": []})["results"]
                results.append({"source_call_id": message.get("tool_call_id"), "content": message.get("content")})
                continue
            step: dict[str, Any] = {
                "step_id": len(steps) + 1,
                "source": "agent" if role == "assistant" else role or "user",
                "message": message.get("content"),
            }
            if role == "assistant":
                turn = turns.get(index, {})
                usage = turn.get("usage") or {}
                prompt_tokens += usage.get("prompt_tokens") or 0
                completion_tokens += usage.get("completion_tokens") or 0
                step["reasoning_content"] = (turn.get("metadata") or {}).get("reasoning")
                step["tool_calls"] = _tool_calls(message)
                step["metrics"] = dict(usage)
                if turn.get("stop_reason"):
                    step["annotations"] = {"stop_reason": turn["stop_reason"]}
            steps.append(step)
    return {
        "schema_version": ATIF_SCHEMA_VERSION,
        "steps": steps,
        "final_metrics": {"total_prompt_tokens": prompt_tokens, "total_completion_tokens": completion_tokens},
    }
