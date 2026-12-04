# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A curated evaluation attempt's recorded conversation as an ATIF trajectory.

Curated runs keep each attempt's full exchange in an evidence blob, with the model's reasoning and
token usage on the turn that produced each reply. The sample viewer reads trajectories, so this
puts that evidence into the same shape as an agent run's.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from finestore.rl.rollouts import RolloutConversation, conversation_from_evidence, rollout_message_to_chat
from rltypes.rollouts import ToolCall

ATIF_SCHEMA_VERSION = "ATIF-v1.2"


def _parse_arguments(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, str):
        # Chat APIs carry arguments as JSON text; text that is not an object is kept as written.
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            parsed = None
        return parsed if isinstance(parsed, dict) else {"arguments": arguments}
    return arguments if isinstance(arguments, dict) else {"arguments": arguments}


def _tool_calls(calls: Sequence[ToolCall]) -> list[dict[str, Any]]:
    return [
        {
            "tool_call_id": call.id,
            "function_name": call.name,
            "arguments": _parse_arguments(call.arguments or {}),
        }
        for call in calls
    ]


def conversations_trajectory(conversations: Sequence[RolloutConversation]) -> dict[str, Any]:
    """Build an ATIF trajectory from canonical FineStore RolloutConversation rows.

    Each assistant message becomes an agent step, carrying its turn's reasoning, token usage and stop
    reason when the model produced it. A tool message joins the agent step that called it; every
    other message is its own step.
    """
    steps: list[dict[str, Any]] = []
    agent_step_by_call_id: dict[str, dict[str, Any]] = {}
    prompt_tokens = completion_tokens = 0
    for conversation in conversations:
        for entry in conversation.messages:
            message = rollout_message_to_chat(entry)
            role = message.role or "user"
            content = message.content
            if role == "tool" and steps:
                target = agent_step_by_call_id.get(message.tool_call_id) if message.tool_call_id is not None else None
                if target is None and steps[-1]["source"] == "agent":
                    target = steps[-1]
                if target is not None:
                    results = target.setdefault("observation", {"results": []})["results"]
                    results.append({"source_call_id": message.tool_call_id, "content": content})
                    continue
            step: dict[str, Any] = {
                "step_id": len(steps) + 1,
                "source": "agent" if role == "assistant" else role,
                "message": content,
            }
            if message.tool_calls:
                for call in message.tool_calls:
                    agent_step_by_call_id[call.id] = step
            if role == "assistant":
                generation = entry.generation
                usage = generation.usage if generation is not None else None
                metrics: dict[str, int] = {}
                if usage is not None:
                    prompt_tokens += usage.prompt_tokens
                    completion_tokens += usage.completion_tokens
                    metrics = {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens}
                reasoning = message.reasoning_content
                if reasoning is None and generation is not None:
                    reasoning = generation.reasoning
                step["reasoning_content"] = reasoning
                step["tool_calls"] = _tool_calls(message.tool_calls or ())
                step["metrics"] = metrics
                if generation is not None and generation.stop_reason:
                    step["annotations"] = {"stop_reason": generation.stop_reason}
            steps.append(step)
    return {
        "schema_version": ATIF_SCHEMA_VERSION,
        "steps": steps,
        "final_metrics": {"total_prompt_tokens": prompt_tokens, "total_completion_tokens": completion_tokens},
    }


def attempt_trajectory(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Build the trajectory of an attempt's conversations from a legacy evidence blob."""
    return conversations_trajectory([conversation_from_evidence(raw) for raw in evidence.get("conversations") or ()])
