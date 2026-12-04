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

from finestore.rl.rollouts import conversation_from_evidence, rollout_message_to_dict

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


def _tool_calls(calls: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for call in calls:
        function = call.get("function") or {}
        result.append(
            {
                "tool_call_id": call.get("id"),
                "function_name": function.get("name") or "",
                "arguments": _parse_arguments(function.get("arguments") or {}),
            }
        )
    return result


def attempt_trajectory(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Build the trajectory of an attempt's conversations from its evidence blob.

    Each assistant message becomes an agent step, carrying its turn's reasoning, token usage and stop
    reason when the model produced it. A tool message joins the agent step that called it; every
    other message is its own step.
    """
    steps: list[dict[str, Any]] = []
    prompt_tokens = completion_tokens = 0
    for raw_conversation in evidence.get("conversations") or ():
        conversation = conversation_from_evidence(raw_conversation)
        for entry in conversation.messages:
            raw_message = rollout_message_to_dict(entry)
            if not isinstance(raw_message, Mapping):
                steps.append({"step_id": len(steps) + 1, "source": "user", "message": raw_message})
                continue
            role = raw_message.get("role") or "user"
            content = raw_message.get("content")
            if role == "tool" and steps and steps[-1]["source"] == "agent":
                results = steps[-1].setdefault("observation", {"results": []})["results"]
                results.append({"source_call_id": raw_message.get("tool_call_id"), "content": content})
                continue
            step: dict[str, Any] = {
                "step_id": len(steps) + 1,
                "source": "agent" if role == "assistant" else role,
                "message": content,
            }
            if role == "assistant":
                generation = entry.generation
                usage = generation.usage if generation is not None else None
                metrics: dict[str, int] = {}
                if usage is not None:
                    prompt_tokens += usage.prompt_tokens
                    completion_tokens += usage.completion_tokens
                    metrics = {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens}
                reasoning = raw_message.get("reasoning_content")
                if reasoning is None and generation is not None and generation.metadata_json:
                    reasoning = json.loads(generation.metadata_json).get("reasoning")
                step["reasoning_content"] = reasoning
                step["tool_calls"] = _tool_calls(raw_message.get("tool_calls") or ())
                step["metrics"] = metrics
                if generation is not None and generation.stop_reason:
                    step["annotations"] = {"stop_reason": generation.stop_reason}
            steps.append(step)
    return {
        "schema_version": ATIF_SCHEMA_VERSION,
        "steps": steps,
        "final_metrics": {"total_prompt_tokens": prompt_tokens, "total_completion_tokens": completion_tokens},
    }
