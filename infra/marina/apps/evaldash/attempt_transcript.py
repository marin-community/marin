# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A curated evaluation attempt's recorded conversation as an ATIF trajectory.

Curated runs keep each attempt's full exchange in an evidence blob, with the model's reasoning and
token usage on the turn that produced each reply. The sample viewer reads trajectories, so this
puts that evidence into the same shape as an agent run's.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rltypes.conversations import (
    ChatMessage,
    ModelGeneration,
    RolloutConversation,
    RolloutMessage,
    RolloutTokenUsage,
    RolloutToolCall,
)

ATIF_SCHEMA_VERSION = "ATIF-v1.2"


@dataclass(frozen=True)
class _DecodedMessage:
    role: str
    content: Any
    tool_call_id: str | None
    reasoning: str | None
    tool_calls: Sequence[RolloutToolCall]


def _parse_arguments(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, str):
        # Chat APIs carry arguments as JSON text; text that is not an object is kept as written.
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            parsed = None
        return parsed if isinstance(parsed, dict) else {"arguments": arguments}
    return arguments if isinstance(arguments, dict) else {"arguments": arguments}


def _tool_calls(calls: Sequence[RolloutToolCall]) -> list[dict[str, Any]]:
    """Convert typed RolloutToolCall entries into ATIF tool calls."""
    return [
        {
            "tool_call_id": call.id,
            "function_name": call.name,
            "arguments": _parse_arguments(json.loads(call.arguments_json)),
        }
        for call in calls
    ]


def _legacy_message(message: Mapping[str, Any], generation: ModelGeneration | None) -> RolloutMessage:
    role = message.get("role")
    if not isinstance(role, str) or not role:
        return RolloutMessage(invalid_message_json=json.dumps(message, ensure_ascii=True), generation=generation)
    raw_content = message.get("content")
    content = raw_content if isinstance(raw_content, str) else None
    content_json = json.dumps(raw_content) if raw_content is not None and not isinstance(raw_content, str) else None
    raw_reasoning = message.get("reasoning_content")
    reasoning_content = raw_reasoning if isinstance(raw_reasoning, str) else None
    raw_calls = message.get("tool_calls") or ()
    tool_calls = (
        [
            RolloutToolCall(
                id=str(call.get("id") or ""),
                name=str((call.get("function") or {}).get("name") or ""),
                arguments_json=json.dumps((call.get("function") or {}).get("arguments") or {}),
            )
            for call in raw_calls
        ]
        if raw_calls
        else None
    )
    return RolloutMessage(
        message=ChatMessage(
            role=role,
            content=content,
            content_json=content_json,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
            tool_call_id=message.get("tool_call_id"),
        ),
        generation=generation,
    )


def _legacy_conversation(raw: Mapping[str, Any]) -> RolloutConversation:
    """Convert a legacy ConversationRecord evidence dict into a typed RolloutConversation."""
    turns: dict[int, ModelGeneration] = {}
    for step in raw.get("steps") or ():
        index = step["message_index"] if "message_index" in step else len(step["messages"]) - 1
        turn = step.get("turn") or {}
        raw_usage = turn.get("usage")
        usage = (
            RolloutTokenUsage(
                prompt_tokens=raw_usage.get("prompt_tokens") or 0,
                completion_tokens=raw_usage.get("completion_tokens") or 0,
            )
            if raw_usage
            else None
        )
        metadata = turn.get("metadata") or {}
        turns[index] = ModelGeneration(
            prompt_token_ids=list(turn.get("prompt_token_ids") or ()),
            response_token_ids=list(turn.get("response_token_ids") or ()),
            request_options_json=json.dumps(step.get("request_options") or {}),
            stop_reason=turn.get("stop_reason") or "",
            usage=usage,
            metadata_json=json.dumps(metadata) if metadata else None,
        )
    messages = [_legacy_message(message, turns.get(index)) for index, message in enumerate(raw.get("messages") or ())]
    return RolloutConversation(attempt_id="", rollout_id="", conversation_index=0, messages=messages)


def _load_conversation(raw: Mapping[str, Any]) -> RolloutConversation:
    if "steps" in raw:
        return _legacy_conversation(raw)
    return RolloutConversation.model_validate(raw)


def _decode_message(entry: RolloutMessage) -> _DecodedMessage:
    if entry.message is None:
        raw_entry = json.loads(entry.invalid_message_json) if entry.invalid_message_json else None
        if isinstance(raw_entry, Mapping):
            return _DecodedMessage(
                role=raw_entry.get("role") or "user",
                content=raw_entry.get("content"),
                tool_call_id=raw_entry.get("tool_call_id"),
                reasoning=raw_entry.get("reasoning_content"),
                tool_calls=(),
            )
        return _DecodedMessage(role="user", content=raw_entry, tool_call_id=None, reasoning=None, tool_calls=())
    chat = entry.message
    content: Any = chat.content
    if content is None and chat.content_json is not None:
        content = json.loads(chat.content_json)
    return _DecodedMessage(
        role=chat.role,
        content=content,
        tool_call_id=chat.tool_call_id,
        reasoning=chat.reasoning_content,
        tool_calls=chat.tool_calls or (),
    )


def attempt_trajectory(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Build the trajectory of an attempt's conversations from its evidence blob.

    Each assistant message becomes an agent step, carrying its turn's reasoning, token usage and stop
    reason when the model produced it. A tool message joins the agent step that called it; every
    other message is its own step.
    """
    steps: list[dict[str, Any]] = []
    prompt_tokens = completion_tokens = 0
    for raw_conversation in evidence.get("conversations") or ():
        conversation = _load_conversation(raw_conversation)
        for entry in conversation.messages:
            decoded = _decode_message(entry)
            if decoded.role == "tool" and steps and steps[-1]["source"] == "agent":
                results = steps[-1].setdefault("observation", {"results": []})["results"]
                results.append({"source_call_id": decoded.tool_call_id, "content": decoded.content})
                continue
            step: dict[str, Any] = {
                "step_id": len(steps) + 1,
                "source": "agent" if decoded.role == "assistant" else decoded.role,
                "message": decoded.content,
            }
            if decoded.role == "assistant":
                generation = entry.generation
                usage = generation.usage if generation is not None else None
                metrics: dict[str, int] = {}
                if usage is not None:
                    prompt_tokens += usage.prompt_tokens
                    completion_tokens += usage.completion_tokens
                    metrics = {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens}
                reasoning = decoded.reasoning
                if reasoning is None and generation is not None and generation.metadata_json:
                    reasoning = json.loads(generation.metadata_json).get("reasoning")
                step["reasoning_content"] = reasoning
                step["tool_calls"] = _tool_calls(decoded.tool_calls)
                step["metrics"] = metrics
                if generation is not None and generation.stop_reason:
                    step["annotations"] = {"stop_reason": generation.stop_reason}
            steps.append(step)
    return {
        "schema_version": ATIF_SCHEMA_VERSION,
        "steps": steps,
        "final_metrics": {"total_prompt_tokens": prompt_tokens, "total_completion_tokens": completion_tokens},
    }
