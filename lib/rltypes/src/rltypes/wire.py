# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Wire-dict and legacy evidence codecs for rltypes.conversations."""

import json
import math
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError
from pydantic_core import PydanticSerializationError, to_json

from rltypes.conversations import (
    ChatMessage,
    ModelGeneration,
    RolloutConversation,
    RolloutMessage,
    RolloutTokenUsage,
    RolloutToolCall,
)


class _MalformedMessage(Exception):
    """Raised when a provider chat message dict does not match the structured schema."""


def _sanitize_non_finite(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _sanitize_non_finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_non_finite(v) for v in value]
    return value


def rollout_json(value: object) -> str:
    """Encode a JSON payload for Arrow storage with non-finite floats as null and surrogates escaped."""
    try:
        return to_json(value, inf_nan_mode="null", fallback=None).decode("utf-8")
    except PydanticSerializationError:
        # Preserve malformed provider text such as lone UTF-16 surrogates as JSON-escaped ASCII.
        return json.dumps(_sanitize_non_finite(value), ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _tool_call_from_dict(fields: Mapping[str, object]) -> RolloutToolCall:
    extra = dict(fields)
    call_id = extra.pop("id")
    raw_function = extra.pop("function")
    if not isinstance(raw_function, Mapping):
        raise _MalformedMessage("tool call function must be a mapping")
    function = dict(raw_function)
    name = function.pop("name")
    arguments = function.pop("arguments")
    return RolloutToolCall.model_validate(
        {
            "id": call_id,
            "name": name,
            "arguments_json": rollout_json(arguments),
            "attributes_json": rollout_json(extra) if extra else None,
            "function_attributes_json": rollout_json(function) if function else None,
        },
        strict=True,
    )


def _chat_message_from_dict(message: Mapping[str, object]) -> ChatMessage:
    attributes = dict(message)
    role = attributes.pop("role")
    content = content_json = None
    if "content" in attributes:
        match attributes.pop("content"):
            case str(value):
                # Arrow strings require UTF-8. Preserve malformed provider text in the raw message instead.
                value.encode("utf-8")
                content = value
            case value:
                content_json = rollout_json(value)
    reasoning_content: str | None = None
    if isinstance(attributes.get("reasoning_content"), str):
        value = attributes.pop("reasoning_content")
        assert isinstance(value, str)
        value.encode("utf-8")
        reasoning_content = value
    tool_call_id = attributes.get("tool_call_id")
    if tool_call_id is not None:
        del attributes["tool_call_id"]
    calls = attributes.get("tool_calls")
    tool_calls = None
    if calls is not None:
        del attributes["tool_calls"]
        if not isinstance(calls, list) or not all(isinstance(call, Mapping) for call in calls):
            raise _MalformedMessage("tool_calls must be a list of mappings")
        tool_calls = [_tool_call_from_dict(call) for call in calls]
    return ChatMessage.model_validate(
        {
            "role": role,
            "content": content,
            "content_json": content_json,
            "reasoning_content": reasoning_content,
            "tool_calls": tool_calls,
            "tool_call_id": tool_call_id,
            "attributes_json": rollout_json(attributes) if attributes else None,
        },
        strict=True,
    )


def rollout_message_from_dict(
    message: Mapping[str, object],
    generation: ModelGeneration | None = None,
) -> RolloutMessage:
    """Convert an OpenAI-style wire chat message dict into a RolloutMessage, keeping malformed payloads raw."""
    try:
        chat = _chat_message_from_dict(message)
    except (KeyError, _MalformedMessage, UnicodeEncodeError, ValidationError):
        return RolloutMessage(invalid_message_json=rollout_json(message), generation=generation)
    return RolloutMessage(message=chat, generation=generation)


def rollout_message_to_dict(entry: RolloutMessage) -> dict[str, Any]:
    """Reconstruct an OpenAI-style wire chat message dict from a RolloutMessage."""
    if entry.invalid_message_json is not None:
        return json.loads(entry.invalid_message_json)
    assert entry.message is not None
    chat = entry.message
    message: dict[str, Any] = json.loads(chat.attributes_json) if chat.attributes_json else {}
    message["role"] = chat.role
    if chat.content is not None:
        message["content"] = chat.content
    elif chat.content_json is not None:
        message["content"] = json.loads(chat.content_json)
    if chat.reasoning_content is not None:
        message["reasoning_content"] = chat.reasoning_content
    if chat.tool_call_id is not None:
        message["tool_call_id"] = chat.tool_call_id
    if chat.tool_calls is not None:
        calls: list[dict[str, Any]] = []
        for call in chat.tool_calls:
            wire_call: dict[str, Any] = json.loads(call.attributes_json) if call.attributes_json else {}
            function: dict[str, Any] = json.loads(call.function_attributes_json) if call.function_attributes_json else {}
            function["name"] = call.name
            function["arguments"] = json.loads(call.arguments_json)
            wire_call["id"] = call.id
            wire_call["function"] = function
            calls.append(wire_call)
        message["tool_calls"] = calls
    return message


def conversation_from_evidence(raw: Mapping[str, Any]) -> RolloutConversation:
    """Decode either a RolloutConversation or a legacy ConversationRecord evidence dict."""
    if "steps" not in raw:
        return RolloutConversation.model_validate(raw)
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
        raw_message = turn.get("message") or {}
        raw_text = turn.get("text")
        response_text = None if raw_text is None or raw_text == raw_message.get("content") else raw_text
        raw_logprobs = turn.get("logprobs")
        turns[index] = ModelGeneration(
            prompt_token_ids=list(turn.get("prompt_token_ids") or ()),
            response_token_ids=list(turn.get("response_token_ids") or ()),
            request_options_json=rollout_json(step.get("request_options") or {}),
            logprobs=None if raw_logprobs is None else list(raw_logprobs),
            stop_reason=turn.get("stop_reason") or "",
            response_text=response_text,
            usage=usage,
            metadata_json=rollout_json(metadata) if metadata else None,
        )
    messages = [
        rollout_message_from_dict(message, turns.get(index)) for index, message in enumerate(raw.get("messages") or ())
    ]
    return RolloutConversation(attempt_id="", rollout_id="", conversation_index=0, messages=messages)
