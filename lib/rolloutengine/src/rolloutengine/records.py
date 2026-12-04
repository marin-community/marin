# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Canonical projection between rolloutengine's in-memory records and rltypes.RolloutConversation."""

import json
import math
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import ValidationError
from pydantic_core import PydanticSerializationError, to_json
from rltypes.conversations import (
    ChatMessage,
    ModelGeneration,
    RolloutConversation,
    RolloutGrade,
    RolloutMessage,
    RolloutTokenUsage,
    RolloutToolCall,
    UnansweredRequest,
)

from rolloutengine.models import ConversationRecord, ModelRequest, ModelTurn, RolloutStep, TokenUsage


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


def unanswered_request_record(
    request: ModelRequest,
    *,
    context_rejected: bool = False,
    encode_options: Callable[[object], str] = rollout_json,
) -> UnansweredRequest:
    return UnansweredRequest(
        prompt_token_ids=None if request.prompt_token_ids is None else list(request.prompt_token_ids),
        request_options_json=encode_options(request.options),
        context_rejected=context_rejected,
    )


def rollout_conversation(
    item: ConversationRecord,
    *,
    attempt_id: str,
    rollout_id: str,
    conversation_index: int,
    step_grades: Callable[[RolloutStep], list[RolloutGrade]] | None = None,
    step_policy_steps: Callable[[RolloutStep], list[int | None] | None] | None = None,
    include_metadata: bool = False,
    encode_options: Callable[[object], str] = rollout_json,
) -> RolloutConversation:
    """Project an in-memory ConversationRecord into the canonical RolloutConversation schema."""
    initial_messages = item.messages[: item.steps[0].message_index] if item.steps else item.messages
    messages = [rollout_message_from_dict(message) for message in initial_messages]
    for step in item.steps:
        turn = step.turn
        usage = (
            None
            if turn.usage is None
            else RolloutTokenUsage(
                prompt_tokens=turn.usage.prompt_tokens,
                completion_tokens=turn.usage.completion_tokens,
            )
        )
        generation = ModelGeneration(
            prompt_token_ids=list(turn.prompt_token_ids),
            response_token_ids=list(turn.response_token_ids),
            request_options_json=encode_options(step.request_options),
            logprobs=None if turn.logprobs is None else list(turn.logprobs),
            response_policy_steps=None if step_policy_steps is None else step_policy_steps(step),
            stop_reason=turn.stop_reason,
            response_text=None if turn.text == turn.message.get("content") else turn.text,
            usage=usage,
            metadata_json=rollout_json(turn.metadata) if include_metadata and turn.metadata else None,
            grades=[] if step_grades is None else step_grades(step),
        )
        messages.append(rollout_message_from_dict(turn.message, generation))
        messages.extend(rollout_message_from_dict(message) for message in step.transition.observations)
    unanswered = (
        None
        if item.unanswered_request is None
        else unanswered_request_record(item.unanswered_request, encode_options=encode_options)
    )
    return RolloutConversation(
        attempt_id=attempt_id,
        rollout_id=rollout_id,
        conversation_index=conversation_index,
        messages=messages,
        unanswered_request=unanswered,
    )


def model_turn_from_message(entry: RolloutMessage) -> ModelTurn:
    """Reconstruct a ModelTurn from a generated RolloutMessage."""
    generation = entry.generation
    if generation is None:
        raise ValueError("RolloutMessage has no ModelGeneration")
    message = rollout_message_to_dict(entry)
    content = message.get("content")
    text = (
        generation.response_text
        if generation.response_text is not None
        else (content if isinstance(content, str) else "")
    )
    metadata = json.loads(generation.metadata_json) if generation.metadata_json is not None else {}
    usage = (
        TokenUsage(generation.usage.prompt_tokens, generation.usage.completion_tokens)
        if generation.usage is not None
        else None
    )
    return ModelTurn(
        message=message,
        prompt_token_ids=tuple(generation.prompt_token_ids),
        response_token_ids=tuple(generation.response_token_ids),
        logprobs=tuple(generation.logprobs) if generation.logprobs is not None else None,
        stop_reason=generation.stop_reason,
        text=text,
        metadata=metadata,
        usage=usage,
    )
