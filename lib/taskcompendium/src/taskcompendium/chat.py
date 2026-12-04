# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Normalize typed chat messages (or OpenAI wire dicts at ingestion) to validated conversation evidence."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from rltypes.rollouts import ChatMessage, ToolCall

from taskcompendium.models import (
    TEXT_MESSAGE_ROLES,
    decode_json_value,
    validate_submission_trace,
    validate_task_prefix,
)

TEXT_BLOCKS = frozenset({"input_text", "output_text", "text"})


def message_text(content: Any) -> str:
    """Join text blocks, rejecting media rather than silently dropping their context."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError("Message content must be text or text blocks")
    if any(block.get("type") not in TEXT_BLOCKS for block in content):
        raise ValueError("Unsupported nontext message content")
    return "".join(block["text"] for block in content)


def _canonical_arguments(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("Provider tool arguments must be a JSON string")
    parsed = decode_json_value(value)
    return json.dumps(parsed, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _normalized_content(content: Any) -> str | None:
    if content is None:
        return None
    if isinstance(content, list):
        return message_text(content)
    if not isinstance(content, str):
        raise ValueError("Message content must be a string, text blocks, or None")
    return content


def assistant_message(message: ChatMessage) -> ChatMessage:
    """Validate an assistant ChatMessage and return canonical submission evidence.

    Invalid JSON raises at this ingestion boundary. JSON arguments of the wrong
    shape remain evidence; execution and submission validation reject them.
    """
    if message.role != "assistant":
        raise ValueError(f"Expected assistant message, got role={message.role!r}")
    content = _normalized_content(message.content)
    if message.tool_calls:
        calls: list[ToolCall] = []
        for call in message.tool_calls:
            if not call.id:
                raise ValueError("Tool call id must be non-empty")
            if call.type != "function":
                raise ValueError(f"Unsupported tool call type: {call.type!r}")
            if not call.name:
                raise ValueError("Tool call name must be non-empty")
            calls.append(ToolCall(id=call.id, name=call.name, arguments=_canonical_arguments(call.arguments)))
        return ChatMessage(role="assistant", content=content, tool_calls=tuple(calls))
    # Reasoning-only provider responses have no answer, even when finish_reason is stop.
    # An empty final submission is valid evidence; the task grader decides its score.
    return ChatMessage(role="assistant", content=content or "")


def conversation_message(message: ChatMessage) -> ChatMessage:
    """Normalize one ChatMessage to canonical conversation evidence."""
    if message.role == "assistant":
        return assistant_message(message)
    content = _normalized_content(message.content)
    if message.role == "tool":
        if not message.tool_call_id or content is None:
            raise ValueError("Tool message requires tool_call_id and content")
        return ChatMessage(role="tool", tool_call_id=message.tool_call_id, content=content)
    if message.role not in TEXT_MESSAGE_ROLES or content is None:
        raise ValueError("Conversation messages require a supported role and text content")
    return ChatMessage(role=message.role, content=content)


def _conversation_messages(messages: Sequence[Mapping[str, Any]]) -> tuple[ChatMessage, ...]:
    return tuple(conversation_message(ChatMessage.from_wire_or_raw(message)) for message in messages)


def chat_input(messages: Sequence[Mapping[str, Any]]) -> tuple[ChatMessage, ...]:
    """Normalize a public task prefix before model inference."""
    return validate_task_prefix(_conversation_messages(messages))


def chat_conversation(messages: Sequence[Mapping[str, Any]]) -> tuple[ChatMessage, ...]:
    """Normalize a complete chat transcript for a TaskCompendium verifier."""
    return validate_submission_trace(_conversation_messages(messages))
