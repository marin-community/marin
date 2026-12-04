# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert typed chat messages (or OpenAI wire dicts at ingestion) to conversation evidence."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from rltypes.rollouts import ChatMessage
from verifyit.json_objects import unique_object

from taskcompendium.models import (
    AssistantToolCalls,
    ConversationEvent,
    ConversationInput,
    ConversationToolCall,
    ConversationTrace,
    TextMessage,
    ToolResult,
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


def _decode_arguments(value: Any) -> Any:
    if not isinstance(value, str):
        raise ValueError("Provider tool arguments must be a JSON string")
    return json.loads(value, object_pairs_hook=unique_object)


def _normalized_content(content: Any) -> str | None:
    if content is None:
        return None
    if isinstance(content, list):
        return message_text(content)
    if not isinstance(content, str):
        raise ValueError("Message content must be a string, text blocks, or None")
    return content


def assistant_message(message: ChatMessage) -> TextMessage | AssistantToolCalls:
    """Validate an assistant ChatMessage and return protocol-independent submission evidence.

    Invalid JSON raises at this ingestion boundary. JSON arguments of the wrong
    shape remain evidence; execution and submission validation reject them.
    """
    if message.role != "assistant":
        raise ValueError(f"Expected assistant message, got role={message.role!r}")
    content = _normalized_content(message.content)
    if message.tool_calls:
        calls: list[ConversationToolCall] = []
        for call in message.tool_calls:
            if not call.id:
                raise ValueError("Tool call id must be non-empty")
            if call.type != "function":
                raise ValueError(f"Unsupported tool call type: {call.type!r}")
            if not call.name:
                raise ValueError("Tool call name must be non-empty")
            calls.append(
                ConversationToolCall(
                    call_id=call.id,
                    name=call.name,
                    arguments=_decode_arguments(call.arguments),
                )
            )
        return AssistantToolCalls(calls=tuple(calls), content=content)
    # Reasoning-only provider responses have no answer, even when finish_reason is stop.
    # An empty final submission is valid evidence; the task grader decides its score.
    return TextMessage(role="assistant", content=content or "")


def conversation_event(message: ChatMessage) -> ConversationEvent:
    """Convert one ChatMessage to typed conversation evidence."""
    if message.role == "assistant":
        return assistant_message(message)
    content = _normalized_content(message.content)
    if message.role == "tool":
        if message.tool_call_id is None or content is None:
            raise ValueError("Tool message requires tool_call_id and content")
        return ToolResult(call_id=message.tool_call_id, content=content)
    return TextMessage.model_validate({"role": message.role, "content": content})


def _conversation_events(messages: Sequence[Mapping[str, Any]]) -> tuple[ConversationEvent, ...]:
    return tuple(conversation_event(ChatMessage.from_wire_or_raw(message)) for message in messages)


def chat_input(messages: Sequence[Mapping[str, Any]]) -> ConversationInput:
    """Normalize a public task prefix before model inference."""
    return ConversationInput(events=_conversation_events(messages))


def chat_conversation(messages: Sequence[Mapping[str, Any]]) -> ConversationTrace:
    """Normalize a complete chat transcript for a TaskCompendium verifier."""
    return ConversationTrace(events=_conversation_events(messages))
