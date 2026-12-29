# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert OpenAI chat messages to typed conversation evidence."""

import json
from hashlib import sha256
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator
from verifyit.json_objects import unique_object

from taskcompendium.models import (
    IMAGE_URL_BLOCK,
    AssistantToolCalls,
    ConversationEvent,
    ConversationInput,
    ConversationToolCall,
    ConversationTrace,
    ImageEvidence,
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


class ChatFunction(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    name: str = Field(min_length=1)
    arguments: JsonValue

    @field_validator("arguments", mode="before")
    @classmethod
    def decode_arguments(cls, value: str) -> JsonValue:
        if not isinstance(value, str):
            raise ValueError("Provider tool arguments must be a JSON string")
        return json.loads(value, object_pairs_hook=unique_object)


class ChatToolCall(BaseModel):
    model_config = ConfigDict(strict=True)

    id: str = Field(min_length=1)
    type: Literal["function"]
    function: ChatFunction


class ChatAssistantMessage(BaseModel):
    model_config = ConfigDict(strict=True)

    role: Literal["assistant"]
    content: str | None = None
    tool_calls: list[ChatToolCall] | None = None


def _normalize_text_blocks(message: dict[str, Any]) -> dict[str, Any]:
    if isinstance(message.get("content"), list):
        return {**message, "content": message_text(message["content"])}
    return message


def assistant_message(message: dict[str, Any]) -> TextMessage | AssistantToolCalls:
    """Validate chat wire data and return protocol-independent submission evidence.

    Invalid JSON raises at this ingestion boundary. JSON arguments of the wrong
    shape remain evidence; execution and submission validation reject them.
    """
    validated = ChatAssistantMessage.model_validate(_normalize_text_blocks(message))
    if validated.tool_calls:
        return AssistantToolCalls(
            calls=tuple(
                ConversationToolCall(call_id=call.id, name=call.function.name, arguments=call.function.arguments)
                for call in validated.tool_calls
            ),
            content=validated.content,
        )
    # Reasoning-only provider responses have no answer, even when finish_reason is stop.
    # An empty final submission is valid evidence; the task grader decides its score.
    return TextMessage(role="assistant", content=validated.content or "")


def conversation_event(message: dict[str, Any]) -> ConversationEvent:
    """Convert one chat message to typed conversation evidence."""
    if message.get("role") == "assistant":
        return assistant_message(message)
    return _message_event(message)


def graded_conversation_event(message: dict[str, Any]) -> ConversationEvent:
    """Convert one provider transcript message, recording its image blocks as evidence.

    A grading attempt ingests the provider's raw transcript, where an image block is the only record of
    what the model observed, so the block's position and URL digest are kept as evidence.
    """
    if message.get("role") == "assistant":
        return assistant_message(message)
    content = message.get("content")
    if message.get("role") not in {"user", "tool"} or not isinstance(content, list):
        return _message_event(message)
    text, evidence = _split_image_blocks(content)
    if not evidence:
        return _message_event(message)
    return _message_event({**message, "content": message_text(text)}, evidence)


def _message_event(message: dict[str, Any], evidence: tuple[ImageEvidence, ...] = ()) -> ConversationEvent:
    message = _normalize_text_blocks(message)
    if message.get("role") == "tool":
        return ToolResult(call_id=message["tool_call_id"], content=message["content"], image_evidence=evidence)
    return TextMessage.model_validate({**message, "image_evidence": evidence})


def _split_image_blocks(blocks: list[Any]) -> tuple[list[Any], tuple[ImageEvidence, ...]]:
    """Separate image blocks from the text blocks of one message's content."""
    text: list[Any] = []
    evidence: list[ImageEvidence] = []
    for index, block in enumerate(blocks):
        if block.get("type") != IMAGE_URL_BLOCK:
            text.append(block)
            continue
        url = block["image_url"]["url"]
        if not isinstance(url, str) or not url:
            raise ValueError("Image evidence requires an image URL")
        evidence.append(ImageEvidence(block_index=index, url_sha256=sha256(url.encode()).hexdigest()))
    return text, tuple(evidence)


def _conversation_events(messages: list[dict[str, Any]]) -> tuple[ConversationEvent, ...]:
    return tuple(conversation_event(message) for message in messages)


def chat_input(messages: list[dict[str, Any]]) -> ConversationInput:
    """Normalize a public task prefix before model inference."""
    return ConversationInput(events=_conversation_events(messages))


def chat_conversation(messages: list[dict[str, Any]]) -> ConversationTrace:
    """Normalize a complete chat transcript for a TaskCompendium verifier."""
    return ConversationTrace(events=_conversation_events(messages))
