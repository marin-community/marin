# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Canonical wire message serialization and RolloutEngine turn conversion."""

import json
from dataclasses import asdict
from typing import Any

from rolloutengine.models import LENGTH_STOP_REASON, ModelTurn, TokenUsage

from taskforge.models import Completion, FinishReason, Message, Role

INVALID_ARGUMENTS_KEY = "invalid_arguments"


def replay_arguments(arguments: str) -> str:
    """Return ``arguments`` unchanged if it parses as a JSON object, else wrap it."""
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        parsed = None
    return arguments if isinstance(parsed, dict) else json.dumps({INVALID_ARGUMENTS_KEY: arguments})


def wire_message(message: Message) -> dict[str, Any]:
    """Serialize any ``Message`` to an OpenAI-compatible wire dict."""
    wire: dict[str, Any] = {"role": str(message.role), "content": message.content}
    if message.reasoning:
        wire["reasoning_content"] = message.reasoning
    if message.tool_call_id is not None:
        wire["tool_call_id"] = message.tool_call_id
    if message.tool_calls:
        wire["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in message.tool_calls
        ]
    return wire


def model_turn(completion: Completion) -> ModelTurn:
    """Convert a ``Completion`` into a messages-trace ``ModelTurn`` for RolloutEngine."""
    assistant = Message(Role.ASSISTANT, completion.content, completion.tool_calls, reasoning=completion.reasoning)
    stop = LENGTH_STOP_REASON if completion.finish_reason is FinishReason.LENGTH else str(completion.finish_reason)
    meta = {
        "usage": asdict(completion.usage),
        "finish_reason": str(completion.finish_reason),
        "wall_time": completion.wall_time,
        "ttft": completion.ttft,
        "retries": list(completion.retries),
    }
    usage = TokenUsage(completion.usage.prompt_tokens, completion.usage.completion_tokens)
    return ModelTurn(wire_message(assistant), (), (), None, stop, completion.content, meta, usage)
