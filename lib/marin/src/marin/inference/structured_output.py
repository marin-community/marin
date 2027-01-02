# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed structured outputs for OpenAI-compatible chat completions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

OutputT = TypeVar("OutputT", bound=BaseModel)

# JSON Schema ``format`` values this deployment's guided-decoding backend can compile. It rejects the
# whole schema on any other value, so a single ``base64`` or ``date-time`` field turned every request in
# a task into an HTTP 400. Pydantic still validates the real type client-side, so dropping the hint costs
# guidance, not correctness.
GRAMMAR_SAFE_FORMATS: frozenset[str] = frozenset()
_UNSUPPORTED_KEYS = ("format",)


def sanitize_json_schema(schema: Any) -> Any:
    """Return ``schema`` with the ``format`` values the grammar backend cannot compile removed."""
    if isinstance(schema, dict):
        return {
            key: sanitize_json_schema(value)
            for key, value in schema.items()
            if not (key in _UNSUPPORTED_KEYS and isinstance(value, str) and value not in GRAMMAR_SAFE_FORMATS)
        }
    if isinstance(schema, list):
        return [sanitize_json_schema(item) for item in schema]
    return schema


def sanitize_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return tool definitions with every function's parameter schema made compilable."""
    sanitized = []
    for tool in tools:
        function = tool.get("function")
        if not isinstance(function, dict) or "parameters" not in function:
            sanitized.append(tool)
            continue
        sanitized.append({**tool, "function": {**function, "parameters": sanitize_json_schema(function["parameters"])}})
    return sanitized


def sole_tool_arguments(response_body: dict[str, Any], tool_name: str) -> str:
    """Return the JSON arguments from the sole matching function call."""

    message = response_body["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    if len(calls) != 1 or calls[0]["function"]["name"] != tool_name:
        raise ValueError(f"expected exactly one {tool_name} tool call")
    return calls[0]["function"]["arguments"]


@dataclass(frozen=True)
class StructuredTool(Generic[OutputT]):
    """A strict function tool whose arguments are validated by a Pydantic model."""

    name: str
    description: str
    output_type: type[OutputT]

    def definition(self) -> dict[str, object]:
        parameters = sanitize_json_schema(self.output_type.model_json_schema())
        parameters.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "strict": True,
                "parameters": parameters,
            },
        }

    def request_fields(self) -> dict[str, object]:
        """Return fields that require exactly one call to this tool."""

        return {
            "tools": [self.definition()],
            "tool_choice": {"type": "function", "function": {"name": self.name}},
            "parallel_tool_calls": False,
        }

    def parse(self, response_body: dict[str, Any]) -> OutputT:
        """Parse the sole matching function call from a chat-completion response."""

        return self.output_type.model_validate_json(sole_tool_arguments(response_body, self.name))
