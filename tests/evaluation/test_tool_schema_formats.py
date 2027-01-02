# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tool schemas reach the grammar backend without a format value it cannot compile."""

from datetime import date, datetime

from marin.inference.structured_output import StructuredTool, sanitize_json_schema, sanitize_tools
from pydantic import BaseModel


class Envelope(BaseModel):
    sent_at: datetime
    day: date
    payload: bytes
    label: str


def test_nested_format_values_are_dropped_and_the_rest_survives():
    schema = {
        "type": "object",
        "properties": {
            "when": {"type": "string", "format": "date-time", "description": "start"},
            "blob": {"type": "string", "format": "base64"},
            "format": {"type": "string", "format": "uuid"},
            "labels": {"type": "array", "items": {"type": "string", "format": "uuid"}},
        },
        "required": ["when", "format"],
    }
    cleaned = sanitize_json_schema(schema)
    assert "format" not in cleaned["properties"]["when"]
    assert cleaned["properties"]["when"] == {"type": "string", "description": "start"}
    assert "format" not in cleaned["properties"]["blob"]
    assert cleaned["properties"]["format"] == {"type": "string"}
    assert "format" not in cleaned["properties"]["labels"]["items"]
    assert cleaned["required"] == ["when", "format"]
    assert schema["properties"]["when"]["format"] == "date-time", "the caller's schema is left alone"


def test_a_pydantic_tool_schema_carries_no_format_values():
    tool = StructuredTool(name="answer", description="Answer the task.", output_type=Envelope)
    parameters = tool.definition()["function"]["parameters"]
    assert "format" not in parameters["properties"]["sent_at"]
    assert "format" not in parameters["properties"]["payload"]
    assert parameters["properties"]["label"] == {"title": "Label", "type": "string"}


def test_tool_definitions_keep_everything_but_the_format():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "run",
                "parameters": {"type": "object", "properties": {"data": {"type": "string", "format": "base64"}}},
            },
        },
        {"type": "function", "function": {"name": "plain", "description": "no parameters"}},
    ]
    cleaned = sanitize_tools(tools)
    assert cleaned[0]["function"]["parameters"]["properties"]["data"] == {"type": "string"}
    assert cleaned[1] == tools[1]
    assert tools[0]["function"]["parameters"]["properties"]["data"]["format"] == "base64"
