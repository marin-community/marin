# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from marin.datakit.sft_conversion_artifacts import (
    PlaceholderArgument,
    drop_stale_json_warnings,
    placeholder_tool_arguments,
)

COMMAND = json.dumps({"analysis": "a", "plan": "p", "commands": [{"keystrokes": "ls\n"}], "task_complete": False})
TERMINAL = "root@box:/app# ls\nmain.py\nroot@box:/app#"


def _observation(*warnings: str) -> str:
    items = "\n".join(f"- {warning}" for warning in warnings)
    return f"Previous response had warnings:\nWARNINGS: {items}\n\n{TERMINAL}"


def _trace(observation: str, **assistant_fields) -> list[dict]:
    return [
        {"role": "user", "content": "Task: list files"},
        {"role": "assistant", "content": COMMAND, **assistant_fields},
        {"role": "user", "content": observation},
    ]


@pytest.mark.parametrize(
    ("observation", "assistant_fields", "expected"),
    [
        # Converted turn is bare JSON without reasoning: neither extra-text warning can hold.
        (_observation("Extra text detected before JSON object"), {}, TERMINAL),
        (
            _observation("Extra text detected before JSON object", "Extra text detected after JSON object"),
            {},
            TERMINAL,
        ),
        # Retained reasoning renders before the JSON, so the leading-text warning can still be true.
        (
            _observation("Extra text detected before JSON object", "Extra text detected after JSON object"),
            {"reasoning_content": "I should list the files."},
            _observation("Extra text detected before JSON object"),
        ),
        # Other diagnostics stay, mixed with a stale one.
        (
            _observation("Extra text detected before JSON object", "Field 'plan' should be a string"),
            {},
            _observation("Field 'plan' should be a string"),
        ),
    ],
)
def test_stale_extra_text_warnings_are_removed(observation, assistant_fields, expected):
    messages, rewritten = drop_stale_json_warnings(_trace(observation, **assistant_fields))

    assert messages[2]["content"] == expected
    assert rewritten == 1
    assert messages[:2] == _trace(observation, **assistant_fields)[:2]


@pytest.mark.parametrize(
    "messages",
    [
        # A parse error is a real failure of the previous response.
        _trace(f"ERROR: No valid JSON object found\n\n{TERMINAL}"),
        # Only non-stale warnings.
        _trace(_observation("Field 'plan' should be a string")),
        # The assistant content is not a bare JSON object, so the warning may be true.
        [
            {"role": "assistant", "content": f"Let me look.\n{COMMAND}"},
            {"role": "user", "content": _observation("Extra text detected before JSON object")},
        ],
        # A warning-shaped user turn that does not follow an assistant turn.
        [{"role": "user", "content": _observation("Extra text detected before JSON object")}],
    ],
)
def test_warnings_that_may_hold_are_kept(messages):
    repaired, rewritten = drop_stale_json_warnings(messages)

    assert repaired == messages
    assert rewritten == 0


def _call(arguments: dict, name: str = "lookup") -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}],
    }


@pytest.mark.parametrize(
    ("arguments", "path", "value"),
    [
        ({"api_key": "YOUR_API_KEY", "city": "Paris"}, "api_key", "YOUR_API_KEY"),
        ({"auth": {"key": "your_api_key_here"}}, "auth.key", "your_api_key_here"),
        ({"credentials": "your_amazon_api_key"}, "credentials", "your_amazon_api_key"),
        ({"token": "<ACCESS_TOKEN>"}, "token", "<ACCESS_TOKEN>"),
        ({"verification_code": "1234"}, "verification_code", "1234"),
        ({"ids": [7, 123456]}, "ids[1]", "123456"),
    ],
)
def test_explicit_placeholders_are_reported(arguments, path, value):
    messages = [{"role": "user", "content": "Get the weather in Paris."}, _call(arguments)]

    assert placeholder_tool_arguments(messages) == [PlaceholderArgument(1, "lookup", path, value)]


@pytest.mark.parametrize(
    ("context", "arguments"),
    [
        # The user supplied the value, so the call is grounded.
        ("My key is YOUR_API_KEY, use it.", {"api_key": "YOUR_API_KEY"}),
        ("The code you received is 1234.", {"verification_code": "1234"}),
        # A tool result supplied it.
        ("", {"order_id": "123456"}),
        # Real-looking values are not placeholders.
        ("Look up order A-77.", {"order_id": "A-77", "api_key": "sk-9f3k2", "count": 12}),
        ("Find keys.", {"query": "your keys", "limit": 123}),
    ],
)
def test_grounded_or_real_values_are_not_reported(context, arguments):
    messages = [
        {"role": "user", "content": context},
        {"role": "tool", "content": json.dumps({"order_id": "123456"})},
        _call(arguments),
    ]

    assert placeholder_tool_arguments(messages) == []


def test_placeholder_in_later_turn_is_not_grounded_by_its_own_response():
    messages = [
        {"role": "user", "content": "Send the report."},
        _call({"api_key": "YOUR_API_KEY"}, name="send"),
        {"role": "tool", "content": "error: invalid key YOUR_API_KEY"},
        _call({"api_key": "YOUR_API_KEY"}, name="send"),
    ]

    assert placeholder_tool_arguments(messages) == [PlaceholderArgument(1, "send", "api_key", "YOUR_API_KEY")]
