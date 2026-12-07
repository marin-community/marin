# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from marin.datakit.placeholder_arguments import has_placeholder_argument


def _message(role: str, text: str, **fields) -> dict:
    return {"role": role, "content": [{"type": "text", "text": text}], **fields}


def _call(arguments: dict | str, tool: str = "lookup") -> dict:
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return _message("assistant", text, channel="commentary", recipient=f"functions.{tool}")


def _chat(arguments: dict | str, user: str = "Please help.", system: str = "You are an agent.") -> list[dict]:
    return [_message("system", system), _message("user", user), _call(arguments)]


@pytest.mark.parametrize(
    "arguments",
    [
        # your_* and *_here fill-ins.
        {"api_key": "YOUR_API_KEY"},
        {"api_key": "your_api_key_here"},
        {"token": "ACCESS_TOKEN_HERE"},
        # Templates.
        {"token": "<ACCESS_TOKEN>"},
        {"name": "{{customer_name}}"},
        {"id": "[ORDER_ID]"},
        # Dummy digits, including a 555 phone number, a test card and an integer argument.
        {"code": "123456"},
        {"pin": "0000"},
        {"phone": "555-555-5555"},
        {"phone": "(555) 555-5555"},
        {"card": "4111111111111111"},
        {"ids": [7, 1234]},
        # Dummy words.
        {"value": "placeholder"},
        {"value": "dummy_value"},
        {"value": "TODO"},
        {"value": "N/A"},
        {"value": "REPLACE_WITH_ID"},
        # Example identities.
        {"name": "John Doe"},
        {"email": "user@example.com"},
        {"url": "https://example.com/report"},
        # Nested values.
        {"auth": {"credentials": ["sample_key"]}},
    ],
)
def test_ungrounded_placeholders_are_flagged(arguments):
    assert has_placeholder_argument(_chat(arguments))


@pytest.mark.parametrize(
    "arguments",
    [
        {"order_id": "A-77", "api_key": "sk-9f3k2", "count": 12},
        {"query": "keys", "limit": 123},
        # Stringified JSON is not a template.
        {"payload": '{"a": 1}'},
        # Black is a real color.
        {"background_color": "#000000"},
        {"fill.color": "000000"},
        # Over the 80-character cap.
        {"note": "your " + "x" * 80},
        # Booleans are not digit values.
        {"enabled": True},
    ],
)
def test_real_values_are_not_flagged(arguments):
    assert not has_placeholder_argument(_chat(arguments))


def test_all_zero_value_outside_a_color_argument_is_flagged():
    assert has_placeholder_argument(_chat({"account": "000000"}))


@pytest.mark.parametrize(
    ("user", "system", "arguments"),
    [
        ("My key is YOUR_API_KEY.", "", {"api_key": "your_api_key"}),
        ("", "Use the account John Doe for tests.", {"name": "john doe"}),
        # Digits match with separators removed.
        ("The code is 123 456.", "", {"code": "123456"}),
        ("Card 4111 1111 1111 1111 please.", "", {"card": "4111111111111111"}),
        ("Call me at 5555555555.", "", {"phone": "(555) 555-5555"}),
    ],
)
def test_values_in_user_or_system_text_are_grounded(user, system, arguments):
    assert not has_placeholder_argument(_chat(arguments, user=user, system=system))


def test_developer_message_grounds_a_value():
    messages = [_message("developer", "Test PIN: 0000"), _message("user", "Log in."), _call({"pin": "0000"})]

    assert not has_placeholder_argument(messages)


def test_system_text_grounds_an_earlier_call():
    messages = [_message("user", "Log in."), _call({"pin": "0000"}), _message("system", "Test PIN: 0000")]

    assert not has_placeholder_argument(messages)


def test_earlier_tool_text_grounds_a_value():
    messages = [
        _message("user", "Send it."),
        _message("tool", '{"code": "123-456"}', name="functions.request_code"),
        _call({"code": "123456"}, tool="verify"),
    ]

    assert not has_placeholder_argument(messages)


def test_later_user_text_does_not_ground_a_value():
    messages = [_message("user", "Send it."), _call({"code": "123456"}), _message("user", "The code is 123456.")]

    assert has_placeholder_argument(messages)


@pytest.mark.parametrize("arguments", ["not json", '["YOUR_API_KEY"]', '"YOUR_API_KEY"', "{"])
def test_invalid_or_non_object_arguments_are_skipped(arguments):
    assert not has_placeholder_argument(_chat(arguments))


def test_assistant_text_that_is_not_a_tool_call_is_ignored():
    messages = [_message("user", "Hi."), _message("assistant", json.dumps({"api_key": "YOUR_API_KEY"}), channel="final")]

    assert not has_placeholder_argument(messages)
