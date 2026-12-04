# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from rltypes.rollouts import ChatMessage, ToolCall, chat_messages_from_wire, chat_messages_to_wire


def test_chat_message_round_trips_tool_calls_reasoning_extra_and_structured_content() -> None:
    wire = {
        "role": "assistant",
        "content": [{"type": "text", "text": "calling"}],
        "reasoning_content": "plan first",
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "bash", "arguments": '{"cmd": "ls"}', "strict": True},
                "index": 0,
            }
        ],
        "name": "solver",
    }
    message = ChatMessage.from_wire(wire)

    assert message == ChatMessage(
        role="assistant",
        content=[{"type": "text", "text": "calling"}],
        reasoning_content="plan first",
        tool_calls=(
            ToolCall(
                id="call-1",
                name="bash",
                arguments='{"cmd": "ls"}',
                type="function",
                extra={"index": 0},
                function_extra={"strict": True},
            ),
        ),
        extra={"name": "solver"},
    )
    assert message.to_wire() == wire


def test_tool_call_round_trips_with_or_without_type() -> None:
    without_type = {"id": "call-1", "function": {"name": "search", "arguments": "{}"}}
    parsed = ToolCall.from_wire(without_type)
    assert parsed.type is None
    assert parsed.to_wire() == without_type

    default_call = ToolCall(id="call-2", name="bash", arguments='{"cmd": "pwd"}')
    assert default_call.to_wire() == {
        "id": "call-2",
        "type": "function",
        "function": {"name": "bash", "arguments": '{"cmd": "pwd"}'},
    }


def test_chat_messages_wire_helpers_preserve_tool_results() -> None:
    wire_messages = [
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "call-1", "content": "ok"},
    ]
    parsed = chat_messages_from_wire(wire_messages)
    assert parsed == (
        ChatMessage(role="user", content="hi"),
        ChatMessage(role="tool", content="ok", tool_call_id="call-1"),
    )
    assert chat_messages_to_wire(parsed) == wire_messages


def test_chat_message_preserves_explicit_null_content_vs_omitted_content() -> None:
    with_null = {"role": "assistant", "content": None}
    omitted = {"role": "assistant"}

    parsed_null = ChatMessage.from_wire(with_null)
    parsed_omitted = ChatMessage.from_wire(omitted)

    assert parsed_null.content is None
    assert parsed_omitted.content is None
    assert parsed_null.to_wire() == with_null
    assert parsed_omitted.to_wire() == omitted


@pytest.mark.parametrize(
    "bad_wire",
    [
        {"content": "missing role"},
        {"role": "", "content": "empty role"},
        {"role": 123, "content": "non-string role"},
        {"role": "tool", "tool_call_id": 123, "content": "bad call id"},
        {"role": "assistant", "tool_calls": "not-a-list"},
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": "not-a-dict"}]},
    ],
)
def test_chat_message_from_wire_rejects_malformed_messages(bad_wire: dict) -> None:
    with pytest.raises((KeyError, ValueError)):
        ChatMessage.from_wire(bad_wire)
