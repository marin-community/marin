# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from rltypes.rollouts import ChatMessage, ToolCall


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
            },
            {"id": "call-2", "function": {"name": "search", "arguments": "{}"}},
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
            ToolCall(id="call-2", name="search", arguments="{}", type=None),
        ),
        extra={"name": "solver"},
    )
    assert message.to_wire() == wire


def test_chat_message_preserves_explicit_null_content_vs_omitted_content() -> None:
    with_null = {"role": "assistant", "content": None}
    omitted = {"role": "assistant"}

    parsed_null = ChatMessage.from_wire(with_null)
    parsed_omitted = ChatMessage.from_wire(omitted)

    assert parsed_null.content is None
    assert parsed_omitted.content is None
    assert parsed_null.to_wire() == with_null
    assert parsed_omitted.to_wire() == omitted

    tool_call_msg = ChatMessage(role="assistant", tool_calls=(ToolCall(id="c1", name="f", arguments="{}"),))
    assert tool_call_msg.to_wire() == {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
    }

    tool_call_msg = ChatMessage(role="assistant", tool_calls=(ToolCall(id="call-1", name="run", arguments="{}"),))
    assert tool_call_msg.to_wire() == {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "run", "arguments": "{}"}}],
    }

    tool_call_msg = ChatMessage(
        role="assistant",
        tool_calls=(ToolCall(id="call-1", name="bash", arguments="{}"),),
    )
    assert tool_call_msg.to_wire() == {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
    }
