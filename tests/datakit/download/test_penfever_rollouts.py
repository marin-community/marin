# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from marin.datakit.chat_normalize import _normalize_chat_record, validate_chat_messages
from marin.datakit.chat_render import render_chat_record
from marin.datakit.download import penfever_rollouts
from marin.datakit.download.opencode import opencode_conversation, opencode_protocol_messages
from marin.datakit.download.penfever_rollouts import (
    PenfeverRollout,
    fenced_conversation_messages,
    is_training_record,
    row_to_chat_doc,
)
from marin.datakit.download.rollout_transforms import openai_chat_document, openai_chat_messages
from marin.datakit.download.terminus import TerminusParseMode, ThinkTokens, terminus_protocol_messages


def _dataset(cohort: str) -> PenfeverRollout:
    return PenfeverRollout(
        cohort_name=cohort,
        teacher="teacher",
        task_source="task",
        hf_dataset_id="test/penfever",
        revision="abc123",
    )


@pytest.mark.parametrize("prompts", [None, [], [[]]])
def test_opencode_filters_rows_without_recorded_initial_prompt(prompts):
    transform = row_to_chat_doc(_dataset("qwen35-122b-131k-opencode"))
    row = {
        "conversations": [{"role": "user", "content": ""}, {"role": "assistant", "content": "Done."}],
        "prompt_token_ids": prompts,
        "instruction": "The displayed instruction cannot recover the served prompt.",
    }
    assert transform(row) == []


@pytest.mark.parametrize("cohort", ["minimax-m27-131k", "qwen35-122b-32k"])
def test_terminal_protocol_keeps_json_responses_and_observations(cohort):
    transform = row_to_chat_doc(_dataset(cohort))
    [document] = transform(
        {
            "conversations": [
                {
                    "role": "user",
                    "content": (
                        "Respond with JSON containing analysis, plan, commands, and task_complete.\n\n"
                        "Task Description:\nFix the code."
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        '<think>Inspect {"commands": []} as an example first.</think>\nI will inspect it now.\n'
                        '{"analysis":"duplicate","plan":"duplicate",'
                        '"commands":[{"keystrokes":"ls\\n","duration":0.1}]}'
                    ),
                },
                {"role": "user", "content": "New Terminal Output:\nfile.py"},
                {
                    "role": "assistant",
                    "content": '{"analysis":"Done.","plan":"Stop.","commands":[],"task_complete":true}',
                },
            ],
            "result": "1.0",
        }
    )

    messages = document["messages"]
    assert messages[0]["content"][0]["text"] == (
        "Respond with JSON containing analysis, plan, commands, and task_complete.\n\n"
        "Task Description:\nFix the code."
    )
    assert [message["role"] for message in messages] == ["user", "assistant", "assistant", "user", "assistant"]
    assert messages[1]["channel"] == "analysis"
    assert messages[1]["content"] == [{"type": "text", "text": 'Inspect {"commands": []} as an example first.'}]
    assert [message["channel"] for message in messages if message["role"] == "assistant"] == [
        "analysis",
        "final",
        "final",
    ]
    assert json.loads(messages[2]["content"][0]["text"]) == {
        "analysis": "duplicate",
        "plan": "duplicate",
        "commands": [{"keystrokes": "ls\n", "duration": 0.1}],
    }
    assert messages[3]["content"] == [{"type": "text", "text": "New Terminal Output:\nfile.py"}]
    assert json.loads(messages[-1]["content"][0]["text"]) == {
        "analysis": "Done.",
        "plan": "Stop.",
        "commands": [],
        "task_complete": True,
    }
    assert "chat_template_kwargs" not in document
    normalized = _normalize_chat_record(document, "messages", "id")
    assert json.loads(normalized["chat_template_kwargs"])["enable_thinking"] is True
    rendered = render_chat_record(normalized)["text"]
    assert "Respond with JSON containing analysis, plan, commands, and task_complete." in rendered
    assert 'Inspect {"commands": []} as an example first.' in rendered
    assert '"task_complete": true' in rendered
    assert "<tool_call>" not in rendered
    assert "<tool_response" not in rendered


@pytest.mark.parametrize(
    "prefix",
    ["<think><think>Inspect.</think></think>", "<think>Inspect.", "<think>Inspect.</think><think>Check again.</think>"],
)
def test_terminal_protocol_quarantines_malformed_thinking(prefix):
    transform = row_to_chat_doc(_dataset("minimax-m27-131k"))
    assert (
        transform(
            {
                "conversations": [
                    {"role": "user", "content": "Inspect the file."},
                    {"role": "assistant", "content": prefix + '{"commands": [], "task_complete": true}'},
                ]
            }
        )
        == []
    )


def test_terminal_protocol_without_thinking_keeps_thinking_disabled():
    [document] = row_to_chat_doc(_dataset("glm52-terminus2"))(
        {
            "conversations": [
                {"role": "user", "content": "Write the answer file."},
                {
                    "role": "assistant",
                    "content": '{"analysis":"The answer is ready.","commands":[],"task_complete":true}',
                },
            ]
        }
    )
    normalized = _normalize_chat_record(document, "messages", "id")
    assert [message["channel"] for message in normalized["messages"] if message["role"] == "assistant"] == ["final"]
    assert json.loads(normalized["chat_template_kwargs"])["enable_thinking"] is False


def test_terminal_protocol_uses_source_thinking_delimiters():
    conversation = [
        {"role": "user", "content": "Inspect the file."},
        {"role": "assistant", "content": '[reasoning]Inspect first.[/reasoning]{"commands":[],"task_complete":true}'},
    ]
    messages = terminus_protocol_messages(
        conversation, ThinkTokens("[reasoning]", "[/reasoning]"), mode=TerminusParseMode.STRICT
    )
    assert messages is not None
    assert messages[-1]["reasoning_content"] == "Inspect first."


def test_opencode_protocol_matches_parallel_calls_to_separate_observations():
    tools = [
        {
            "type": "function",
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "offset": {"type": "number"}},
                "required": ["path"],
            },
        }
    ]
    converted = opencode_protocol_messages(
        [
            {"role": "user", "content": "Inspect both files."},
            {
                "role": "assistant",
                "content": (
                    '<tool_call>{"name":"read","arguments":{"path":"a.py","offset":10}}</tool_call>'
                    '<tool_call>{"name":"read","arguments":{"path":"b.py"}}</tool_call>'
                ),
            },
            {"role": "user", "content": "contents of a.py"},
            {"role": "user", "content": "contents of b.py"},
            {"role": "assistant", "content": "Both files are valid."},
        ],
        tools,
    )
    messages, metadata = converted
    document = openai_chat_document(messages, "test", **metadata)

    messages = document["messages"]
    assert [m["recipient"] for m in messages[1:3]] == ["functions.read", "functions.read"]
    assert [json.loads(m["content"][0]["text"])["path"] for m in messages[1:3]] == ["a.py", "b.py"]
    assert [m["content"][0]["text"] for m in messages[3:5]] == ["contents of a.py", "contents of b.py"]
    [tool] = json.loads(document["chat_template_kwargs"])["tools"]
    assert tool["parameters"]["properties"] == {"offset": {"type": "number"}, "path": {"type": "string"}}
    assert tool["parameters"]["required"] == ["path"]


def test_opencode_protocol_rejects_parallel_calls_with_missing_observations():
    tools = [
        {
            "type": "function",
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "offset": {"type": "number"}},
                "required": ["path"],
            },
        }
    ]

    converted = opencode_protocol_messages(
        [
            {"role": "user", "content": "Inspect both files."},
            {
                "role": "assistant",
                "content": (
                    '<tool_call>{"name":"read","arguments":{"path":"a.py"}}</tool_call>'
                    '<tool_call>{"name":"read","arguments":{"path":"b.py"}}</tool_call>'
                ),
            },
            {"role": "user", "content": "combined output"},
            {"role": "assistant", "content": "Both files are valid."},
        ],
        tools,
    )
    assert converted is None


def test_opencode_recovers_task_and_declared_tools_from_served_prompt():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file.",
                "parameters": {
                    "type": "object",
                    "properties": {"filePath": {"type": "string"}},
                    "required": ["filePath"],
                },
            },
        }
    ]
    prompt = (
        "<|im_start|>system\n<tools>\n"
        + json.dumps(tools[0])
        + "\n</tools>\n<IMPORTANT>Source tool syntax.</IMPORTANT>\n"
        "You are opencode. Follow the task.\n<|im_end|>\n"
        "<|im_start|>user\nFix the real task.<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )
    messages, recovered_tools = opencode_conversation(
        [{"role": "user", "content": ""}, {"role": "assistant", "content": "Done."}], prompt
    )
    assert messages[:2] == [
        {"role": "system", "content": "You are opencode. Follow the task.\n"},
        {"role": "user", "content": "Fix the real task."},
    ]
    assert recovered_tools == tools


@pytest.mark.parametrize("cohort", ["minimax-m27-131k", "qwen35-122b-32k"])
@pytest.mark.parametrize(
    "observation",
    ["<|start_think|>assistant", "<|eot_id|>assistant", "<tool_response>contents</tool_response>"],
)
def test_terminal_cohorts_quarantine_malformed_observations(cohort, observation):
    transform = row_to_chat_doc(_dataset(cohort))
    assert (
        transform(
            {
                "conversations": [
                    {"role": "user", "content": "Task Description:\nInspect the file."},
                    {
                        "role": "assistant",
                        "content": (
                            '{"analysis":"Inspect.","plan":"Read.",'
                            '"commands":[{"keystrokes":"cat file\\n","duration":0.1}]}'
                        ),
                    },
                    {"role": "user", "content": f"New Terminal Output:\n{observation}"},
                    {
                        "role": "assistant",
                        "content": '{"analysis":"Done.","plan":"Stop.","commands":[],"task_complete":true}',
                    },
                ]
            }
        )
        == []
    )


@pytest.mark.parametrize("reasoning", ["", "<think>Continue implementing.</think>\n"])
@pytest.mark.parametrize(
    "continuation",
    ["Implemented the function.", '<tool_call>{"name":"read","arguments":{"path":"a.py"}}</tool_call>'],
)
def test_opencode_continuation_placeholder_does_not_end_assistant_turn(reasoning, continuation):
    converted = opencode_protocol_messages(
        [
            {"role": "user", "content": "Implement the function."},
            {"role": "assistant", "content": reasoning + "(tool use)"},
            {"role": "assistant", "content": continuation},
        ],
        [{"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}],
    )
    messages, _ = converted
    chat = openai_chat_messages(messages)
    validate_chat_messages(chat)
    rendered = [message.to_dict() for message in chat]
    assert all(message["content"] != [{"type": "text", "text": "(tool use)"}] for message in rendered)
    if reasoning:
        assert rendered[1]["content"] == [{"type": "text", "text": "Continue implementing."}]
        assert rendered[1]["channel"] == "analysis"
    if continuation.startswith("<tool_call>"):
        assert rendered[-1]["recipient"] == "functions.read"
        assert json.loads(rendered[-1]["content"][0]["text"]) == {"path": "a.py"}
    else:
        assert rendered[-1]["content"] == [{"type": "text", "text": continuation}]
        assert rendered[-1]["channel"] == "final"


def test_opencode_keeps_terminal_placeholder_when_no_continuation_was_recorded():
    messages, _ = opencode_protocol_messages(
        [{"role": "user", "content": "Implement the function."}, {"role": "assistant", "content": "(tool use)"}],
        [],
    )
    assert messages[-1] == {"role": "assistant", "content": "(tool use)"}


def test_qwen_handoff_merges_user_requests_after_terminal_protocol_parsing():
    [document] = row_to_chat_doc(_dataset("qwen35-122b-32k"))(
        {
            "conversations": [
                {"role": "user", "content": "Task Description:\nWrite the workflow."},
                {
                    "role": "assistant",
                    "content": '{"analysis":"Done.","plan":"Stop.","commands":[],"task_complete":true}',
                },
                {"role": "user", "content": "Are you sure you want to mark the task as complete?"},
                {"role": "user", "content": "Summarize your work for the next agent."},
                {
                    "role": "assistant",
                    "content": '{"analysis":"The workflow is ready.","plan":"Stop.","commands":[],"task_complete":true}',
                },
            ]
        }
    )
    messages = document["messages"]
    users = [message for message in messages if message["role"] == "user"]
    assert len(users) == 2
    assert users[-1]["content"] == [
        {
            "type": "text",
            "text": "Are you sure you want to mark the task as complete?\n\nSummarize your work for the next agent.",
        }
    ]
    assert json.loads(messages[-1]["content"][0]["text"]) == {
        "analysis": "The workflow is ready.",
        "plan": "Stop.",
        "commands": [],
        "task_complete": True,
    }


def test_opencode_plain_conversation_partition_renders_its_own_messages():
    """A partition of the opencode cohort that carries no prompt ids and no wire protocol keeps
    its rows: the plain user/assistant turns are the conversation."""
    transform = row_to_chat_doc(_dataset("qwen35-122b-131k-opencode"))
    [document] = transform(
        {
            "conversations": [
                {"role": "user", "content": "Fix the failing test."},
                {"role": "assistant", "content": "Done."},
            ],
            "result": "passed",
        }
    )

    assert [message["role"] for message in document["messages"]] == ["user", "assistant"]
    assert document["messages"][0]["content"][0]["text"] == "Fix the failing test."


def test_opencode_empty_head_takes_the_prompt_the_row_recorded():
    """The conversation's head is empty and the row records the prompt it served."""
    conversations = [
        {"role": "user", "content": ""},
        {"role": "assistant", "content": '<tool_call>{"name": "bash", "arguments": {}}</tool_call>'},
        {"role": "user", "content": "(no output)"},
        {"role": "assistant", "content": "Done."},
    ]
    prompt = (
        "<|im_start|>system\nPreamble </IMPORTANT>\nHarness instructions\n<tools>\n"
        '{"type": "function", "function": {"name": "bash"}}\n'
        "</tools>\n<|im_end|>\n<|im_start|>user\nFix the test.\n<|im_end|>\n"
    )

    recovered, tools = opencode_conversation(conversations, prompt)

    assert recovered[1]["role"] == "user"
    assert recovered[1]["content"].strip() == "Fix the test."
    assert [tool["function"]["name"] for tool in tools] == ["bash"]


def test_opencode_unpaired_calls_keep_their_payload_as_text():
    """A conversation whose calls outnumber its observations keeps the calls as fenced text."""
    messages = fenced_conversation_messages(
        [
            {"role": "user", "content": ""},
            {"role": "user", "content": "Fix the test."},
            {
                "role": "assistant",
                "content": '<think>plan</think>\n<tool_call>{"name": "bash", "arguments": {}}</tool_call>',
            },
            {"role": "user", "content": "(no output)"},
        ]
    )

    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "Fix the test."
    assert "```tool_call" in messages[1]["content"]
    assert "<tool_call>" not in messages[1]["content"]


def test_fenced_conversation_becomes_one_alternating_training_record():
    """Leading assistant turns, adjacent assistant turns and a trailing observation are
    normalised into the one shape a training record may take."""
    messages = fenced_conversation_messages(
        [
            {"role": "assistant", "content": "orphan reply"},
            {"role": "user", "content": ""},
            {"role": "user", "content": "Fix the test."},
            {"role": "assistant", "content": '<tool_call>{"name": "bash", "arguments": {}}</tool_call>'},
            {"role": "assistant", "content": "Ran it."},
            {"role": "user", "content": "(no output)"},
            {"role": "assistant", "content": "Done."},
        ]
    )

    assert [message["role"] for message in messages] == ["user", "assistant", "user", "assistant"]
    assert messages[0]["content"] == "Fix the test."
    assert "```tool_call" in messages[1]["content"] and "Ran it." in messages[1]["content"]
    assert messages[3]["content"] == "Done."


def test_fenced_conversation_without_a_reply_renders_nothing():
    assert fenced_conversation_messages([{"role": "user", "content": "Fix it."}]) == []


def test_a_structured_rendering_that_is_not_a_training_record_is_fenced():
    """A parsed trace whose turns repeat or end on an observation is rendered as text instead."""
    assert is_training_record([{"role": "user", "content": "Fix it."}, {"role": "assistant", "content": "Done."}])
    assert not is_training_record(
        [
            {"role": "user", "content": "Fix it."},
            {"role": "assistant", "content": "Ran."},
            {"role": "assistant", "content": "Done."},
        ]
    )
    assert not is_training_record([{"role": "user", "content": ""}, {"role": "assistant", "content": "Done."}])
    assert not is_training_record([{"role": "user", "content": "Fix it."}, {"role": "user", "content": "obs"}])


def test_opencode_unpaired_trace_keeps_its_fenced_rendering(monkeypatch):
    """The fenced rendering is what reaches normalization, not the raw conversation it replaced."""
    tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
    recovered = [
        {"role": "system", "content": "Harness instructions."},
        {"role": "user", "content": "Fix the test."},
        {
            "role": "assistant",
            "content": '<think>plan</think>\n<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>',
        },
        {"role": "user", "content": "(no output)"},
        {"role": "assistant", "content": "Done."},
    ]
    monkeypatch.setattr(penfever_rollouts, "_opencode_conversation", lambda row: (recovered, tools))

    [document] = penfever_rollouts.row_to_chat_doc(_dataset("qwen35-122b-131k-opencode"))(
        {"conversations": [{"role": "user", "content": ""}], "prompt_token_ids": [[1, 2, 3]]}
    )

    roles = [message["role"] for message in document["messages"]]
    assert roles[0] == "user"
    assert roles[-1] == "assistant"
    assert document["messages"][0]["content"][0]["text"] == "Fix the test."
    assert json.loads(document["chat_template_kwargs"])["tools"] == tools
    _normalize_chat_record(document, "messages", "id")
