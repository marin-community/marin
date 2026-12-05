# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from marin.datakit.chat_render import render_chat_record

from experiments.post_training.pivot_sft.convert import (
    Defect,
    Source,
    chat_documents,
    responses_conversation,
    terminus_defect,
)


def terminus(commands: list[dict], task_complete: bool = False) -> str:
    return json.dumps({"analysis": "a", "plan": "p", "commands": commands, "task_complete": task_complete})


@pytest.mark.parametrize(
    ("content", "defect"),
    [
        # Ending the episode needs no keystrokes.
        (terminus([], task_complete=True), None),
        # Text after the JSON object does not make the action unparseable.
        (terminus([{"keystrokes": "make\n"}]) + "\nDone.", None),
        (terminus([]), Defect.WAIT_ONLY),
        (terminus([{"keystrokes": "\n", "duration": 30}]), Defect.WAIT_ONLY),
        ('{"analysis": "a", "commands": [', Defect.UNPARSEABLE_JSON),
        ("I will run ls.", Defect.NO_JSON),
        ("  ", Defect.EMPTY),
        # Braces inside reasoning are not the action.
        ("<think>try {x}</think>" + terminus([{"keystrokes": "ls\n"}]), None),
    ],
)
def test_terminus_defect(content, defect):
    assert terminus_defect(content) == defect


def tool(name: str) -> dict:
    return {"type": "function", "name": name, "description": "", "parameters": {"type": "object", "properties": {}}}


def call(name: str, call_id: str, arguments: str = "{}") -> dict:
    return {"type": "function_call", "name": name, "arguments": arguments, "call_id": call_id}


def swe_row(final_action: dict, observation: str = "print(1)") -> dict:
    return {
        "responses_create_params": {
            "tools": [tool("read_file")],
            "input": [
                {"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": "Fix the bug."},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Look at the file."}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Reading."}]},
                call("read_file", "c1", '{"path": "a.py"}'),
                {"type": "function_call_output", "call_id": "c1", "output": observation},
            ],
        },
        "expected_action": final_action,
        "pivot_reconstruction": {
            "component": "swe_pivot_v1",
            "trajectory_key": "t",
            "history_index": 0,
            "turn_index": 1,
        },
    }


def test_responses_conversation_folds_one_turn_per_assistant_step():
    conversation = responses_conversation(swe_row(call("read_file", "c2", '{"path": "b.py"}')))

    roles = [message["role"] for message in conversation.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    first = conversation.messages[2]
    assert (first["reasoning_content"], first["content"]) == ("Look at the file.", "Reading.")
    assert [c["id"] for c in first["tool_calls"]] == ["c1"]
    assert conversation.defects == []


@pytest.mark.parametrize("final_action", [call("delete_repo", "c2"), call("read_file", "c2", '["a.py"]')])
def test_responses_conversation_flags_unadvertised_tool_and_non_object_arguments(final_action):
    assert responses_conversation(swe_row(final_action)).defects == [Defect.BAD_TOOL_CALL]


def test_chat_documents_quarantine_control_tokens_in_tool_output():
    clean, stats = chat_documents(Source.SWE, iter([swe_row(call("read_file", "c2"))]))
    assert (len(clean), stats.quarantined) == (1, 0)

    dirty, stats = chat_documents(Source.SWE, iter([swe_row(call("read_file", "c2"), observation="x<|eot_id|>y")]))
    assert (dirty, stats.quarantined) == ([], 1)


def terminal_row(trajectory: str, turns: list[str], final: str) -> dict:
    items = [{"role": "user", "content": "Task: build the project."}]
    for turn in turns:
        items += [{"role": "assistant", "content": turn}, {"role": "user", "content": "New Terminal Output: ok"}]
    return {
        "responses_create_params": {"input": items},
        "expected_answer": final,
        "pivot_reconstruction": {
            "component": "terminal_pivot_v1",
            "trajectory_key": trajectory,
            "history_index": 0,
            "turn_index": len(turns),
        },
    }


def test_chat_documents_keep_longest_terminal_history_as_protocol_actions():
    run = terminus([{"keystrokes": "make\n"}]) + "\nDone."
    done = terminus([], task_complete=True)
    rows = [
        terminal_row("good", [], run),
        terminal_row("good", [run], done),
        # The wait-only turn sits mid-trajectory, so the whole trajectory goes.
        terminal_row("bad", [terminus([])], done),
    ]

    documents, stats = chat_documents(Source.TERMINAL, iter(rows))

    assert [d["source_id"] for d in documents] == ["terminal_pivot_v1/good/0"]
    text = render_chat_record(documents[0])["text"]
    assert text.count("<|start_header_id|>assistant<|end_header_id|>") == 2
    # Prose around the action is not trained on; only the command payload is.
    assert "Done." not in text
    assert (stats.histories, stats.dropped, stats.kept) == (2, 1, 1)
    assert stats.defective_turns_in_dropped == {Defect.WAIT_ONLY: 1}
