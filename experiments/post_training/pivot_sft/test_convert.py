# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.post_training.pivot_sft.convert import Defect, Source, convert, responses_document, terminus_defect


def terminus(commands: list[dict], task_complete: bool = False) -> str:
    return json.dumps({"analysis": "a", "plan": "p", "commands": commands, "task_complete": task_complete})


@pytest.mark.parametrize(
    ("content", "defect"),
    [
        (terminus([{"keystrokes": "ls -la\n", "duration": 0.1}]), None),
        # Ending the episode needs no keystrokes.
        (terminus([], task_complete=True), None),
        # Text after the JSON object does not make the action unparseable.
        (terminus([{"keystrokes": "make\n"}]) + "\nDone.", None),
        (terminus([]), Defect.WAIT_ONLY),
        # A bare Enter only waits for the terminal too.
        (terminus([{"keystrokes": "\n", "duration": 30}]), Defect.WAIT_ONLY),
        ('{"analysis": "a", "commands": [', Defect.UNPARSEABLE_JSON),
        ("I will run ls.", Defect.NO_JSON),
        ("  ", Defect.EMPTY),
    ],
)
def test_terminus_defect(content, defect):
    assert terminus_defect(content) == defect


def tool(name: str) -> dict:
    return {"type": "function", "name": name, "description": "", "parameters": {"type": "object", "properties": {}}}


def call(name: str, call_id: str, arguments: str = "{}") -> dict:
    return {"type": "function_call", "name": name, "arguments": arguments, "call_id": call_id}


def swe_row(final_action: dict) -> dict:
    return {
        "responses_create_params": {
            "tools": [tool("read_file")],
            "input": [
                {"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": "Fix the bug."},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Look at the file."}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Reading."}]},
                call("read_file", "c1", '{"path": "a.py"}'),
                {"type": "function_call_output", "call_id": "c1", "output": "print(1)"},
            ],
        },
        "expected_action": final_action,
    }


def test_responses_document_folds_one_turn_per_assistant_step():
    document, defects = responses_document(swe_row(call("read_file", "c2", '{"path": "b.py"}')))

    roles = [message["role"] for message in document["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    first = document["messages"][2]
    assert (first["reasoning_content"], first["content"]) == ("Look at the file.", "Reading.")
    assert [c["id"] for c in first["tool_calls"]] == ["c1"]
    assert "reasoning_content" not in document["messages"][4]
    assert document["chat_template_kwargs"]["enable_thinking"] is True
    assert defects == []


@pytest.mark.parametrize("final_action", [call("delete_repo", "c2"), call("read_file", "c2", '["a.py"]')])
def test_responses_document_flags_unadvertised_tool_and_non_object_arguments(final_action):
    _, defects = responses_document(swe_row(final_action))
    assert defects == [Defect.BAD_TOOL_CALL]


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


def test_convert_keeps_each_trajectory_longest_history_and_drops_defective_ones():
    run = terminus([{"keystrokes": "make\n"}])
    done = terminus([], task_complete=True)
    rows = [
        terminal_row("good", [], run),
        terminal_row("good", [run], done),
        # The wait-only turn sits mid-trajectory, so the whole trajectory goes.
        terminal_row("bad", [terminus([])], done),
    ]

    documents, stats = convert(Source.TERMINAL, iter(rows))

    assert [d["id"] for d in documents] == ["terminal_pivot_v1/good/0"]
    assert sum(m["role"] == "assistant" for m in documents[0]["messages"]) == 2
    assert documents[0]["text"].count("<|start_header_id|>assistant<|end_header_id|>") == 2
    assert (stats["histories"], stats["dropped"], stats["kept"]) == (2, 1, 1)
    assert stats["defective_turns_in_dropped"] == {Defect.WAIT_ONLY: 1}
