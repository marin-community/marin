# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import MappingProxyType

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marin.datakit.chat_normalize import validate_chat_messages
from marin.datakit.chat_render import render_chat_record
from marin.datakit.download.goedel_prover_v3 import (
    AUDIT_DIRECTORY,
    EVAL_OVERLAP_KEYS,
    TRAIN_SPLIT_FILE,
    AuditLists,
    AuditRow,
    _convert_row_group,
    _guard_rejections,
    load_audit_lists,
    row_group_tasks,
    row_to_chat_doc,
    transform_chat,
)
from openai_harmony import Message

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The bash command to execute"}},
            "required": ["command"],
        },
    },
}
OBSERVATION = '{"returncode": 0, "output": "theorem T : True := by sorry"}'
READ_COMMAND = "cat /work/Main.lean"


def _message(role: str, content: str = "", reasoning: str = "", calls: list | None = None, call_id: str | None = None):
    return {
        "role": role,
        "content": content,
        "reasoning_content": reasoning,
        "tool_calls": calls,
        "loss": "all" if role == "assistant" else None,
        "tool_call_id": call_id,
    }


def _call(call_id: str, command: str) -> dict:
    return {"type": "function", "id": call_id, "function": {"name": "bash", "arguments": {"command": command}}}


def _row(messages: list[dict], *, summary: bool = False, key: str = "palomar/T.exists_proof") -> dict:
    return {
        "key": key,
        "task_id": "t-1",
        "run": "iter1-flash-short",
        "copy": 1,
        "segment": 0,
        "summary": summary,
        "tools": [BASH_TOOL],
        "messages": messages,
    }


def _audit_entry(row: dict, **overrides) -> AuditRow:
    fields = {"key": row["key"], "task_id": row["task_id"], "run": row["run"], "copy": row["copy"], "segment": 0}
    fields.update(overrides)
    return AuditRow(**fields)


def _audit(row: dict, row_index: int = 0, **overrides) -> AuditLists:
    return AuditLists(rows=MappingProxyType({row_index: _audit_entry(row, **overrides)}))


def _tool_trajectory() -> list[dict]:
    return [
        _message("system", "You are a Lean 4 theorem-proving assistant."),
        _message("user", "Prove `T` in Lean 4."),
        _message("assistant", "I will read the file.", "Read Main.lean first.", [_call("c1", READ_COMMAND)]),
        _message("tool", OBSERVATION, call_id="c1"),
        _message("assistant", "The proof is trivial.", "Use `trivial`."),
    ]


def test_trajectory_renders_reasoning_tool_call_and_observation():
    row = _row(_tool_trajectory())

    [doc] = row_to_chat_doc(row, iteration="iter1", row_index=0, audit=AuditLists(rows=MappingProxyType({})))
    validate_chat_messages([Message.from_dict(message) for message in doc["messages"]])
    rendered = render_chat_record(doc)["text"]

    assert doc["source_train_turns"] == [False, False, True, False, True]
    assert [message.get("channel") for message in doc["messages"]] == [
        None,
        None,
        "analysis",
        "commentary",
        "commentary",
        "commentary",
        "analysis",
        "final",
    ]
    assert "<|start_think|>Read Main.lean first.<|end_think|>I will read the file." in rendered
    assert f'<tool_response name="bash">{OBSERVATION}</tool_response>' in rendered
    assert '"command": "cat /work/Main.lean"' in rendered
    assert "<|start_think|>Use `trivial`.<|end_think|>The proof is trivial." in rendered


def test_answer_seeking_turn_stays_in_context_but_is_not_trained():
    row = _row(_tool_trajectory())
    audit = _audit(row, answer_seeking_turns=(2,))

    [doc] = row_to_chat_doc(row, iteration="iter1", row_index=0, audit=audit)
    rendered = render_chat_record(doc)["text"]

    assert doc["source_train_turns"] == [False, False, False, False, True]
    assert "Read Main.lean first." in rendered
    assert READ_COMMAND in rendered
    assert "<|start_think|>Use `trivial`.<|end_think|>The proof is trivial." in rendered


def test_summary_request_and_reply_leave_the_record_on_the_tool_call():
    row = _row(
        [
            _message("system", "You are a Lean 4 theorem-proving assistant."),
            _message("user", "Prove `T` in Lean 4."),
            _message("assistant", "I will read the file.", "Read Main.lean first.", [_call("c1", READ_COMMAND)]),
            _message("tool", OBSERVATION, call_id="c1"),
            _message("user", "Your context window is nearly full. Write the summary now."),
            _message("assistant", "I read Main.lean and planned the proof.", "Summarize the segment."),
        ],
        summary=True,
    )
    audit = _audit(row, drop_turns=(4, 5))

    [doc] = row_to_chat_doc(row, iteration="iter1", row_index=0, audit=audit)
    validate_chat_messages([Message.from_dict(message) for message in doc["messages"]])
    rendered = render_chat_record(doc)["text"]

    assert doc["source_train_turns"] == [False, False, True]
    assert doc["messages"][-1]["recipient"] == "functions.bash"
    assert "Your context window is nearly full" not in rendered
    assert "I read Main.lean and planned the proof." not in rendered
    assert OBSERVATION not in rendered


def test_eval_overlap_key_drops_the_whole_row():
    row = _row(_tool_trajectory(), key=sorted(EVAL_OVERLAP_KEYS)[0])
    audit = _audit(row, eval_name="miniF2F:imo_1984_p6")

    assert row_to_chat_doc(row, iteration="iter1", row_index=0, audit=audit) == []


def test_rejections_above_the_chat_health_limit_fail_the_conversion():
    _guard_rejections("iter1", rejected=1, total_rows=100)

    with pytest.raises(ValueError, match="health limit"):
        _guard_rejections("iter1", rejected=1, total_rows=3)


def _write_split(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "input" / "iter1" / TRAIN_SPLIT_FILE
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
    audit_dir = _audit_directory(tmp_path / "audit")
    (audit_dir / "eval_overlap.jsonl").write_text("")
    (audit_dir / "summary_turns.jsonl").write_text("")
    (audit_dir / "answer_seeking_turns.jsonl").write_text(
        json.dumps(
            {
                "iter": "iter1",
                "row": 0,
                "key": rows[0]["key"],
                "task_id": rows[0]["task_id"],
                "run": rows[0]["run"],
                "copy": rows[0]["copy"],
                "segment": rows[0]["segment"],
                "turn": 4,
                "kinds": ["net"],
            }
        )
        + "\n"
    )
    return tmp_path / "input"


def test_empty_conversation_fails_the_health_limit(tmp_path):
    input_path = _write_split(tmp_path, [_row(_tool_trajectory(), key="kept"), _row([], key="empty")])

    with pytest.raises(ValueError, match="health limit"):
        transform_chat(str(input_path), str(tmp_path / "audit"), str(tmp_path / "out"), iteration="iter1")


def test_retry_of_a_rejected_conversion_fails_again(tmp_path):
    markup = _row(
        [
            _message("system", "You are a Lean 4 theorem-proving assistant."),
            _message("user", "Prove `T` in Lean 4."),
            _message("assistant", "Retry.", "The last answer was cut off.", [_call("c1", "cat <<'PY'\n</think>\nPY")]),
            _message("tool", OBSERVATION, call_id="c1"),
            _message("assistant", "The proof is trivial.", "Use `trivial`."),
        ],
        key="markup",
    )
    input_path = _write_split(tmp_path, [_row(_tool_trajectory(), key="kept"), markup])

    for _ in range(2):
        with pytest.raises(ValueError, match="health limit"):
            transform_chat(str(input_path), str(tmp_path / "audit"), str(tmp_path / "out"), iteration="iter1")


def test_command_with_reasoning_markup_is_quarantined():
    row = _row(
        [
            _message("system", "You are a Lean 4 theorem-proving assistant."),
            _message("user", "Prove `T` in Lean 4."),
            _message(
                "assistant",
                "Retry.",
                "The last answer was cut off.",
                [_call("c1", "cat <<'PY'\nreturncode</think>\nPY")],
            ),
            _message("tool", OBSERVATION, call_id="c1"),
            _message("assistant", "The proof is trivial.", "Use `trivial`."),
        ]
    )

    assert row_to_chat_doc(row, iteration="iter1", row_index=0, audit=AuditLists(rows=MappingProxyType({}))) == []


def test_audit_entry_for_a_different_row_fails_the_conversion():
    row = _row(_tool_trajectory())
    audit = _audit(row, task_id="t-2")

    with pytest.raises(ValueError, match="task_id"):
        row_to_chat_doc(row, iteration="iter1", row_index=0, audit=audit)


def test_compaction_prompt_joins_the_previous_user_turn():
    row = _row(
        [
            _message("system", "You are a Lean 4 theorem-proving assistant."),
            _message("user", "Prove `T` in Lean 4."),
            _message("user", "[Context compacted] Your earlier work was replaced by this summary."),
            _message("assistant", "The proof is trivial.", "Use `trivial`."),
        ]
    )

    [doc] = row_to_chat_doc(row, iteration="iter1", row_index=0, audit=AuditLists(rows=MappingProxyType({})))
    users = [message for message in doc["messages"] if message["role"] == "user"]

    assert len(users) == 1
    assert "Prove `T` in Lean 4.\n\n[Context compacted]" in users[0]["content"][0]["text"]
    assert doc["source_train_turns"] == [False, False, True]


def _audit_directory(base: Path) -> Path:
    audit_dir = base / AUDIT_DIRECTORY
    audit_dir.mkdir(parents=True)
    return audit_dir


def test_audit_files_merge_into_one_row_entry(tmp_path):
    audit_dir = _audit_directory(tmp_path)
    identity = {
        "iter": "iter1",
        "row": 7,
        "key": "k",
        "task_id": "t-7",
        "run": "iter1-flash-long",
        "copy": 2,
        "segment": 1,
    }
    (audit_dir / "eval_overlap.jsonl").write_text(json.dumps({**identity, "eval": "miniF2F:imo_1984_p6"}) + "\n")
    (audit_dir / "summary_turns.jsonl").write_text(json.dumps({**identity, "drop_turns": [10, 11]}) + "\n")
    (audit_dir / "answer_seeking_turns.jsonl").write_text(
        json.dumps({**identity, "turn": 9, "kinds": ["net"]})
        + "\n"
        + json.dumps({**identity, "turn": 3, "kinds": ["benchmark"]})
        + "\n"
        + json.dumps({**identity, "iter": "iter2", "turn": 1})  # another iteration is not merged
        + "\n"
    )

    entry = load_audit_lists(str(tmp_path), "iter1").rows[7]

    assert (entry.key, entry.task_id, entry.run, entry.copy, entry.segment) == (
        "k",
        "t-7",
        "iter1-flash-long",
        2,
        1,
    )
    assert entry.eval_name == "miniF2F:imo_1984_p6"
    assert entry.drop_turns == (10, 11)
    assert entry.answer_seeking_turns == (3, 9)


def test_row_group_tasks_carry_the_audit_row_positions(tmp_path):
    kept = _row(_tool_trajectory(), key="kept")
    summarized = _row(
        [
            _message("system", "You are a Lean 4 theorem-proving assistant."),
            _message("user", "Prove `T` in Lean 4."),
            _message("assistant", "Read it.", "Read Main.lean first.", [_call("c1", READ_COMMAND)]),
            _message("tool", OBSERVATION, call_id="c1"),
            _message("user", "Write the summary now."),
            _message("assistant", "Summary."),
        ],
        summary=True,
        key="summarized",
    )
    path = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist([kept, kept, summarized]), path, row_group_size=2)
    audit_dir = _audit_directory(tmp_path / "audit")
    identity = {
        "iter": "iter1",
        "row": 2,
        "key": "summarized",
        "task_id": "t-1",
        "run": "iter1-flash-short",
        "copy": 1,
        "segment": 0,
    }
    (audit_dir / "eval_overlap.jsonl").write_text("")
    (audit_dir / "summary_turns.jsonl").write_text(json.dumps({**identity, "drop_turns": [4, 5]}) + "\n")
    (audit_dir / "answer_seeking_turns.jsonl").write_text("")
    tasks = row_group_tasks(str(path))

    assert [(task.start, task.rows) for task in tasks] == [(0, 2), (2, 1)]
    documents = [
        doc for task in tasks for doc in _convert_row_group(task, iteration="iter1", audit_path=str(tmp_path / "audit"))
    ]

    assert len(documents) == 3
    assert not any("Write the summary now." in json.dumps(doc["messages"]) for doc in documents)
    assert not any("Summary." in json.dumps(doc["messages"]) for doc in documents)
