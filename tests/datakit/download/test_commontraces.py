# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from marin.datakit.chat_normalize import ConvertedChatData, _normalize_chat_record, normalize_chat_source
from marin.datakit.chat_render import render_chat_record
from marin.datakit.download.commontraces import (
    COMMONTRACES_INDEX_SHA256,
    COMMONTRACES_REPOSITORY,
    EMPTY_AFTER_PURITY_COMMONTRACES_TEACHERS,
    EXCLUDED_COMMONTRACES_TEACHERS,
    RAW_TRACE_SCHEMA,
    REGISTERABLE_COMMONTRACES_TEACHERS,
    SOURCE_CHAT_SCHEMA,
    TeacherLicenseVerdict,
    classify_commontraces_model,
    download_commontraces_teacher_step,
    row_to_chat_doc,
    transform_chat,
)
from marin.datakit.sft_sources import all_sft_sources
from marin.execution.artifact import read_artifact, write_artifact

from experiments.datakit.register_sft import registered_download


def _trace_jsonl(events: list[dict], *, model: str = "qwen3.8-27b", harness: str = "pi") -> str:
    header = {"type": "session", "harness": harness, "id": "sess-1", "name": "test", "model": model}
    return "\n".join(json.dumps(item) for item in [header, *events])


def _raw_row(
    trace_jsonl: str, *, row_id: str = "t1", teacher_id: str = "qwen3.8-27b", model: str = "qwen3.8-27b"
) -> dict:
    return {
        "id": row_id,
        "teacher_id": teacher_id,
        "model": model,
        "harness": "pi",
        "title": "example",
        "outcome": "worked",
        "steps": 4,
        "bytes": len(trace_jsonl),
        "url": f"https://commontraces.org/item/{row_id}",
        "file": f"https://files.commontraces.org/traces/00/{row_id}.jsonl.gz",
        "trace_jsonl": trace_jsonl,
    }


@pytest.mark.parametrize(
    ("raw_model", "expected_teacher", "expected_verdict"),
    [
        ("deepseek-v4.1-flash", "deepseek-v4.1-flash", TeacherLicenseVerdict.PERMISSIVE),
        ("magpie-ct102/newapi-doescompute/qwen4-35b-a3b-128k", "qwen4-35b-a3b", TeacherLicenseVerdict.PERMISSIVE),
        ("nemotron-3.5-super-vl-free", "nemotron-3.5-super-vl", TeacherLicenseVerdict.PERMISSIVE),
        ("claude-opus-5-5", "anthropic-claude", TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE),
        ("gpt-6.3-astra", "openai-gpt-codex", TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE),
        ("gemini-4-neon-high", "google-gemini", TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE),
        ("moonshotai/kimi-k3.1-pro", "moonshot-kimi", TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE),
        ("step-5-preview", "stepfun-step-5", TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE),
        ("glm-5.4", "zai-glm-5.3-5.4", TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE),
        ("MiniMax-M3.1-Flash", "minimax-m2.7-m3-m4", TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE),
        ("Qwen3.8-Flash-Next", "qwen3.8-flash-next", TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE),
        (
            "magpie-ct102/minimax-code/DeepSeek-Flash",
            "excluded-ambiguous-deepseek-alias",
            TeacherLicenseVerdict.EXCLUDED_LICENSE_MISSING,
        ),
        ("deepseek-flash", "excluded-ambiguous-deepseek-alias", TeacherLicenseVerdict.EXCLUDED_LICENSE_MISSING),
        ("glm-flash", "excluded-ambiguous-glm-alias", TeacherLicenseVerdict.EXCLUDED_LICENSE_MISSING),
        ("<synthetic>", "excluded-synthetic-placeholder", TeacherLicenseVerdict.EXCLUDED_LICENSE_MISSING),
        (None, "excluded-synthetic-placeholder", TeacherLicenseVerdict.EXCLUDED_LICENSE_MISSING),
        (
            "totally-unknown-new-model",
            "excluded-unidentified-stealth-router",
            TeacherLicenseVerdict.EXCLUDED_LICENSE_MISSING,
        ),
    ],
)
def test_classify_commontraces_model_enforces_license_policy(
    raw_model: str | None,
    expected_teacher: str,
    expected_verdict: TeacherLicenseVerdict,
) -> None:
    spec = classify_commontraces_model(raw_model)
    assert spec.teacher_id == expected_teacher
    assert spec.verdict is expected_verdict


def test_excluded_teachers_cannot_build_download_steps_or_enter_sft_sources() -> None:
    sources = all_sft_sources()
    for spec in REGISTERABLE_COMMONTRACES_TEACHERS.values():
        assert spec.source_name in sources
    for spec in EMPTY_AFTER_PURITY_COMMONTRACES_TEACHERS.values():
        assert spec.source_name not in sources
    for teacher_id, spec in EXCLUDED_COMMONTRACES_TEACHERS.items():
        assert spec.source_name not in sources
        with pytest.raises(ValueError, match="excluded or unknown"):
            download_commontraces_teacher_step(teacher_id)


def test_row_to_chat_doc_converts_reasoning_tools_and_renders() -> None:
    trace = _trace_jsonl(
        [
            {"type": "message", "message": {"role": "system", "content": "You are a coding agent."}},
            {"type": "message", "message": {"role": "user", "content": "Part one."}},
            {"type": "message", "message": {"role": "user", "content": "Part two."}},
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "content": "Checking files.",
                    "reasoningContent": "I should run shell first.",
                    "toolCalls": [
                        {
                            "id": "call_1",
                            "function": {"name": "shell", "arguments": json.dumps({"command": "ls", "timeout": 10})},
                        }
                    ],
                    "model": "qwen3.8-27b",
                },
            },
            {"type": "message", "message": {"role": "tool", "toolCallId": "call_1", "content": "README.md"}},
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "content": "Found README.md.",
                    "reasoningContent": "Done.",
                    "model": "qwen3.8-27b",
                },
            },
            # Trailing unanswered user prompt should be trimmed cleanly.
            {"type": "message", "message": {"role": "user", "content": "Aborted prompt"}},
        ]
    )
    [doc] = row_to_chat_doc(_raw_row(trace), teacher_id="qwen3.8-27b")
    kwargs = json.loads(doc["chat_template_kwargs"])
    assert kwargs["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "shell",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}},
                    "additionalProperties": True,
                },
            },
        }
    ]
    normalized = _normalize_chat_record(doc, "messages", "id")
    rendered = render_chat_record(normalized)["text"]
    assert "Part one.\n\nPart two." in rendered
    assert "I should run shell first." in rendered
    assert "Found README.md." in rendered
    assert "Aborted prompt" not in rendered


def test_row_to_chat_doc_rejects_mixed_or_non_permissive_assistant_turn() -> None:
    mixed_trace = _trace_jsonl(
        [
            {"type": "message", "message": {"role": "user", "content": "Fix the bug."}},
            {"type": "message", "message": {"role": "assistant", "content": "Checking.", "model": "qwen3.8-27b"}},
            {"type": "message", "message": {"role": "user", "content": "Continue."}},
            {"type": "message", "message": {"role": "assistant", "content": "Fixed.", "model": "claude-opus-5-5"}},
        ]
    )
    assert row_to_chat_doc(_raw_row(mixed_trace), teacher_id="qwen3.8-27b") == []


def test_row_to_chat_doc_quarantines_a_trace_whose_events_are_not_objects() -> None:
    header = json.dumps({"type": "session", "harness": "pi", "id": "sess-1", "name": "test", "model": "qwen3.8-27b"})
    user = json.dumps({"type": "message", "message": {"role": "user", "content": "Fix the bug."}})

    assert row_to_chat_doc(_raw_row("[1, 2]\n" + user), teacher_id="qwen3.8-27b") == []
    assert row_to_chat_doc(_raw_row("\n".join([header, user, "[1, 2]"])), teacher_id="qwen3.8-27b") == []


def test_row_to_chat_doc_filters_multimodal_and_control_tokens() -> None:
    multimodal = _trace_jsonl(
        [
            {
                "type": "message",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "See image"}, {"type": "image", "url": "x.png"}],
                },
            },
            {"type": "message", "message": {"role": "assistant", "content": "Looks good.", "model": "qwen3.8-27b"}},
        ]
    )
    control_token = _trace_jsonl(
        [
            {"type": "message", "message": {"role": "user", "content": "Echo <|eot_id|>"}},
            {"type": "message", "message": {"role": "assistant", "content": "No.", "model": "qwen3.8-27b"}},
        ]
    )
    assert row_to_chat_doc(_raw_row(multimodal), teacher_id="qwen3.8-27b") == []
    assert row_to_chat_doc(_raw_row(control_token), teacher_id="qwen3.8-27b") == []


def test_transform_chat_roundtrip_and_registered_download(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    good_trace = _trace_jsonl(
        [
            {"type": "message", "message": {"role": "user", "content": "Write fib."}},
            {
                "type": "message",
                "message": {"role": "assistant", "content": "def fib(n): return n", "model": "qwen3.8-27b"},
            },
        ]
    )
    bad_trace = _trace_jsonl(
        [
            {"type": "message", "message": {"role": "user", "content": "Hi"}},
            {"type": "message", "message": {"role": "assistant", "content": "Nope", "model": "gpt-6.3-astra"}},
        ]
    )
    table = pa.Table.from_pylist(
        [_raw_row(good_trace, row_id="good1"), _raw_row(bad_trace, row_id="bad1")],
        schema=RAW_TRACE_SCHEMA,
    )
    pq.write_table(table, input_dir / "traces.parquet")

    with set_current_client(LocalClient()):
        processed_dir = str(tmp_path / "processed")
        converted = transform_chat(str(input_dir), processed_dir, teacher_id="qwen3.8-27b")
        write_artifact(converted, processed_dir)
        normalized_dir = str(tmp_path / "normalized")
        result = normalize_chat_source(
            source=read_artifact(processed_dir, ConvertedChatData),
            output_path=normalized_dir,
            output_schema=SOURCE_CHAT_SCHEMA,
        )

    assert converted.counters["commontraces/chat/qwen3.8-27b/mixed_or_disallowed_teacher_filtered"] == 1
    assert result.counters["normalization"]["normalize_chat/records_validated"] == 1
    rows = [row for path in Path(result.main_output_dir).glob("*.parquet") for row in pq.read_table(path).to_pylist()]
    assert len(rows) == 1
    assert rows[0]["teacher"] == "qwen3.8-27b"
    assert rows[0]["source_id"] == "good1"

    source = all_sft_sources()["commontraces/qwen3.8-27b"]
    processed_step, _ = source.chat_steps
    [download_step] = processed_step.deps
    assert registered_download(source, COMMONTRACES_REPOSITORY, COMMONTRACES_INDEX_SHA256) is download_step
