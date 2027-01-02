# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.licenses import LicenseCheckVerdict
from finestore.rl.model_licenses import (
    MODEL_LICENSE_REGISTRY_ISSUE,
    ModelLicenseDecision,
    ModelLicenseRecord,
    ModelLicenseRule,
    ModelUse,
    check_model_license_record,
    find_model_license,
)
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from marin.datakit.chat_normalize import ConvertedChatData, _normalize_chat_record, normalize_chat_source
from marin.datakit.chat_render import render_chat_record
from marin.datakit.download.commontraces import (
    COMMONTRACES_INDEX_SHA256,
    COMMONTRACES_REPOSITORY,
    COMMONTRACES_TEACHER_CATALOG,
    RAW_TRACE_SCHEMA,
    REGISTERABLE_COMMONTRACES_TEACHERS,
    SOURCE_CHAT_SCHEMA,
    CommonTracesSnapshotState,
    classify_commontraces_model,
    commontraces_teacher_is_registerable,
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


def _approved_license_record(model_id: str) -> ModelLicenseRecord:
    record = find_model_license(model_id)
    decision = ModelLicenseDecision(
        approved=True,
        who="coordinator",
        when="2026-12-28T00:00:00+00:00",
        model_id=record.model_id,
        scope=[ModelUse.SFT_TRACES],
        rationale="A person recorded one judgment for this model's SFT-trace use.",
        evidence_urls=["https://example.com/model-terms"],
        issue_url=MODEL_LICENSE_REGISTRY_ISSUE,
    )
    return record.model_copy(update={"decision": decision})


@pytest.mark.parametrize(
    ("raw_model", "expected_teacher"),
    [
        ("deepseek-v4.1-flash", "deepseek-v4.1-flash"),
        ("magpie-ct102/newapi-doescompute/qwen4-35b-a3b-128k", "qwen4-35b-a3b"),
        ("nemotron-3.5-super-vl-free", "nemotron-3.5-super-vl"),
        ("claude-opus-5-5", "anthropic-claude"),
        ("gpt-6.3-astra", "openai-gpt-codex"),
        ("gemini-4-neon-high", "google-gemini"),
        ("moonshotai/kimi-k3.1-pro", "moonshot-kimi"),
        ("step-5-preview", "stepfun-step-5"),
        ("glm-5.4", "zai-glm-5.3-5.4"),
        ("MiniMax-M3.1-Flash", "minimax-m2.7-m3-m4"),
        ("Qwen3.8-Flash-Next", "qwen3.8-flash-next"),
        ("magpie-ct102/minimax-code/DeepSeek-Flash", "excluded-ambiguous-deepseek-alias"),
        ("deepseek-flash", "excluded-ambiguous-deepseek-alias"),
        ("glm-flash", "excluded-ambiguous-glm-alias"),
        ("<synthetic>", "excluded-synthetic-placeholder"),
        (None, "excluded-synthetic-placeholder"),
        ("totally-unknown-new-model", "excluded-unidentified-stealth-router"),
    ],
)
def test_each_snapshot_model_string_names_one_licensed_teacher(raw_model: str | None, expected_teacher: str) -> None:
    spec = classify_commontraces_model(raw_model)
    assert spec.teacher_id == expected_teacher
    assert find_model_license(spec.teacher_id) is not None


@pytest.mark.parametrize(
    ("raw_model", "expected_verdict", "expected_rule"),
    [
        ("deepseek-v4.1-flash", LicenseCheckVerdict.PASS, ModelLicenseRule.PERMISSIVE),
        ("qwen4-35b-a3b", LicenseCheckVerdict.PASS, ModelLicenseRule.PERMISSIVE),
        ("nemotron-3.5-lightning-free", LicenseCheckVerdict.PASS, ModelLicenseRule.PERMISSIVE),
        ("claude-opus-5-5", LicenseCheckVerdict.ESCALATE, ModelLicenseRule.UNRESOLVED),
        ("moonshotai/kimi-k3.1-pro", LicenseCheckVerdict.ESCALATE, ModelLicenseRule.UNRESOLVED),
        ("glm-flash", LicenseCheckVerdict.ESCALATE, ModelLicenseRule.UNRESOLVED),
        ("totally-unknown-new-model", LicenseCheckVerdict.ESCALATE, ModelLicenseRule.UNRESOLVED),
    ],
)
def test_each_teacher_verdict_comes_from_its_shared_record(
    raw_model: str,
    expected_verdict: LicenseCheckVerdict,
    expected_rule: ModelLicenseRule,
) -> None:
    check = classify_commontraces_model(raw_model).license_check
    assert (check.verdict, check.rule_id) == (expected_verdict, expected_rule)
    assert check.use is ModelUse.SFT_TRACES


def test_every_withheld_teacher_stays_out_of_the_sft_sources() -> None:
    sources = all_sft_sources()
    for spec in REGISTERABLE_COMMONTRACES_TEACHERS.values():
        assert spec.source_name in sources
    withheld = {
        teacher_id: spec
        for teacher_id, spec in COMMONTRACES_TEACHER_CATALOG.items()
        if teacher_id not in REGISTERABLE_COMMONTRACES_TEACHERS
    }
    assert withheld
    for teacher_id, spec in withheld.items():
        assert spec.source_name not in sources
        with pytest.raises(ValueError, match="is not registerable"):
            download_commontraces_teacher_step(teacher_id)


def test_every_unresolved_teacher_escalates_and_stays_out_of_the_sources() -> None:
    sources = all_sft_sources()
    waiting = [
        spec
        for spec in COMMONTRACES_TEACHER_CATALOG.values()
        if spec.license_check.verdict is LicenseCheckVerdict.ESCALATE
    ]
    assert waiting
    for spec in waiting:
        assert spec.license_check.rule_id is ModelLicenseRule.UNRESOLVED
        assert spec.teacher_id not in REGISTERABLE_COMMONTRACES_TEACHERS
        assert spec.source_name not in sources
    for spec in COMMONTRACES_TEACHER_CATALOG.values():
        assert spec.license_check.verdict is not LicenseCheckVerdict.FAIL


def test_a_recorded_approval_registers_an_escalated_model_on_an_audited_snapshot() -> None:
    spec = COMMONTRACES_TEACHER_CATALOG["mistral-5"]
    audited = replace(spec, snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS)
    approval = check_model_license_record(_approved_license_record("mistral-5"), ModelUse.SFT_TRACES)
    assert (approval.verdict, approval.rule_id) == (LicenseCheckVerdict.PASS, ModelLicenseRule.RECORDED_APPROVAL)
    assert commontraces_teacher_is_registerable(audited, approval)
    assert not commontraces_teacher_is_registerable(audited, spec.license_check)
    assert not commontraces_teacher_is_registerable(spec, approval)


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


def test_row_to_chat_doc_rejects_an_assistant_turn_from_another_model() -> None:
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

    assert converted.counters["commontraces/chat/qwen3.8-27b/mixed_or_unresolved_model_filtered"] == 1
    assert result.counters["normalization"]["normalize_chat/records_validated"] == 1
    rows = [row for path in Path(result.main_output_dir).glob("*.parquet") for row in pq.read_table(path).to_pylist()]
    assert len(rows) == 1
    assert rows[0]["teacher"] == "qwen3.8-27b"
    assert rows[0]["source_id"] == "good1"

    source = all_sft_sources()["commontraces/qwen3.8-27b"]
    processed_step, _ = source.chat_steps
    [download_step] = processed_step.deps
    assert registered_download(source, COMMONTRACES_REPOSITORY, COMMONTRACES_INDEX_SHA256) is download_step
