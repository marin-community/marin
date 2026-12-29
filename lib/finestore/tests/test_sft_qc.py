# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior contracts for SFT content QC records and the deterministic PII scan."""

import json

import pytest
from finestore.rl.curation import Verdict
from finestore.sft_qc import (
    SFT_QC_CHECKS,
    SFT_QC_PANEL_SIZE,
    SftConversation,
    SftPiiKind,
    SftPiiScan,
    SftQcCheck,
    SftQcFinding,
    SftQcRecord,
    panel_sha256,
    pii_scan,
    scan_pii,
    verdict_for_counts,
)
from pydantic import ValidationError


def conversation(conversation_id: str, *contents: str) -> SftConversation:
    return SftConversation(
        conversation_id=conversation_id,
        messages=tuple(
            {"role": "user" if index % 2 == 0 else "assistant", "content": content}
            for index, content in enumerate(contents)
        ),
    )


def test_a_message_renders_its_text_parts_instead_of_their_json_container():
    conversation_with_parts = SftConversation(
        conversation_id="row-parts",
        messages=(
            {"role": "user", "content": [{"type": "text", "text": "list the files"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "two files"}, {"type": "image"}]},
        ),
    )
    assert conversation_with_parts.text.splitlines()[0] == "user: list the files"
    assert conversation_with_parts.text.splitlines()[1].startswith("assistant: two files")
    assert scan_pii([conversation_with_parts]) == []
    with_email = SftConversation(
        conversation_id="row-email",
        messages=({"role": "user", "content": [{"type": "text", "text": "mail me at a@example.com"}]},),
    )
    hits = scan_pii([with_email])
    assert hits and hits[0].kind is SftPiiKind.EMAIL


def record(**overrides) -> dict:
    payload = {
        "basis": "sample_floor",
        "judge_spec_id": "a" * 64,
        "judge_model": "reviewer",
        "population_size": 120,
        "sample_size": SFT_QC_PANEL_SIZE,
        "seed": 0,
        "sample_sha256": "b" * 64,
        "reviewed": 100,
        "inconclusive_count": 0,
        "issue_count": 0,
        "verdict": Verdict.GOOD.value,
        "checks": [check.value for check in SFT_QC_CHECKS],
        "findings": [],
    }
    payload.update(overrides)
    return payload


def test_a_complete_record_states_its_counts_and_verdict():
    assert SftQcRecord.model_validate(record()).verdict is Verdict.GOOD
    issues = record(
        issue_count=20,
        verdict=Verdict.SOME_ISSUES.value,
        findings=[
            {"conversation_id": f"row-{index}", "verdict": Verdict.SOME_ISSUES.value, "note": "truncated reply"}
            for index in range(20)
        ],
    )
    assert SftQcRecord.model_validate(issues).issue_count == 20
    # A source smaller than the floor is reviewed in full rather than held back.
    small = record(population_size=40, sample_size=40, reviewed=40)
    assert SftQcRecord.model_validate(small).sample_size == 40


def test_a_record_cannot_claim_more_issues_than_reviewed_conversations():
    findings = [
        {"conversation_id": f"row-{index}", "verdict": Verdict.BAD.value, "note": "unusable"} for index in range(96)
    ]
    with pytest.raises(ValidationError, match="cannot exceed the reviewed"):
        SftQcRecord.model_validate(
            record(
                reviewed=95,
                inconclusive_count=5,
                issue_count=96,
                verdict=Verdict.SOME_ISSUES.value,
                findings=findings,
            )
        )


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"sample_size": 99, "reviewed": 99}, "fixed floor"),
        ({"reviewed": 94, "inconclusive_count": 6}, "at least 95%"),
        ({"reviewed": 100, "inconclusive_count": 1}, "must cover the sample"),
        ({"issue_count": 1}, "must equal its per-conversation findings"),
        (
            {
                "issue_count": 2,
                "verdict": Verdict.SOME_ISSUES.value,
                "findings": [
                    {"conversation_id": "same", "verdict": Verdict.BAD.value, "note": "one"},
                    {"conversation_id": "same", "verdict": Verdict.BAD.value, "note": "two"},
                ],
            },
            "repeat a conversation",
        ),
        ({"verdict": Verdict.BAD.value}, "must follow from its reviewed issue counts"),
        ({"checks": [SftQcCheck.COHERENCE.value]}, "states the pinned content rubric exactly once"),
        ({"checks": [*[check.value for check in SFT_QC_CHECKS], "oracle"]}, "Input should be"),
        ({"basis": "census"}, "Input should be"),
    ],
)
def test_a_record_refuses_an_incomplete_panel(payload, message):
    with pytest.raises(ValidationError, match=message):
        SftQcRecord.model_validate(record(**payload))


def test_a_finding_states_a_non_good_verdict_with_the_reviewer_note():
    finding = SftQcFinding(conversation_id="row", verdict=Verdict.BAD, note="the reply is cut off")
    assert finding.model_dump(mode="json") == {
        "conversation_id": "row",
        "verdict": "bad",
        "note": "the reply is cut off",
    }
    with pytest.raises(ValidationError, match="owes a finding"):
        SftQcFinding(conversation_id="row", verdict=Verdict.GOOD, note="fine")


def test_verdict_follows_the_atlas_quality_boundaries():
    assert verdict_for_counts(100, 0) is Verdict.GOOD
    assert verdict_for_counts(10, 1) is Verdict.GOOD
    assert verdict_for_counts(100, 20) is Verdict.SOME_ISSUES
    assert verdict_for_counts(100, 50) is Verdict.BAD
    assert verdict_for_counts(0, 0) is Verdict.UNKNOWN


def test_the_panel_digest_names_the_sampled_conversations():
    assert panel_sha256(["b", "a"]) == panel_sha256(["a", "b"])
    assert panel_sha256(["a"]) != panel_sha256(["a", "b"])


def test_the_scan_reports_synthetic_personal_data_and_credentials():
    synthetic = {
        SftPiiKind.EMAIL: "write to maria.santos+fixture@example.com about it",
        SftPiiKind.PHONE: "call +1 415-555-0134 tomorrow",
        SftPiiKind.API_KEY: "export api_key=sk-fixture0000000000000000",
        SftPiiKind.PRIVATE_KEY_HEADER: "-----BEGIN OPENSSH PRIVATE KEY-----",
        SftPiiKind.SSN: "the record number is 123-45-6789",
    }
    scanned = conversation("row", *synthetic.values())
    hits = scan_pii([scanned])
    assert [(hit.kind, hit.message_index, hit.matches) for hit in hits] == [
        (kind, index, 1) for index, kind in enumerate(synthetic)
    ]
    assert all(hit.characters > 0 for hit in hits)
    # A published finding names where to look and never repeats what it found.
    published = json.dumps([hit.model_dump(mode="json") for hit in hits])
    for excerpt in ("maria.santos", "415-555-0134", "sk-fixture", "123-45-6789", "OPENSSH PRIVATE KEY"):
        assert excerpt not in published


def test_the_scan_ignores_ordinary_text_and_unformatted_numbers():
    clean = conversation(
        "row",
        "Solve 1234567890 + 42 and explain the answer.",
        "The sum is 1234567932; see the worked example.",
    )
    assert scan_pii([clean]) == []


def test_a_scan_is_deterministic_and_counts_its_hits_by_kind():
    conversations = [
        conversation("row-a", "mail a@example.com and b@example.org", "fine"),
        conversation("row-b", "see 555-867-5309"),
    ]
    first = pii_scan(2, conversations)
    assert first == pii_scan(2, conversations)
    assert first.sample_size == 2
    assert first.kind_counts == {SftPiiKind.EMAIL: 1, SftPiiKind.PHONE: 1}
    assert [(hit.conversation_id, hit.matches) for hit in first.hits] == [("row-a", 2), ("row-b", 1)]


def test_a_scan_refuses_a_ledger_that_disagrees_with_its_hits():
    hits = [{"kind": "email", "conversation_id": "row", "message_index": 0, "matches": 1, "characters": 5}]
    payload = {
        "population_size": SFT_QC_PANEL_SIZE,
        "sample_size": SFT_QC_PANEL_SIZE,
        "seed": 0,
        "sample_sha256": "c" * 64,
        "hits": hits,
        "kind_counts": {"email": 2},
    }
    with pytest.raises(ValidationError, match="kind counts must count the recorded hits"):
        SftPiiScan.model_validate(payload)
    payload["kind_counts"] = {"email": 1}
    payload["hits"] = [*hits, *hits]
    with pytest.raises(ValidationError, match="repeat a kind in one conversation message"):
        SftPiiScan.model_validate(payload)
