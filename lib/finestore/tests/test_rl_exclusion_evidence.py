# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exclusion evidence is always checkable: every kind carries its locating fields."""

import pytest
from finestore.rl.curation import SourceUse
from finestore.rl.lifecycle import LifecycleRow
from finestore.rl.status_taxonomy import (
    ExclusionClaim,
    ExclusionEvidence,
    ExclusionEvidenceKind,
    ExclusionReason,
    PendingClaim,
    PendingReason,
    SourceStatus,
    evidence_backing_findings,
)
from pydantic import ValidationError

SHA = "a" * 64


def test_receipt_refused_without_uri_and_sha256():
    with pytest.raises(ValidationError, match="a receipt requires its uri and payload sha256"):
        ExclusionEvidence(kind=ExclusionEvidenceKind.RECEIPT, message="sealed census")
    with pytest.raises(ValidationError, match="a receipt requires its uri and payload sha256"):
        ExclusionEvidence(kind=ExclusionEvidenceKind.RECEIPT, message="sealed census", uri="s3://bucket/receipt.json")


def test_receipt_refused_with_malformed_uri_or_sha():
    with pytest.raises(ValidationError):
        ExclusionEvidence(kind=ExclusionEvidenceKind.RECEIPT, message="m", uri="not-a-uri", sha256=SHA)
    with pytest.raises(ValidationError):
        ExclusionEvidence(kind=ExclusionEvidenceKind.RECEIPT, message="m", uri="s3://bucket/receipt.json", sha256="zz")


def test_issue_link_requires_a_github_issue_uri():
    with pytest.raises(ValidationError, match="an issue link requires a GitHub issue uri"):
        ExclusionEvidence(kind=ExclusionEvidenceKind.ISSUE_LINK, message="ruling")
    with pytest.raises(ValidationError, match="issue-link evidence must cite a GitHub issue"):
        ExclusionEvidence(kind=ExclusionEvidenceKind.ISSUE_LINK, message="ruling", uri="https://example.com/1")
    backed = ExclusionEvidence(
        kind=ExclusionEvidenceKind.ISSUE_LINK,
        message="ruling",
        uri="https://github.com/marin-community/marin/issues/11497",
    )
    assert backed.is_backed


def test_check_output_requires_the_producing_receipt_uri():
    with pytest.raises(ValidationError, match="a check output requires the uri"):
        ExclusionEvidence(kind=ExclusionEvidenceKind.CHECK_OUTPUT, message="census reports 100% missing")
    output = ExclusionEvidence(
        kind=ExclusionEvidenceKind.CHECK_OUTPUT, message="census reports 100% missing", uri="s3://bucket/log.json"
    )
    assert output.is_backed and output.sha256 is None
    pinned = ExclusionEvidence(
        kind=ExclusionEvidenceKind.CHECK_OUTPUT,
        message="census reports 100% missing",
        uri="s3://bucket/log.json",
        sha256=SHA,
    )
    assert pinned.is_backed


def test_missing_artifact_requires_the_expected_artifact():
    with pytest.raises(ValidationError, match="a missing-artifact claim requires the expected artifact"):
        ExclusionEvidence(kind=ExclusionEvidenceKind.MISSING_ARTIFACT, message="census absent")
    artifact = ExclusionEvidence(
        kind=ExclusionEvidenceKind.MISSING_ARTIFACT,
        message="census absent",
        expected="grading-census-receipt",
    )
    assert artifact.is_backed


def test_expected_artifact_refuses_free_text():
    with pytest.raises(ValidationError, match="must be a concrete URI or a canonical stage-artifact key"):
        ExclusionEvidence(
            kind=ExclusionEvidenceKind.MISSING_ARTIFACT,
            message="census absent",
            expected="the sealed grading census at this pin",
        )


def test_terminal_exclusions_refuse_promised_artifact_evidence():
    for kind, fields in (
        (ExclusionEvidenceKind.MISSING_ARTIFACT, {"expected": "overlap-receipt"}),
        (ExclusionEvidenceKind.CHECK_OUTPUT, {"uri": "s3://bucket/overlap.json"}),
    ):
        with pytest.raises(ValidationError, match="requires receipt or issue-link evidence"):
            ExclusionClaim.model_validate(
                {
                    "reason": "duplicate-of-source",
                    "evidence": {"kind": kind.value, "message": "ruled duplicate", **fields},
                }
            )
    backed = ExclusionClaim.model_validate(
        {
            "reason": "duplicate-of-source",
            "evidence": {
                "kind": ExclusionEvidenceKind.RECEIPT.value,
                "message": "ruled duplicate",
                "uri": "s3://bucket/overlap.json",
                "sha256": SHA,
            },
        }
    )
    assert backed.evidence.is_backed


def test_a_license_ban_cites_the_upstream_page_its_ruling_was_read_from():
    """A card ruling has no repair lane and no separate receipt; the page itself is the evidence."""
    claim = ExclusionClaim(
        reason=ExclusionReason.LICENSE_BAN,
        evidence=ExclusionEvidence(
            kind=ExclusionEvidenceKind.CHECK_OUTPUT,
            message="The pinned card declares CC-BY-NC-4.0, which the license policy rejects for training.",
            uri="https://huggingface.co/datasets/Org/source/tree/0123456789abcdef",
        ),
    )
    assert claim.evidence.is_backed
    with pytest.raises(ValidationError, match="requires receipt or issue-link evidence"):
        ExclusionClaim(
            reason=ExclusionReason.LICENSE_BAN,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.CHECK_OUTPUT, message="ruled banned", uri="s3://bucket/log.json"
            ),
        )


def test_note_is_no_longer_an_evidence_kind():
    with pytest.raises(ValidationError, match="Input should be 'receipt', 'check-output', 'issue-link'"):
        ExclusionEvidence.model_validate({"kind": "note", "message": "free text without a location"})


def test_valid_backed_claims_of_every_kind_parse():
    claims = [
        ExclusionClaim(
            reason=ExclusionReason.LICENSE_BAN,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT, message="ban", uri="s3://bucket/license.json", sha256=SHA
            ),
        ),
        ExclusionClaim(
            reason=ExclusionReason.GRADER_MISSING,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.CHECK_OUTPUT, message="no grader", uri="s3://bucket/census.json"
            ),
        ),
        ExclusionClaim(
            reason=ExclusionReason.GRADER_DEFECT,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.MISSING_ARTIFACT,
                message="defect",
                expected="grader-defect-remeasurement-receipt",
            ),
        ),
    ]
    assert all(claim.evidence.is_backed for claim in claims)
    pending = PendingClaim(
        reason=PendingReason.FILTRATION_INCOMPLETE,
        evidence=ExclusionEvidence(
            kind=ExclusionEvidenceKind.MISSING_ARTIFACT, message="pending", expected="admission-receipt"
        ),
    )
    assert pending.evidence.is_backed


def test_lifecycle_row_rejects_claims_without_backed_evidence():
    row = {
        "id": "Marin:fixture",
        "display_name": "Marin · fixture",
        "status": SourceStatus.EXCLUDED.value,
        "exclusion_claims": [],
        "owner": "repair-census",
    }
    with pytest.raises(ValidationError, match="Excluded lifecycle row requires typed Reasons"):
        LifecycleRow.model_validate(row)

    def claim_with(kind: str, **fields) -> dict:
        return {"reason": "grader-missing", "evidence": {"kind": kind, "message": "m", **fields}}

    for evidence in (
        claim_with("note"),
        claim_with("receipt", uri="s3://bucket/r.json"),
        claim_with("check-output"),
        claim_with("missing-artifact"),
    ):
        # Construction is already refused at the evidence level; the row validator
        # is the load-time net for rows assembled past field validation.
        with pytest.raises(ValidationError):
            LifecycleRow.model_validate({**row, "exclusion_claims": [evidence]})

    backed = LifecycleRow.model_validate(
        {
            **row,
            "exclusion_claims": [claim_with("receipt", uri="s3://bucket/r.json", sha256=SHA)],
            "intended_use": SourceUse.EVAL.value,
        }
    )
    assert backed.exclusion_claims[0].evidence.is_backed


def test_pending_row_rejects_unbacked_pending_claims():
    pending = {
        "id": "Marin:fixture",
        "display_name": "Marin · fixture",
        "status": SourceStatus.PENDING.value,
        "stage": "Measurements pending",
        "owner": "pending-sweep",
        "pending_claims": [
            {"reason": "examples-unmeasured", "evidence": {"kind": "check-output", "message": "projection None"}}
        ],
    }
    with pytest.raises(ValidationError):
        LifecycleRow.model_validate(pending)


def test_evidence_backing_findings_reports_plain_json_rows():
    rows = [
        {"reason": "grader-missing", "evidence": {"kind": "note", "message": "text only"}},
        {"reason": "grader-defect", "evidence": {"kind": "check-output", "message": "no uri"}},
        {
            "reason": "duplicate-of-source",
            "evidence": {"kind": "receipt", "message": "no sha", "uri": "s3://bucket/r.json"},
        },
        {"reason": "not-taskspec-converted", "evidence": {"kind": "missing-artifact", "message": "no expected"}},
        {"reason": "legacy", "evidence": {"kind": "nonexistent-kind", "message": "m"}},
        {
            "reason": "license-ban",
            "evidence": {"kind": "receipt", "message": "ok", "uri": "s3://bucket/r.json", "sha256": SHA},
        },
    ]
    findings = evidence_backing_findings("Marin:fixture", rows)
    assert len(findings) == 5
    assert all(finding.startswith("Marin:fixture") for finding in findings)
    assert "receipt" in findings[2] and "sha256" in findings[2]
