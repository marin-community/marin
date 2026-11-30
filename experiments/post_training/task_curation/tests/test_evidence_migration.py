# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The evidence migration leaves every claim checkable, idempotently, or refuses."""

import json
from pathlib import Path

import pytest
from finestore.rl.status_taxonomy import evidence_backing_findings

from experiments.post_training.task_curation.evidence_migration import (
    ClaimBackingSpec,
    MigrationAction,
    migrate_claims_document,
    verify_receipt_payload,
)


def _document(tmp_path: Path, claims: dict) -> Path:
    path = tmp_path / "exclusion_claims.json"
    path.write_text(json.dumps({"claims": claims}, indent=2) + "\n")
    return path


def _receipt(tmp_path: Path, payload: str = "sealed receipt bytes") -> tuple[str, str]:
    path = tmp_path / "receipt.json"
    path.write_text(payload)
    return path.as_uri(), verify_receipt_payload(path.as_uri())


def note_claim(reason: str, message: str) -> dict:
    return {"reason": reason, "evidence": {"kind": "note", "message": message}}


def test_cited_receipt_is_verified_and_pinned(tmp_path, monkeypatch):
    uri, sha = _receipt(tmp_path)
    monkeypatch.setattr(
        "experiments.post_training.task_curation.evidence_migration.CITED_RECEIPT_PATTERN",
        __import__("re").compile(r"file://[^\s)\]\"'<>]+"),
    )
    document = _document(tmp_path, {"Fixture:source": [note_claim("grader-missing", f"census at {uri} failed")]})
    report, document_rows = migrate_claims_document({}, document)
    assert report.changed and len(report.mapped) == 1
    backing = report.mapped[0]
    assert backing.action is MigrationAction.BACKED_RECEIPT and backing.sha256 == sha
    rows = document_rows["claims"]["Fixture:source"]
    assert rows[0]["evidence"]["kind"] == "receipt"
    assert rows[0]["evidence"]["sha256"] == sha


def test_named_mapping_backing_verifies_the_digest_or_refuses(tmp_path):
    uri, sha = _receipt(tmp_path)
    document = _document(tmp_path, {"Fixture:source": [note_claim("license-ban", "the pinned license bans training")]})
    good = {
        ("Fixture:source", "license-ban"): ClaimBackingSpec(action=MigrationAction.BACKED_RECEIPT, uri=uri, sha256=sha)
    }
    report, document_rows = migrate_claims_document(good, document)
    assert report.mapped[0].sha256 == sha and not report.unresolvable
    assert document_rows["claims"]["Fixture:source"][0]["evidence"]["kind"] == "receipt"

    stale = {
        ("Fixture:source", "license-ban"): ClaimBackingSpec(
            action=MigrationAction.BACKED_RECEIPT, uri=uri, sha256="c" * 64
        )
    }
    fresh = _document(tmp_path, {"Fixture:source": [note_claim("license-ban", "the pinned license bans training")]})
    report, _ = migrate_claims_document(stale, fresh)
    assert report.unresolvable and "hashes to" in report.unresolvable[0].detail


def test_unbacked_claim_without_a_route_is_routed_to_remeasurement(tmp_path):
    document = _document(tmp_path, {"Fixture:source": [note_claim("grader-missing", "no census was ever pinned")]})
    report, document_rows = migrate_claims_document({}, document)
    assert report.changed and len(report.remeasured) == 1
    evidence = document_rows["claims"]["Fixture:source"][0]["evidence"]
    assert evidence["kind"] == "missing-artifact"
    assert evidence["expected"] == "grading-census-receipt"
    assert evidence_backing_findings("Fixture:source", document_rows["claims"]["Fixture:source"]) == []


def test_check_output_and_missing_artifact_rows_also_migrate(tmp_path):
    document = _document(
        tmp_path,
        {
            "Fixture:a": [
                {"reason": "grader-defect", "evidence": {"kind": "check-output", "message": "verifier never ran"}}
            ],
            "Fixture:b": [
                {"reason": "not-taskspec-converted", "evidence": {"kind": "missing-artifact", "message": "no receipt"}}
            ],
        },
    )
    report, document_rows = migrate_claims_document({}, document)
    assert len(report.remeasured) == 2
    kinds = {row["evidence"]["kind"] for rows in document_rows["claims"].values() for row in rows}
    assert kinds == {"missing-artifact"}


def test_mapped_issue_link_backs_a_ruling_claim(tmp_path):
    document = _document(tmp_path, {"Fixture:source": [note_claim("license-ban", "banned by the standing ruling")]})
    mapping = {
        ("Fixture:source", "license-ban"): ClaimBackingSpec(
            action=MigrationAction.BACKED_ISSUE,
            uri="https://github.com/marin-community/marin/issues/11497",
        )
    }
    report, document_rows = migrate_claims_document(mapping, document)
    assert report.mapped[0].action is MigrationAction.BACKED_ISSUE
    evidence = document_rows["claims"]["Fixture:source"][0]["evidence"]
    assert evidence["kind"] == "issue-link" and evidence["uri"].endswith("/issues/11497")


def test_migration_is_idempotent(tmp_path):
    uri, sha = _receipt(tmp_path)
    document = _document(
        tmp_path,
        {
            "Fixture:a": [note_claim("grader-missing", "no census pinned")],
            "Fixture:b": [
                {
                    "reason": "license-ban",
                    "evidence": {"kind": "receipt", "message": "already backed", "uri": uri, "sha256": sha},
                }
            ],
        },
    )
    mapping = {("Fixture:a", "grader-missing"): ClaimBackingSpec(action=MigrationAction.BACKED_RECEIPT, uri=uri)}
    first, rewritten = migrate_claims_document(mapping, document)
    assert first.changed and len(first.mapped) == 1
    document.write_text(json.dumps(rewritten, indent=2) + "\n")

    second, _ = migrate_claims_document(mapping, document)
    assert not second.changed
    assert second.mapped == () and second.remeasured == ()
    assert second.already_backed == 2
    assert json.loads(document.read_text())["claims"] == rewritten["claims"]


def test_mapped_receipt_that_does_not_resolve_blocks(tmp_path):
    document = _document(tmp_path, {"Fixture:source": [note_claim("license-ban", "banned")]})
    mapping = {
        ("Fixture:source", "license-ban"): ClaimBackingSpec(
            action=MigrationAction.BACKED_RECEIPT, uri="s3://fixture-does-not-exist/receipt.json"
        )
    }
    report, _ = migrate_claims_document(mapping, document)
    assert len(report.unresolvable) == 1
    assert "does not resolve" in report.unresolvable[0].detail


def test_empty_payload_is_not_evidence(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text("")
    with pytest.raises(ValueError, match="holds zero bytes"):
        verify_receipt_payload(path.as_uri())
