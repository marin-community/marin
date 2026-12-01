# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The closure-cited retirement of one superseded claim row.

A source whose ``duplicate-of-source`` closure stands may still carry an older
``execution-requirement-missing`` row from the diagnosis that preceded the
closure (coordinator ruling ab9398a1, 2026-11-30: the closure receipt already
proves the population never ships, so the older defect row retires citing it).
The retirement removes exactly the named reason — the closure row stays —
fails closed on every misuse, and records a content-addressed decision.
"""

import json
import tempfile
from pathlib import Path

import pytest
from finestore.rl.status_taxonomy import ExclusionReason

from experiments.post_training.task_curation.claim_retirement import (
    CLAIMS_DOCUMENT_RELPATH,
    ClosureCitedRetirement,
    retire_claim_against_closure,
)
from experiments.post_training.task_curation.exclusion_registry import manual_exclusion_claims

SOURCE = "TaskTrove:laion__nemotron-gym-math-openmathreasoning-v2"
OTHER = "TaskTrove:laion__elsewhere"

EXEC_REQ_MESSAGE = (
    "Coordinator ruling503 (2026-11-29): all 32 frozen CURRENT sample tasks declare SEPARATE "
    "grading without a registry image or Docker build context."
)
CLOSURE_MESSAGE = (
    "Coordinator ruling (2026-11-29): the tasktrove-math_openreasoning-qa cohort re-publishes "
    "this parent's admitted population as the repaired canonical TaskSpec form."
)


def _row(
    reason: str,
    *,
    binding: str | None = None,
    message: str,
    sha256: str | None = "d" * 64,
) -> dict:
    row = {
        "reason": reason,
        "evidence": {
            "kind": "receipt",
            "message": message,
            "uri": f"s3://marin-us-east-02a/marin/rl-data/atlas/{reason}-receipt.json",
            "sha256": sha256,
            "expected": None,
        },
    }
    if binding is not None:
        row["binding"] = binding
    return row


def _openmathreasoning_rows() -> list[dict]:
    """The source's real two-row shape: the older exec-req diagnosis beside the landed closure."""
    return [
        _row(
            "execution-requirement-missing",
            binding="preserve-measured-population",
            message=EXEC_REQ_MESSAGE,
        ),
        _row("duplicate-of-source", message=CLOSURE_MESSAGE, sha256="5" * 64),
    ]


def _checkout_with_claims(tmp_path, rows: dict) -> Path:
    (tmp_path / CLAIMS_DOCUMENT_RELPATH).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / CLAIMS_DOCUMENT_RELPATH).write_text(json.dumps({"version": 1, "claims": rows}, indent=2) + "\n")
    return tmp_path


def test_the_closure_cited_retirement_removes_only_the_named_reason(tmp_path):
    """The retirement removes exactly the named reason: the closure row stays, the exec-req row
    goes, and the content-addressed record cites the closure receipt's digest."""
    checkout = _checkout_with_claims(tmp_path, {SOURCE: _openmathreasoning_rows(), OTHER: _openmathreasoning_rows()})
    record = retire_claim_against_closure(checkout, SOURCE, ExclusionReason.EXECUTION_REQUIREMENT_MISSING)
    assert isinstance(record, ClosureCitedRetirement)
    document = json.loads((checkout / CLAIMS_DOCUMENT_RELPATH).read_text())
    assert [row["reason"] for row in document["claims"][SOURCE]] == ["duplicate-of-source"]
    assert len(document["claims"][OTHER]) == 2  # a foreign source is untouched
    assert record.receipt_anchor == "5" * 32
    assert record.closure_reason is ExclusionReason.DUPLICATE_OF_SOURCE
    assert record.retired.reason is ExclusionReason.EXECUTION_REQUIREMENT_MISSING
    record_path = (
        checkout / "experiments/post_training/task_curation/datasets/claim_retirements" / (record.digest + ".json")
    )
    assert record_path.read_bytes() == record.encoded()


def test_the_retirement_fails_closed_without_the_closure_row(tmp_path):
    """The named reason retires only beside a landed closure: no closure row, no retirement."""
    checkout = _checkout_with_claims(
        tmp_path,
        {
            SOURCE: [
                _row("execution-requirement-missing", binding="preserve-measured-population", message=EXEC_REQ_MESSAGE)
            ]
        },
    )
    with pytest.raises(ValueError, match="duplicate-of-source"):
        retire_claim_against_closure(checkout, SOURCE, ExclusionReason.EXECUTION_REQUIREMENT_MISSING)
    document = json.loads((checkout / CLAIMS_DOCUMENT_RELPATH).read_text())
    assert len(document["claims"][SOURCE]) == 1  # the row survives


def test_the_retirement_fails_closed_when_the_named_reason_is_absent(tmp_path):
    """Naming a reason the source does not carry refuses: the config is wrong, not the source."""
    checkout = _checkout_with_claims(tmp_path, {SOURCE: _openmathreasoning_rows()})
    with pytest.raises(ValueError, match="does not carry"):
        retire_claim_against_closure(checkout, SOURCE, ExclusionReason.LICENSE_BAN)
    document = json.loads((checkout / CLAIMS_DOCUMENT_RELPATH).read_text())
    assert len(document["claims"][SOURCE]) == 2


def test_the_retirement_fails_closed_when_it_names_the_closure_itself(tmp_path):
    """The closure cannot retire itself: nothing supersedes the standing closure."""
    checkout = _checkout_with_claims(tmp_path, {SOURCE: _openmathreasoning_rows()})
    with pytest.raises(ValueError, match="supersedes nothing"):
        retire_claim_against_closure(checkout, SOURCE, ExclusionReason.DUPLICATE_OF_SOURCE)
    document = json.loads((checkout / CLAIMS_DOCUMENT_RELPATH).read_text())
    assert len(document["claims"][SOURCE]) == 2


def test_the_retirement_is_a_noop_without_a_claims_row(tmp_path):
    """A source with no claims row has nothing to retire."""
    checkout = _checkout_with_claims(tmp_path, {OTHER: _openmathreasoning_rows()})
    assert retire_claim_against_closure(checkout, SOURCE, ExclusionReason.EXECUTION_REQUIREMENT_MISSING) is None
    document = json.loads((checkout / CLAIMS_DOCUMENT_RELPATH).read_text())
    assert len(document["claims"][OTHER]) == 2


def test_the_retirement_is_a_noop_without_the_document(tmp_path):
    """A checkout predating the claims document carries no claims to retire."""
    assert retire_claim_against_closure(tmp_path, SOURCE, ExclusionReason.EXECUTION_REQUIREMENT_MISSING) is None


def test_the_checked_in_openmathreasoning_row_still_parses():
    """The real source's row keeps parsing through the shared registry interface after any
    retirement landing shifts the document."""
    claims = manual_exclusion_claims(SOURCE)
    reasons = {claim.reason for claim in claims}
    assert ExclusionReason.EXECUTION_REQUIREMENT_MISSING in reasons
    assert ExclusionReason.DUPLICATE_OF_SOURCE in reasons


def test_the_retirement_tolerates_a_second_closure_row():
    """A source may carry two distinct closure rows (nemo-prism-math-v3 carries two
    duplicate-of-source receipts from separate rulings); the retirement cites the first
    receipt-bearing one and stays a single-reason removal."""
    rows = [
        _row("execution-requirement-missing", binding="preserve-measured-population", message=EXEC_REQ_MESSAGE),
        _row("duplicate-of-source", message="first ruling", sha256="5" * 64),
        _row("duplicate-of-source", message="second ruling", sha256="6" * 64),
    ]
    with tempfile.TemporaryDirectory() as directory:
        checkout = Path(directory)
        (checkout / CLAIMS_DOCUMENT_RELPATH).parent.mkdir(parents=True, exist_ok=True)
        (checkout / CLAIMS_DOCUMENT_RELPATH).write_text(json.dumps({"version": 1, "claims": {SOURCE: rows}}))
        record = retire_claim_against_closure(checkout, SOURCE, ExclusionReason.EXECUTION_REQUIREMENT_MISSING)
        assert isinstance(record, ClosureCitedRetirement)
        document = json.loads((checkout / CLAIMS_DOCUMENT_RELPATH).read_text())
        assert [row["reason"] for row in document["claims"][SOURCE]] == [
            "duplicate-of-source",
            "duplicate-of-source",
        ]
