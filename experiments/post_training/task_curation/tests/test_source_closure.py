# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The unified typed closure path: both reasons, the receipt checks, the document recording."""

import hashlib
import json
from pathlib import Path

import pytest
from finestore.rl.status_taxonomy import ExclusionBinding, ExclusionReason

from experiments.post_training.task_curation.atlas_db_store import SourceRegistryRow
from experiments.post_training.task_curation.ingest_stages.source_closure import (
    DeliveryContractMissingEvidence,
    DuplicateOfSourceEvidence,
    GraderDefectEvidence,
    LicenseBanEvidence,
    SealedReceipt,
    SourceClosureConfig,
    closure_claim,
    duplicate_counterpart_violation,
    stage_closure,
    verified_receipt_bytes,
)
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef

SOURCE = "TaskTrove:laion__mix_h10_reward_proportional-v2"
CANONICAL = "TaskTrove:laion__mix_h8_original_tests-v2"


def _overlap_receipt(tmp_path: Path, label: str = "duplicate") -> Path:
    rows = [
        {
            "similarity": {"left": SOURCE, "right": CANONICAL},
            "verdict": {"label": label},
            "measurement": {
                "left_to_right": {"exact_matched": 2764, "matched": 2764, "fraction": 0.9671},
                "right_to_left": {"exact_matched": 2764, "matched": 2764, "fraction": 0.9993},
            },
        },
        {
            "similarity": {"left": SOURCE, "right": "TaskTrove:laion__mix_h4_binary_easy"},
            "verdict": {"label": "partial_overlap"},
            "measurement": {
                "left_to_right": {"exact_matched": 1984, "matched": 1984, "fraction": 0.9940},
                "right_to_left": {"exact_matched": 1984, "matched": 1984, "fraction": 0.6942},
            },
        },
    ]
    path = tmp_path / "unresolved.json"
    path.write_text(json.dumps({"reviews": rows}))
    return path


def _sealed(path: Path):
    return ArtifactRef(uri=f"file://{path}", sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _duplicate_config(receipt: Path) -> SourceClosureConfig:
    return SourceClosureConfig(
        source_id=SOURCE,
        reason="duplicate-of-source",
        ruling="close mix_h10 as duplicate-of-source; mix_h8 stays the mix keeper",
        duplicate_of_source=DuplicateOfSourceEvidence(
            canonical_source_id=CANONICAL,
            receipt=SealedReceipt(uri=f"file://{receipt}", sha256=hashlib.sha256(receipt.read_bytes()).hexdigest()),
        ),
    )


def _license_config(assessment: Path) -> SourceClosureConfig:
    return SourceClosureConfig(
        source_id="TaskTrove:swesmith-verifier-repaired-v5",
        reason="license-ban",
        ruling="the canonical license needs review; doubt fails closed for every use",
        license_ban=LicenseBanEvidence(
            assessment=SealedReceipt(
                uri=f"file://{assessment}", sha256=hashlib.sha256(assessment.read_bytes()).hexdigest()
            ),
        ),
    )


def test_duplicate_counterpart_check_accepts_the_canonical_pair(tmp_path):
    receipt = _overlap_receipt(tmp_path)
    assert duplicate_counterpart_violation(receipt.read_bytes(), SOURCE, CANONICAL) is None


def test_duplicate_counterpart_check_rejects_partial_and_missing(tmp_path):
    partial = _overlap_receipt(tmp_path, label="partial_overlap")
    assert "non-duplicate verdict" in duplicate_counterpart_violation(partial.read_bytes(), SOURCE, CANONICAL)
    # a census/provenance receipt (no reviews block) binds as plain provenance
    census = tmp_path / "census.json"
    census.write_text(json.dumps({"measured_tasks": 3754}))
    assert duplicate_counterpart_violation(census.read_bytes(), SOURCE, CANONICAL) is None


def test_verified_receipt_rejects_a_sha_mismatch(tmp_path):
    receipt = _overlap_receipt(tmp_path)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        verified_receipt_bytes(SealedReceipt(uri=f"file://{receipt}", sha256="1" * 64))


def test_containment_accepts_a_ruled_subset_measurement(tmp_path):
    """mix_h4's real receipt numbers: forward 0.9870 into mix_h8, reverse 0.7122.

    The duplicate verdict is bidirectional by definition, so this row reads
    partial_overlap; the ruled containment reading accepts the forward
    direction alone because the keeper serves every task the subset
    contributes.
    """
    row = {
        "similarity": {"left": "TaskTrove:DCAgent__mix_h4_binary_easy", "right": CANONICAL},
        "verdict": {"label": "partial_overlap"},
        "measurement": {
            "left_to_right": {"fraction": 0.9870, "exact_fraction": 0.9870},
            "right_to_left": {"fraction": 0.7122, "exact_fraction": 0.7122},
        },
    }
    receipt = tmp_path / "containment.json"
    receipt.write_text(json.dumps({"reviews": [row]}))
    source = "TaskTrove:DCAgent__mix_h4_binary_easy"
    assert duplicate_counterpart_violation(receipt.read_bytes(), source, CANONICAL) is None


def test_containment_refuses_a_reverse_direction_only_match(tmp_path):
    """A keeper-into-source measurement proves nothing about the source's tasks.

    The reverse direction at or above the threshold with the source's own
    content below it must still refuse.
    """
    row = {
        "similarity": {"left": SOURCE, "right": CANONICAL},
        "verdict": {"label": "partial_overlap"},
        "measurement": {
            "left_to_right": {"fraction": 0.7122, "exact_fraction": 0.7122},
            "right_to_left": {"fraction": 0.9993, "exact_fraction": 0.9993},
        },
    }
    receipt = tmp_path / "reverse-only.json"
    receipt.write_text(json.dumps({"reviews": [row]}))
    assert "non-duplicate verdict" in duplicate_counterpart_violation(receipt.read_bytes(), SOURCE, CANONICAL)


def test_containment_reads_the_pair_orientation(tmp_path):
    """The same containment measured with the source on the right still reads forward."""
    row = {
        "similarity": {"left": CANONICAL, "right": "TaskTrove:DCAgent__mix_h4_binary_easy"},
        "verdict": {"label": "partial_overlap"},
        "measurement": {
            "left_to_right": {"fraction": 0.7122, "exact_fraction": 0.7122},
            "right_to_left": {"fraction": 0.9870, "exact_fraction": 0.9870},
        },
    }
    receipt = tmp_path / "flipped.json"
    receipt.write_text(json.dumps({"reviews": [row]}))
    source = "TaskTrove:DCAgent__mix_h4_binary_easy"
    assert duplicate_counterpart_violation(receipt.read_bytes(), source, CANONICAL) is None


def test_containment_claims_record_the_direction_and_numbers(tmp_path):
    row = {
        "similarity": {"left": "TaskTrove:DCAgent__mix_h4_binary_easy", "right": CANONICAL},
        "verdict": {"label": "partial_overlap"},
        "measurement": {
            "left_to_right": {"fraction": 0.9870, "exact_fraction": 0.9870},
            "right_to_left": {"fraction": 0.7122, "exact_fraction": 0.7122},
        },
    }
    receipt = tmp_path / "containment.json"
    receipt.write_text(json.dumps({"reviews": [row]}))
    config = SourceClosureConfig(
        source_id="TaskTrove:DCAgent__mix_h4_binary_easy",
        reason="duplicate-of-source",
        ruling="close mix_h4 as the family's subset member; mix_h8 stays the keeper",
        duplicate_of_source=DuplicateOfSourceEvidence(
            canonical_source_id=CANONICAL,
            receipt=SealedReceipt(uri=str(receipt), sha256=hashlib.sha256(receipt.read_bytes()).hexdigest()),
        ),
    )
    claim = closure_claim(config, verified_receipt_bytes(config.receipt()))
    assert claim.reason is ExclusionReason.DUPLICATE_OF_SOURCE
    assert "one-directional containment" in claim.evidence.message
    assert "0.9870" in claim.evidence.message
    assert CANONICAL in claim.evidence.message


def test_duplicate_claim_shape(tmp_path):
    receipt = _overlap_receipt(tmp_path)
    config = _duplicate_config(receipt)
    claim = closure_claim(config, verified_receipt_bytes(config.receipt()))
    assert claim.reason is ExclusionReason.DUPLICATE_OF_SOURCE
    # A terminal exclusion carries its sealed receipt as receipt evidence.
    assert claim.evidence.kind.value == "receipt"
    assert claim.evidence.sha256 == config.duplicate_of_source.receipt.sha256
    assert claim.evidence.uri == f"file://{receipt}"
    assert CANONICAL in claim.evidence.message
    assert "mix_h8 stays the mix keeper" in claim.evidence.message


def test_license_ban_claim_shape(tmp_path):
    assessment = tmp_path / "license-assessment.json"
    assessment.write_text(json.dumps({"license": "needs_review", "basis": "unresolved grant"}))
    config = _license_config(assessment)
    claim = closure_claim(config, verified_receipt_bytes(config.receipt()))
    assert claim.reason is ExclusionReason.LICENSE_BAN
    assert claim.binding is ExclusionBinding.PRESERVE_MEASURED_POPULATION
    assert claim.evidence.kind.value == "receipt"
    assert claim.evidence.uri == f"file://{assessment}"
    assert "shared policy ruling" in claim.evidence.message


def test_delivery_contract_missing_claim_shape(tmp_path):
    census = tmp_path / "grading-contract-census.json"
    census.write_text(
        json.dumps({"rows_censused": 1917, "rows_carrying_patch": 0, "rows_with_nonempty_fail_to_pass": 0})
    )
    config = SourceClosureConfig(
        source_id="TaskTrove:GAIR__OpenSWE__openswe_other",
        reason="delivery-contract-missing",
        ruling="the oracle-1/noop-0 gate is unsatisfiable; close evidenced",
        delivery_contract_missing=DeliveryContractMissingEvidence(
            census=SealedReceipt(uri=f"file://{census}", sha256=hashlib.sha256(census.read_bytes()).hexdigest()),
        ),
    )
    claim = closure_claim(config, verified_receipt_bytes(config.receipt()))
    assert claim.reason is ExclusionReason.DELIVERY_CONTRACT_MISSING
    assert claim.binding is ExclusionBinding.PRESERVE_MEASURED_POPULATION
    assert claim.evidence.kind.value == "receipt"
    assert claim.evidence.uri == f"file://{census}"
    assert "unsatisfiable by construction" in claim.evidence.message


def test_grader_defect_claim_shape(tmp_path):
    rejection = tmp_path / "conversion-exclusions.jsonl"
    rejection.write_text(
        json.dumps(
            {
                "task_id": "r2e-gym-row-0",
                "reason": "cohort_conversion_rejected",
                "detail": (
                    "r2e-gym-row-0: the package's compose stack builds a separate grader service "
                    "(a client/serve grading bridge); a grader with its own build stays behind the Harbor runtime"
                ),
                "input_task_sha256": "0" * 64,
            }
        )
        + "\n"
    )
    config = SourceClosureConfig(
        source_id="TaskTrove:R2E-Gym__R2E-Gym-V1",
        reason="grader-defect",
        ruling="compose grader bridge stays behind the Harbor runtime; the release is ungradeable as published",
        grader_defect=GraderDefectEvidence(
            rejection=SealedReceipt(uri=str(rejection), sha256=hashlib.sha256(rejection.read_bytes()).hexdigest()),
        ),
    )
    claim = closure_claim(config, verified_receipt_bytes(config.receipt()))
    assert claim.reason is ExclusionReason.GRADER_DEFECT
    assert claim.binding is None
    assert claim.evidence.kind.value == "receipt"
    assert claim.evidence.uri == str(rejection)
    assert "stays behind the Harbor runtime" in claim.evidence.message


def test_config_reason_evidence_pairing_is_enforced(tmp_path):
    receipt = _overlap_receipt(tmp_path)
    with pytest.raises(ValueError, match="no license_ban assessment"):
        SourceClosureConfig(
            source_id=SOURCE,
            reason="license-ban",
            ruling="ruled",
            duplicate_of_source=DuplicateOfSourceEvidence(
                canonical_source_id=CANONICAL,
                receipt=SealedReceipt(uri=f"file://{receipt}", sha256=hashlib.sha256(receipt.read_bytes()).hexdigest()),
            ),
        ).receipt()
    with pytest.raises(ValueError, match="no duplicate_of_source evidence"):
        SourceClosureConfig(
            source_id=SOURCE,
            reason="duplicate-of-source",
            ruling="ruled",
            license_ban=LicenseBanEvidence(
                assessment=SealedReceipt(
                    uri=f"file://{receipt}", sha256=hashlib.sha256(receipt.read_bytes()).hexdigest()
                ),
            ),
        ).receipt()


@pytest.mark.parametrize("reason", ["duplicate-of-source", "license-ban"])
def test_stage_closure_commits_claim_and_evidence_atomically(tmp_path, atlas_registry_store, reason):
    receipt = _overlap_receipt(tmp_path)
    if reason == "duplicate-of-source":
        config = _duplicate_config(receipt)
    else:
        receipt.write_text(json.dumps({"license": "needs_review"}))
        config = _license_config(receipt)
    store = atlas_registry_store
    store.upsert_source(
        SourceRegistryRow(
            source_id=config.source_id,
            display_name=config.source_id,
            status="Available",
            upstream_repo="a/b",
            upstream_revision="a" * 40,
        )
    )
    if config.canonical_source_id() is not None:
        store.upsert_source(
            SourceRegistryRow(
                source_id=CANONICAL,
                display_name=CANONICAL,
                status="Available",
                upstream_repo="a/keeper",
                upstream_revision="b" * 40,
            )
        )
    result = stage_closure(config, store)
    source = store.source(config.source_id)
    assert source.status == "Excluded"
    assert source.exclusion_claims == [result["claim"]]
    assert store.receipts()[0].receipt_sha256 == config.receipt().sha256
    assert source.replacement_source_id == config.canonical_source_id()
    with pytest.raises(ValueError, match="already carries the identical"):
        stage_closure(config, store)
    assert store.source(config.source_id) == source
