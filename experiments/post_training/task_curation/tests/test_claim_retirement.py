# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The workflow-owned retirement of superseded manual exclusion claims.

``atlas-repair`` landing a REPAIR admission retires the source's manual
exclusion claim in the same landing: the checked-in claims document loses the
row and a content-addressed decision records the retirement beside the
admission pointer. Hand edits to the exclusion registry are forbidden — this
transition is the workflow, and it fails closed on a foreign admission, a
non-repair mode, or a malformed row.
"""

import json
import subprocess

import pytest
from finestore.rl.curation import DaytonaMeasurement, DaytonaUnsafeReason
from finestore.rl.status_taxonomy import ExclusionReason

from experiments.post_training.task_curation import exclusion_registry
from experiments.post_training.task_curation.claim_retirement import (
    CLAIMS_DOCUMENT_RELPATH,
    ClaimRetirement,
    retire_claim,
)
from experiments.post_training.task_curation.datasets.grading_measurements import (
    grading_census_receipts,
)
from experiments.post_training.task_curation.exclusion_registry import manual_exclusion_claims
from experiments.post_training.task_curation.ingest_registration import IngestAdmission
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestMode
from experiments.post_training.task_curation.registry import RegistryReference
from experiments.post_training.task_curation.remediation_binding import RetainedReleaseReceipt

SOURCE = "TaskTrove:laion__magicoder-v4"
OTHER = "TaskTrove:laion__magicoder-elsewhere"


def _claim(reason: str = "no-supported-backend", message: str = "ruled exclusion") -> dict:
    """One claims-document row in the shape the evidence invariant writes.

    A no-supported-backend claim carries promised-artifact evidence (the survey
    the repair lane would produce); a duplicate-of-source ruling is terminal,
    so it carries a pinned receipt instead.
    """
    if reason == "duplicate-of-source":
        return {
            "reason": reason,
            "evidence": {
                "kind": "receipt",
                "message": message,
                "uri": "s3://marin-us-east-02a/marin/rl-data/atlas/claim-retirement-fixture/ruling.json",
                "sha256": "a" * 64,
                "expected": None,
            },
        }
    return {
        "reason": reason,
        "evidence": {
            "kind": "missing-artifact",
            "message": message,
            "uri": None,
            "sha256": None,
            "expected": "backend-survey-receipt",
        },
    }


def _admission_reference() -> RegistryReference:
    return RegistryReference(
        repo="open-athena/marin-rl-data-atlas-registry",
        revision="a" * 40,
        path="experiments/post_training/task_curation/registry-objects/example.json",
        sha256="b" * 64,
    )


def _policy(source_id: str = SOURCE, mode: IngestMode = IngestMode.REPAIR) -> IngestConfig:
    return IngestConfig.model_validate(
        {
            "source_id": source_id,
            "mode": mode.value,
            "upstream": {"repository": "owner/repo", "revision": "c" * 40, "path": "tasks.parquet"},
            "intended_use": ["train"],
            "converter_module": "experiments.post_training.task_curation.datasets.harbor_cohort.repair",
            "cluster": "cw-us-east-02a",
        }
    )


def _checkout_with_claims(tmp_path, rows: dict):
    (tmp_path / CLAIMS_DOCUMENT_RELPATH).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / CLAIMS_DOCUMENT_RELPATH).write_text(json.dumps({"version": 1, "claims": rows}, indent=2) + "\n")
    return tmp_path


def _admission_with_census(
    measurement: DaytonaMeasurement,
    source_id: str = SOURCE,
    mode: IngestMode = IngestMode.REPAIR,
) -> IngestAdmission:
    """A minimal admission carrying only the sealed census the retirement gate reads.

    ``model_construct`` skips the nested receipt chain's cross-validation (the
    landing flow validates the real document); the census itself is a real
    ``DaytonaMeasurement`` so its derived safety is the tested behavior.
    """
    return IngestAdmission.model_construct(
        source_id=source_id,
        policy=_policy(source_id, mode),
        retained=RetainedReleaseReceipt.model_construct(actor=type("Actor", (), {"measurement": measurement})()),
    )


def _unsafe_census(slots: int, failures: int, reasons: list[DaytonaUnsafeReason]) -> DaytonaMeasurement:
    detail = {
        DaytonaUnsafeReason.UNBUILT_IMAGE: "Unresolved Docker build context must be built and pinned before execution",
        DaytonaUnsafeReason.EXECUTION_REQUIREMENT: "the backend refuses the declared execution requirement",
        DaytonaUnsafeReason.HOST_IMAGE_REQUIRED: "the declared environment requires a host image",
        DaytonaUnsafeReason.TOO_MANY_SNAPSHOTS: "the distinct snapshot count exceeds the safe budget",
    }
    return DaytonaMeasurement.model_validate(
        {
            "dataset_id": "owner/repo",
            "dataset_revision": "d" * 40,
            "daytona_snapshot_count": 0,
            "daytona_machine_slots": slots,
            "daytona_execution_failures": failures,
            "daytona_count_basis": f"Complete {slots}-TaskSpec census",
            "daytona_unsafe_reasons": [reason.value for reason in reasons],
            "daytona_unsafe_details": {reason.value: detail[reason] for reason in reasons},
            "daytona_unsafe_counts": {reason.value: failures or slots for reason in reasons},
            "daytona_roles": None,
        }
    )


def test_retire_claim_refuses_a_backend_claim_the_unsafe_census_does_not_clear(tmp_path):
    """The stack-php 2026-11-30 fail-open regression (coordinator ruling 1a073261).

    The stack-php qualification landing sealed a census measuring 462/462 actor
    slots unbuilt ('Unresolved Docker build context must be built and pinned
    before execution'), and the landing retired the no-supported-backend claim
    anyway: the census outcome never gated the retirement. The claim must
    survive that landing — the claimed defect stands.
    """
    checkout = _checkout_with_claims(tmp_path, {SOURCE: [_claim()]})
    census = _unsafe_census(462, 462, [DaytonaUnsafeReason.UNBUILT_IMAGE])
    with pytest.raises(ValueError, match="still measures the actor backend unsafe"):
        retire_claim(checkout, SOURCE, _policy(), _admission_reference(), _admission_with_census(census))
    document = json.loads((checkout / CLAIMS_DOCUMENT_RELPATH).read_text())
    assert SOURCE in document["claims"]  # the claim survives the unsafe landing


def test_retire_claim_retires_a_backend_claim_against_a_safe_census(tmp_path):
    """A census that measured the backend safe clears the claimed defect."""
    checkout = _checkout_with_claims(tmp_path, {SOURCE: [_claim()], OTHER: [_claim(message="another")]})
    census = _unsafe_census(462, 0, [])
    assert census.safety.value == "safe"
    record = retire_claim(checkout, SOURCE, _policy(), _admission_reference(), _admission_with_census(census))
    assert isinstance(record, ClaimRetirement)
    document = json.loads((checkout / CLAIMS_DOCUMENT_RELPATH).read_text())
    assert SOURCE not in document["claims"]
    assert OTHER in document["claims"]


def test_retire_claim_requires_the_admission_for_a_backend_claim(tmp_path):
    """The landing must hand the sealed census: no admission, no retirement."""
    checkout = _checkout_with_claims(tmp_path, {SOURCE: [_claim()]})
    with pytest.raises(ValueError, match="requires the landing's sealed admission"):
        retire_claim(checkout, SOURCE, _policy(), _admission_reference())
    document = json.loads((checkout / CLAIMS_DOCUMENT_RELPATH).read_text())
    assert SOURCE in document["claims"]


def test_retire_claim_retires_non_backend_claims_without_the_census_gate(tmp_path):
    """A non-backend claim keeps the unconditional retirement: the census is irrelevant."""
    checkout = _checkout_with_claims(tmp_path, {SOURCE: [_claim(reason="duplicate-of-source")]})
    unsafe = _unsafe_census(462, 462, [DaytonaUnsafeReason.UNBUILT_IMAGE])
    record = retire_claim(checkout, SOURCE, _policy(), _admission_reference(), _admission_with_census(unsafe))
    assert isinstance(record, ClaimRetirement)
    assert record.retired[0].reason is ExclusionReason.DUPLICATE_OF_SOURCE


def test_the_jest_v5_unbuilt_image_census_also_blocks_retirement(tmp_path):
    """The jest-v5 companion regression: the same shape on its 424-row pin."""
    checkout = _checkout_with_claims(tmp_path, {SOURCE: [_claim()]})
    census = _unsafe_census(424, 424, [DaytonaUnsafeReason.UNBUILT_IMAGE])
    with pytest.raises(ValueError, match="still measures the actor backend unsafe"):
        retire_claim(checkout, SOURCE, _policy(), _admission_reference(), _admission_with_census(census))


def test_the_checked_in_document_serves_the_registry_interface():
    """The migrated claims document serves manual_exclusion_claims exactly.

    The document's rows shift as landings retire claims; the test reads
    whichever row the document currently carries rather than pinning one."""
    document = json.loads((exclusion_registry.CLAIMS_DOCUMENT).read_text())["claims"]
    assert document, "the claims document carries no rows"
    source_id, rows = sorted(document.items())[0]
    claims = manual_exclusion_claims(source_id)
    assert len(claims) == len(rows)
    assert claims[0].model_dump(mode="json") == rows[0]
    # The spot-check reads an id no landing can ever record: the document's rows
    # shift as closures land (the selfinstruct grader-defect row joined it), so
    # an unrelated real source is not a stable empty case.
    assert manual_exclusion_claims("TaskTrove:no-such-source-registry-spot-check") == ()


def test_retire_claim_removes_the_row_and_writes_the_receipted_decision(tmp_path):
    other_row = {OTHER: [_claim(message="another source's ruling")]}
    checkout = _checkout_with_claims(tmp_path, {SOURCE: [_claim()], **other_row})
    reference = _admission_reference()
    record = retire_claim(checkout, SOURCE, _policy(), reference, _admission_with_census(_unsafe_census(10, 0, [])))
    assert isinstance(record, ClaimRetirement)
    document = json.loads((checkout / CLAIMS_DOCUMENT_RELPATH).read_text())
    assert SOURCE not in document["claims"]
    assert document["claims"][OTHER] == other_row[OTHER]  # a foreign row is untouched
    assert record.source_id == SOURCE
    assert record.retired[0].reason is ExclusionReason.NO_SUPPORTED_BACKEND
    assert record.receipt_anchor == reference.sha256[:32]
    record_path = (
        checkout / "experiments/post_training/task_curation/datasets/claim_retirements" / (record.digest + ".json")
    )
    assert record_path.read_bytes() == record.encoded()


def test_retire_claim_is_a_noop_without_a_manual_row(tmp_path):
    checkout = _checkout_with_claims(tmp_path, {OTHER: [_claim()]})
    assert retire_claim(checkout, SOURCE, _policy(), _admission_reference()) is None
    document = json.loads((checkout / CLAIMS_DOCUMENT_RELPATH).read_text())
    assert document["claims"][OTHER] == {OTHER: [_claim()]}[OTHER]


def test_retire_claim_refuses_a_foreign_admission(tmp_path):
    checkout = _checkout_with_claims(tmp_path, {SOURCE: [_claim()]})
    with pytest.raises(ValueError, match="foreign admission"):
        retire_claim(checkout, SOURCE, _policy(source_id=OTHER), _admission_reference())


def test_retire_claim_refuses_a_non_repair_mode(tmp_path):
    checkout = _checkout_with_claims(tmp_path, {SOURCE: [_claim()]})
    with pytest.raises(ValueError, match="requires a repair admission"):
        retire_claim(checkout, SOURCE, _policy(mode=IngestMode.INGEST), _admission_reference())


def test_retire_claim_refuses_a_malformed_row(tmp_path):
    checkout = _checkout_with_claims(tmp_path, {SOURCE: [{"reason": "not-a-real-reason"}]})
    with pytest.raises(ValueError, match="malformed"):
        retire_claim(checkout, SOURCE, _policy(), _admission_reference())
    document = json.loads((checkout / CLAIMS_DOCUMENT_RELPATH).read_text())
    assert SOURCE in document["claims"]  # the malformed row is untouched


def test_retire_claim_tolerates_a_sealed_tree_without_the_document(tmp_path):
    """A sealed revision predating the claims document has nothing to retire.

    The landing flow runs current code against the sealed tree: the multiturnchat
    landing hit a FileNotFoundError on its df26ef1af7 tree, which predates the
    document entirely.
    """
    checkout = tmp_path / "sealed"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
    subprocess.run(["git", "config", "user.name", "Test Fixture"], cwd=checkout, check=True)
    subprocess.run(["git", "config", "user.email", "fixture@example.test"], cwd=checkout, check=True)
    (checkout / "seed.txt").write_text("seed\n")
    subprocess.run(["git", "add", "seed.txt"], cwd=checkout, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "sealed"], cwd=checkout, check=True)
    assert retire_claim(checkout, SOURCE, _policy(), _admission_reference()) is None


def test_no_source_carries_two_identical_claims():
    """The shared document holds at most one claim per (source, reason, evidence):
    the typed-closure guard refuses a second identical claim, and the corrective
    dedupe restored exactly that state after the swesmith double-record."""
    document = json.loads(exclusion_registry.CLAIMS_DOCUMENT.read_text())["claims"]
    for source_id, rows in document.items():
        keys = [json.dumps(row, sort_keys=True) for row in rows]
        assert len(keys) == len(set(keys)), f"{source_id} carries duplicate claims"


@pytest.mark.data_integration
def test_the_graded_receipts_record_the_durable_evidence_urls():
    """The projection refresh gave the actor census inputs durable s3 evidence
    URLs; the grading census receipts measure the same artifact and must carry
    the identical inputs — bind_grading_census compares every field, so the
    migration rewrote each affected grading receipt's evidence_url to its
    source's durable actor URL. The registry receipt lists the corrected
    sources; every corrected receipt carries the durable URL and none keeps a
    workspace path."""
    migration = json.loads(
        exclusion_registry.CLAIMS_DOCUMENT.parent.joinpath("grading-evidence-migration-receipt.json").read_text()
    )
    corrected = migration["corrected"]
    assert len(corrected) == 6, sorted(corrected)
    receipts = grading_census_receipts()
    for source_id, detail in sorted(corrected.items()):
        receipt = receipts[source_id]
        assert receipt is not None, source_id
        assert receipt.input.evidence_url == detail["to"], source_id
        assert receipt.input.evidence_url.startswith("s3://"), source_id
        assert not receipt.input.evidence_url.startswith("/workspace/"), source_id
