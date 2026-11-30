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
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestMode
from experiments.post_training.task_curation.registry import RegistryReference

SOURCE = "TaskTrove:laion__magicoder-v4"
OTHER = "TaskTrove:laion__magicoder-elsewhere"


def _claim(reason: str = "no-supported-backend", message: str = "ruled exclusion") -> dict:
    return {
        "reason": reason,
        "evidence": {"kind": "note", "message": message, "uri": None, "sha256": None},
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
    record = retire_claim(checkout, SOURCE, _policy(), reference)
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
