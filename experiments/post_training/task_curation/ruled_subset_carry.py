# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Carry unchanged review observations and zero-overlap marks onto a verified subset."""

import hashlib

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.curation import ContentEvidenceReference, LexicalContaminationEvidence
from marin.execution.artifact import ArtifactRecord, result_type_name, write_record
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256

from experiments.post_training.task_curation.lexical_scan import DROP_SCHEMA
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.ruled_subset_evidence import RuledSubsetProof, evidence_document
from experiments.post_training.task_curation.ruled_subset_population import row_identity
from experiments.post_training.task_curation.sample_qc import panel_task_runtimes
from experiments.post_training.task_curation.sample_qc_artifacts import SampleInventory, SampleQCReview
from experiments.post_training.task_curation.sample_qc_binding import SampleQCReceipt
from experiments.post_training.task_curation.sample_qc_receipts import sample_qc_receipt


def carry_sample(
    parent: SampleQCReceipt,
    inventory: SampleInventory,
    proof_ref: ContentEvidenceReference,
    proof: RuledSubsetProof,
    output_root: str,
) -> SampleQCReceipt:
    """Recompute the old observations against the identical freshly inventoried panel."""
    if RuledSubsetProof.model_validate(evidence_document(proof_ref)) != proof:
        raise ValueError("Sample carry differs from its sealed subset proof")
    panel, old, current = parent.review.panel, proof.original_input, proof.current_input
    if (
        parent.source_id,
        panel.dataset_id,
        panel.dataset_revision,
        panel.converter_version,
        panel.task_specs_sha256,
        panel.retained_tasks,
    ) != (
        proof.source_id,
        old.dataset_id,
        old.dataset_revision,
        old.converter_version,
        old.task_specs_sha256,
        old.measured_tasks,
    ):
        raise ValueError("Sample carry belongs to another parent source or census")
    if (
        inventory.source_id,
        inventory.dataset_id,
        inventory.dataset_revision,
        inventory.converter_version,
        inventory.task_specs_sha256,
        inventory.retained_tasks,
    ) != (
        proof.source_id,
        current.dataset_id,
        current.dataset_revision,
        current.converter_version,
        current.task_specs_sha256,
        current.measured_tasks,
    ):
        raise ValueError("Sample carry does not bind the freshly measured subset census")
    if sample_qc_receipt(parent.review.path) != parent:
        raise ValueError("Sample carry differs from its original physical observations")
    panel_task_runtimes(inventory.qc_panel())
    with StoragePath(parent.review.panel.panel_path).open("rb") as stream:
        old_rows = pq.read_table(stream).to_pylist()
    with StoragePath(inventory.panel_path).open("rb") as stream:
        rows = pq.read_table(stream).to_pylist()
    if old_rows != rows:
        raise ValueError("Ruled subset changes the seeded content panel; new observations are required")
    retained = {row.task_id: row for row in proof.retained}
    for row in rows:
        identity = row_identity({**row, "task_sha256": hashlib.sha256(row["task_spec"].encode()).hexdigest()})
        if retained.get(identity.task_id) != identity:
            raise ValueError("Carried sample task or runtime differs from the verified subset")
    root = StoragePath(output_root)
    derived = inventory.model_copy(
        update={
            "evidence_url": str(root / "panel-summary.json"),
            "carry_forward": (
                f"Existing observations from {parent.review.path}; byte-preserving ruled subset "
                f"{proof_ref.uri} sha256:{proof_ref.sha256}; no new model reviews."
            ),
        }
    )
    seal(derived.evidence_url, derived.model_dump(mode="json"))
    review = parent.review.model_copy(update={"path": str(root / "review"), "panel": derived.qc_panel()})
    write_record(
        ArtifactRecord(
            output_path=review.path, result_type=result_type_name(SampleQCReview), result=review.result_payload()
        )
    )
    return sample_qc_receipt(review.path)


def carry_zero_overlap(
    parent: LexicalContaminationEvidence, proof_ref: ContentEvidenceReference, proof: RuledSubsetProof, output_root: str
) -> LexicalContaminationEvidence:
    """Filter existing zero-overlap marks; the recorded corpus and filters remain frozen."""
    if RuledSubsetProof.model_validate(evidence_document(proof_ref)) != proof:
        raise ValueError("Lexical carry differs from its sealed subset proof")
    old = proof.original_input
    if (parent.input_dataset_id, parent.input_dataset_revision, parent.converter_revision, parent.measured_tasks) != (
        old.dataset_id,
        old.dataset_revision,
        old.converter_revision,
        old.measured_tasks,
    ):
        raise ValueError("Lexical carry belongs to another exact parent population")
    if (
        any(
            (
                parent.contaminated_tasks,
                parent.contaminated_fraction,
                parent.max_overlap,
                parent.mean_max_overlap,
                parent.p95_max_overlap,
                parent.matched_evals,
            )
        )
        or parent.receipt is None
    ):
        raise ValueError("Only a complete zero-overlap measurement can use this subset derivation")
    if parent.receipt.dropped_tasks or parent.receipt.duplicate_dropped_tasks:
        raise ValueError("Zero-overlap carry cannot inherit another retention decision")
    if parent.receipt.release is None:
        raise ValueError("Ruled subset publication requires a private retained training release")
    root = StoragePath(output_root)
    kept = {row.task_id for row in proof.retained}
    original = {row.task_id for row in proof.original}
    seen, input_marks, output_marks = set(), [], []
    for index, path in enumerate(sorted((StoragePath(parent.task_flags_uri) / "*.parquet").glob(), key=str)):
        input_marks.append({"uri": str(path), "sha256": file_sha256(path)})
        with path.open("rb") as stream:
            parquet = pq.ParquetFile(stream)
            selected = []
            for batch in parquet.iter_batches(batch_size=1000):
                for row in batch.to_pylist():
                    if row["id"] in seen or row["max_overlap"] != 0 or row["contaminated"]:
                        raise ValueError("Parent lexical marks are repeated or do not have zero overlap")
                    seen.add(row["id"])
                    if row["id"] in kept:
                        selected.append(row)
        target = root / "task_flags" / f"part-{index:06d}.parquet"
        with target.open("wb", auto_mkdir=True) as stream:
            pq.write_table(pa.Table.from_pylist(selected, schema=parquet.schema_arrow), stream, compression="zstd")
        output_marks.append({"uri": str(target), "sha256": file_sha256(target)})
    if seen != original:
        raise ValueError("Parent lexical marks do not cover the complete original cohort")
    drops = root / "drop_manifest.parquet"
    with drops.open("wb", auto_mkdir=True) as stream:
        pq.write_table(pa.Table.from_pylist([], schema=DROP_SCHEMA), stream)
    current = proof.current_input
    release = parent.receipt.release.model_copy(
        update={
            "dataset_id": current.dataset_id,
            "dataset_revision": current.dataset_revision,
            "original_dataset_id": old.dataset_id,
            "original_dataset_revision": old.dataset_revision,
            "drop_manifest_uri": str(drops),
        }
    )
    receipt = parent.receipt.model_copy(update={"retained_tasks": current.measured_tasks, "release": release})
    evidence = LexicalContaminationEvidence.model_validate(
        {
            **parent.model_dump(mode="json"),
            "input_dataset_id": current.dataset_id,
            "input_dataset_revision": current.dataset_revision,
            "converter_revision": current.converter_revision,
            "measured_tasks": current.measured_tasks,
            "task_flags_uri": str(root / "task_flags"),
            "evidence_url": str(root / "derivation.json"),
            "receipt": receipt.model_dump(mode="json"),
        }
    )
    seal(
        evidence.evidence_url,
        {
            "kind": "atlas-zero-overlap-subset-derivation-v1",
            "subset_proof": proof_ref.model_dump(mode="json"),
            "original_measurement": parent.model_dump(mode="json"),
            "derived_measurement": evidence.model_dump(mode="json"),
            "input_marks": input_marks,
            "output_marks": output_marks,
            "scanner_executions": 0,
        },
    )
    return evidence
