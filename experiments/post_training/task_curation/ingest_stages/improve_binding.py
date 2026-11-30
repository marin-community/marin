# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The binding-reconciliation declare branch: prove zero byte change, seal the binding.

A reconciliation execution has no candidate release: its upstream pin re-states the served
declaration pin, so the graph's stored-byte proof must show every served row unchanged
(DESIGN section 2.5). The declare stage verifies the re-measured census receipt binds the
served pin exactly — declaration pin ↔ receipt recorded inputs ↔ measured counts — and
seals the reconciliation record the landing binds beside the unchanged declaration pin.
The served ``source_version`` and its populations stay unchanged; no content version is
manufactured.
"""

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.storage_path import prefix_join

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.census_binding import (
    ActorCensusReceipt,
    check_receipt_evidence,
    integrity_summary_for_actor,
    receipt_from_census,
)
from experiments.post_training.task_curation.ingest_stages.graph import StageJob
from experiments.post_training.task_curation.ingest_stages.improve_diff import RowDiffManifest
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    ImprovementChange,
    IngestMode,
)
from experiments.post_training.task_curation.lexical_artifacts import ActorCensus
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref

RECONCILIATION_OUTPUT = "binding-reconciliation"
"""The reconciliation declare stage's record output name."""


class BindingReconciliationRecord(BaseModel):
    """The sealed binding-only record of one reconciliation execution (DESIGN section 2.5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    dataset_id: str
    dataset_revision: str
    """The served declaration pin; the landing re-states it unchanged."""
    changes: tuple[ImprovementChange, ...]
    evidence: str
    """The pinned gap record the reconciliation answers to."""
    population_count: int = Field(gt=0)
    """The served population count, unchanged: served == candidate == kept-unchanged."""
    census_receipt: ActorCensusReceipt
    """The re-measured census receipt that now binds the served pin."""
    census_receipt_uri: str
    census_receipt_sha256: str
    diff_manifest: ArtifactRef
    """The convert stage's stored-byte identity proof (every row kept-unchanged)."""


def census_receipt_binding(receipt: ActorCensusReceipt) -> tuple[str, str]:
    """The dataset pin a census receipt's recorded measurement binds."""
    return receipt.measurement.dataset_id, receipt.measurement.dataset_revision


def reconcile_census_receipt(receipt: ActorCensusReceipt, declaration: Mapping) -> None:
    """Refuse a census receipt whose recorded inputs do not bind the served declaration pin.

    The receipt must name the declaration's dataset pin, claim the declaration's population
    count, and be supported by its own sealed evidence (the re-pin-without-census guard).
    """
    bound = census_receipt_binding(receipt)
    declared = (declaration["dataset_id"], declaration["dataset_revision"])
    if bound != declared:
        raise ValueError(
            f"BINDING_UNRESOLVABLE: the census receipt binds {bound[0]}@{bound[1]}, not the served "
            f"declaration pin {declared[0]}@{declared[1]}"
        )
    if receipt.input.measured_tasks != declaration["task_count"]:
        raise ValueError(
            f"BINDING_UNRESOLVABLE: the census receipt measures {receipt.input.measured_tasks} tasks, "
            f"not the served declaration's {declaration['task_count']}"
        )
    check_receipt_evidence(receipt)


def reconciliation_declare_record(job: StageJob) -> dict[str, ArtifactRef]:
    """The reconciliation DECLARE branch: verify the binding and seal the record.

    Fails closed unless the convert stage's diff proves every served row kept-unchanged and
    the re-measured census receipt binds the served declaration pin. The source_version and
    populations stay unchanged; the landing records the corrected binding only.
    """
    policy = job.execution.policy
    if policy.mode is not IngestMode.IMPROVE or policy.improvement is None:
        raise ValueError("the reconciliation record requires an improve policy with a typed improvement block")
    if policy.improvement.changes != (ImprovementChange.BINDING_RECONCILIATION,):
        raise ValueError("the reconciliation record requires binding-reconciliation as the sole change")
    diff_ref = job.inputs.artifacts.get("convert/improve-diff")
    if diff_ref is None:
        raise ValueError("the reconciliation declare requires the convert stage's improve-diff manifest")
    manifest = RowDiffManifest.model_validate(read_ref(diff_ref))
    if manifest.improved_count or manifest.dropped_count or manifest.unchanged_count != manifest.served_count:
        raise ValueError(
            f"CHANGE_CLASS_REFUSED: binding-reconciliation changes no TaskSpec bytes, but the diff "
            f"records {manifest.improved_count} improved and {manifest.dropped_count} dropped rows — "
            "the gap re-routes to the class matching the measured change, or to exclusion"
        )
    starting_ref = job.inputs.artifacts.get("starting-declarations")
    if starting_ref is None:
        raise ValueError("the reconciliation declare requires the captured starting declaration")
    starting = read_ref(starting_ref).get(policy.source_id)
    if starting is None:
        raise ValueError("the reconciliation declare requires the captured starting declaration")
    census_ref = job.inputs.artifacts.get("census/actor-integrity")
    if census_ref is None:
        raise ValueError("the reconciliation declare requires the census stage's actor-integrity census")
    census = ActorCensus.model_validate(read_ref(census_ref))
    record = census.model_dump(mode="json")
    receipt = receipt_from_census(
        record, integrity_summary_for_actor(record, {**record, "summary": census.integrity_contracts})
    )
    if census.task_count != manifest.served_count:
        raise ValueError(
            f"BINDING_UNRESOLVABLE: the census measures {census.task_count} tasks, not the served "
            f"population's {manifest.served_count}"
        )
    reconcile_census_receipt(receipt, starting)
    record_ref = seal_manifest(
        BindingReconciliationRecord(
            source_id=policy.source_id,
            dataset_id=starting["dataset_id"],
            dataset_revision=starting["dataset_revision"],
            changes=policy.improvement.changes,
            evidence=policy.improvement.evidence,
            population_count=manifest.served_count,
            census_receipt=receipt,
            census_receipt_uri=census_ref.uri,
            census_receipt_sha256=census_ref.sha256,
            diff_manifest=diff_ref,
        ).model_dump(mode="json"),
        prefix_join(job.output_root, "binding-reconciliation.json"),
    )
    return {RECONCILIATION_OUTPUT: record_ref}
