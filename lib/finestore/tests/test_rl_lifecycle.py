# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Catalog lifecycle imports preserve intake identity and typed decision evidence."""

from finestore.rl.curation import SourceUse
from finestore.rl.lifecycle import LifecycleRow
from finestore.rl.status_taxonomy import (
    DataRestriction,
    ExclusionClaim,
    ExclusionEvidence,
    ExclusionEvidenceKind,
    ExclusionReason,
    PendingStage,
    SourceStatus,
    remediation_owner,
)


def test_unpinned_intake_roundtrips_through_catalog_storage_without_a_payload_version():
    intake = LifecycleRow(
        id="Marin:intake",
        display_name="Marin · intake",
        status=SourceStatus.PENDING,
        stage=PendingStage.INTAKE_QUEUED,
        owner="pending-sweep",
    )
    stored = intake.storage_row()
    assert stored["status"] == "Pending" and stored["stage"] == "Intake queued"
    restored = LifecycleRow.model_validate(
        {**stored["record"], **{key: stored[key] for key in ("id", "status", "stage")}}
    )
    assert restored == intake
    assert {"actor_census_input", "dataset_revision", "source_version", "release_id"}.isdisjoint(stored["record"])


def test_excluded_catalog_import_preserves_qualification_provenance_and_restriction_tier():
    claim = ExclusionClaim(
        reason=ExclusionReason.RECIPE_DRIFT,
        evidence=ExclusionEvidence(
            kind=ExclusionEvidenceKind.RECEIPT,
            message="The sealed grader helper predates the current main definition",
            uri="s3://fixture/recipe-comparison.json",
            sha256="a" * 64,
        ),
    )
    row = LifecycleRow(
        id="Marin:private-eval",
        display_name="Marin · private-eval",
        status=SourceStatus.EXCLUDED,
        exclusion_claims=(claim,),
        owner=remediation_owner((claim.reason,)).value,
        intended_use=SourceUse.EVAL,
        data_restriction=DataRestriction.PRIVATE_ALWAYS,
        content_withheld=True,
    )
    stored = row.storage_row()
    restored = LifecycleRow.model_validate(
        {**stored["record"], **{key: stored[key] for key in ("id", "status", "stage")}}
    )
    assert restored.exclusion_claims == (claim,)
    assert restored.owner == "repair-env-grader-lexical"
    assert restored.intended_use is SourceUse.EVAL
    assert restored.data_restriction is DataRestriction.PRIVATE_ALWAYS and restored.content_withheld


def test_drifted_lifecycle_row_roundtrips_without_a_pending_stage():
    row = LifecycleRow(
        id="Marin:drifted",
        display_name="Marin · drifted",
        status=SourceStatus.DRIFTED,
        owner="atlas-v2",
    )
    stored = row.storage_row()
    assert stored["status"] == "Drifted" and stored["stage"] is None
    restored = LifecycleRow.model_validate(
        {**stored["record"], **{key: stored[key] for key in ("id", "status", "stage")}}
    )
    assert restored.status is SourceStatus.DRIFTED
