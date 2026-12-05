# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Commit a completed qualification and superseded claims through Atlas Postgres."""

from dataclasses import replace

from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.atlas_db_models import SourceRegistryRow, StageReceiptRow
from experiments.post_training.task_curation.atlas_db_store import AtlasDbStore
from experiments.post_training.task_curation.ingest_stages.eligibility import require_db_starting_state
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution, execution_pin
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef


def commit_qualification(
    store: AtlasDbStore,
    execution: IngestExecution,
    report: ArtifactRef,
    declaration: dict,
) -> str:
    """Serialize lifecycle transitions and retain retired claims in the decision receipt."""
    source_id = execution.policy.source_id
    if declaration["id"] != source_id:
        raise ValueError("Completed declaration belongs to another source")
    identity = canonical_sha256({"execution": execution.identity(), "report": report.model_dump(mode="json")})
    with store.connection.begin_nested():
        # NOWAIT makes competing work explicit instead of waiting behind a writer.
        current = store.source(source_id, lock=True)
        if current is not None and current.metadata.get("qualification_sha256") == identity:
            if current.metadata["declaration"] != declaration:
                raise ValueError("Saved qualification differs from its completed declaration")
            return identity
        require_db_starting_state(execution.policy, store)
        row = SourceRegistryRow.from_declaration(declaration)
        if row.status == "Available" and (row.exclusion_claims or row.pending_claims):
            raise ValueError("Available qualification still carries unresolved lifecycle claims")
        store.upsert_receipt(
            StageReceiptRow(
                source_id=source_id,
                pin_sha256=execution_pin(execution).digest(),
                stage="qualification",
                impl_version="v1",
                receipt_sha256=report.sha256,
                receipt_uri=report.uri,
                passed=True,
                payload={
                    "execution": execution.identity(),
                    "declaration": declaration,
                    "retired_claims": [] if current is None else current.exclusion_claims,
                    "population_pin": {
                        "dataset_id": execution.policy.upstream.repository,
                        "dataset_revision": execution.policy.upstream.revision,
                    },
                },
            )
        )
        store.upsert_source(
            replace(
                row,
                converter_module=execution.policy.converter_module,
                metadata={
                    **row.metadata,
                    "qualification_sha256": identity,
                    "receipt_pin_sha256": execution_pin(execution).digest(),
                },
            )
        )
    return identity
