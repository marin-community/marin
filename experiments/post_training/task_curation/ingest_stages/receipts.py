# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage evidence bound to source policy, landed code and upstream receipts."""


from dataclasses import asdict

from marin.execution.artifact import Artifact
from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.atlas_db_models import PopulationPin, StageReceiptRow
from experiments.post_training.task_curation.atlas_db_store import AtlasDbStore, configured_atlas_store
from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.ingest_config import GIT_REVISION, IngestStage
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from infra.marina.apps.rl_data_catalog.server.source_identity import SourceId

STAGE_VERSIONS = {stage: "v1" for stage in IngestStage}

SHA256 = r"^[0-9a-f]{64}$"


class StageInputs(BaseModel):
    """The complete identity against which a cached stage must be checked."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage: IngestStage
    source_id: SourceId
    config_sha256: str = Field(pattern=SHA256)
    source_revision: str = Field(pattern=GIT_REVISION)
    worker_argv_sha256: str = Field(pattern=SHA256)
    dependencies: dict[IngestStage, ArtifactRef]
    artifacts: dict[str, ArtifactRef]

    def digest(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))


class StageReceipt(BaseModel):
    """Completed evidence only; incomplete stages never receive a resume receipt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    inputs: StageInputs
    outputs: dict[str, ArtifactRef] = Field(min_length=1)


class StageArtifact(Artifact):
    """The lazy graph stores the receipt's digest alongside the stage result."""

    receipt: ArtifactRef


def verify_evidence(references: list[ArtifactRef]) -> None:
    """Stream checksums without materializing evidence; call in the data's region."""
    for reference in references:
        if file_sha256(StoragePath(reference.uri)) != reference.sha256:
            raise ValueError(f"ingest evidence digest mismatch: {reference.uri}")


def verify_receipt_evidence(receipt: StageReceipt) -> None:
    verify_evidence(
        [*receipt.inputs.dependencies.values(), *receipt.inputs.artifacts.values(), *receipt.outputs.values()]
    )


def seal_receipt(output_root: str, receipt: StageReceipt) -> ArtifactRef:
    """Seal a completed stage at its input identity; changed results refuse reseal."""
    verify_receipt_evidence(receipt)
    path = prefix_join(output_root, f"{receipt.inputs.stage.value}/{receipt.inputs.digest()}/receipt.json")
    return seal_manifest(receipt.model_dump(mode="json"), path)


def load_receipt(reference: ArtifactRef, expected: StageInputs) -> StageReceipt:
    """Reuse only the graph's SHA-bound receipt for the exact current inputs."""
    receipt = StageReceipt.model_validate(read_ref(reference))
    if receipt.inputs != expected:
        raise ValueError("ingest receipt inputs changed; the stage must run for the new identity")
    verify_receipt_evidence(receipt)
    return receipt


def record_stage_receipt(store: AtlasDbStore, pin: PopulationPin, receipt: StageReceipt, reference: ArtifactRef) -> None:
    """Register verified stage evidence, binding the exact upstream population."""
    store.upsert_receipt(
        StageReceiptRow(
            source_id=receipt.inputs.source_id,
            pin_sha256=pin.digest(),
            stage=receipt.inputs.stage.value,
            impl_version=STAGE_VERSIONS[receipt.inputs.stage],
            receipt_sha256=reference.sha256,
            receipt_uri=reference.uri,
            passed=True,
            payload={"receipt": receipt.model_dump(mode="json"), "population_pin": asdict(pin)},
        )
    )


def stored_stage_receipt(
    store: AtlasDbStore, pin: PopulationPin, stage: IngestStage, source_id: str
) -> tuple[StageReceipt, ArtifactRef]:
    """Read current passing evidence from the DB; absent or failed stages cannot resume."""
    row = store.receipt(source_id, pin.digest(), stage.value, STAGE_VERSIONS[stage])
    if row is None or not row.passed:
        raise ValueError(f"Atlas has no passing {stage.value} receipt for {source_id} at this pin")
    if row.payload["population_pin"] != asdict(pin):
        raise ValueError("Atlas receipt population pin differs from its key")
    receipt = StageReceipt.model_validate(row.payload["receipt"])
    if receipt.inputs.stage != stage or receipt.inputs.source_id != source_id:
        raise ValueError("Atlas receipt identity differs from its key")
    reference = ArtifactRef(uri=row.receipt_uri, sha256=row.receipt_sha256)
    return receipt, reference


def seal_db_receipt(output_root: str, receipt: StageReceipt, pin: PopulationPin) -> ArtifactRef:
    reference = seal_receipt(output_root, receipt)
    with configured_atlas_store() as store:
        record_stage_receipt(store, pin, receipt, reference)
    return reference


def load_db_receipt(reference: ArtifactRef, expected: StageInputs, pin: PopulationPin) -> StageReceipt:
    with configured_atlas_store() as store:
        receipt, stored = stored_stage_receipt(store, pin, expected.stage, expected.source_id)
    if stored != reference or receipt.inputs != expected:
        raise ValueError("ingest receipt inputs changed; the stage must run for the new identity")
    # Bind the sealed document to the DB digest as well as checking regional outputs.
    if StageReceipt.model_validate(read_ref(reference)) != receipt:
        raise ValueError("Atlas receipt payload differs from its sealed document")
    verify_receipt_evidence(receipt)
    return receipt
