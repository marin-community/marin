# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind a new publication execution to a sealed earlier SAMPLE stage."""

import hashlib
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.graph import (
    IngestExecution,
    require_parent_identity,
)
from experiments.post_training.task_curation.ingest_stages.guard import converter_path
from experiments.post_training.task_curation.ingest_stages.receipts import (
    SHA256,
    IngestStage,
    StageArtifact,
    StageReceipt,
)
from experiments.post_training.task_curation.ingest_stages.resume import frozen_execution
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref

PARENT_ROLE = "publication-parent"
PUBLICATION_MODULE = "experiments.post_training.task_curation.ingest_stages.publication_worker"


class PublicationParent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    execution: ArtifactRef
    sample_receipt: ArtifactRef
    converter_sha256: str = Field(pattern=SHA256)


def publication_argv(workflow: str) -> tuple[str, ...]:
    return (
        "uv",
        "run",
        "--no-sync",
        "python",
        "-m",
        PUBLICATION_MODULE,
        "--workflow",
        workflow,
        "--request",
        "atlas-ingest-request.json",
    )


def publication_inputs_sha256(execution: IngestExecution) -> str:
    return canonical_sha256({name: ref.sha256 for name, ref in execution.initial_artifacts.items()})


def publication_execution(current: IngestExecution, revision: str, repo_root: Path, output: Path) -> IngestExecution:
    """Read only small producer metadata; regional workers verify full evidence."""
    origin = frozen_execution(current, revision, repo_root)
    if origin.source_revision == current.source_revision:
        raise ValueError("A publication continuation requires a distinct current code identity")
    original = StoragePath(origin.artifact_root) / "execution.json"
    prepared = StoragePath(origin.artifact_root) / "prepare-report.json"
    if not prepared.exists():
        raise ValueError("Publication continuation requires a completed prepare report")
    report = read_ref(ArtifactRef(uri=str(prepared), sha256=file_sha256(prepared)))
    if report["execution_sha256"] != canonical_sha256(origin.identity()):
        raise ValueError("Prepare report belongs to another sealed execution")
    # The producer's authoritative output location resolves the standard artifact record.
    sample_root = StoragePath(report["qc_outcome_uri"]).parent
    sample_ref = StageArtifact.raw_load(str(sample_root)).receipt
    receipt = StageReceipt.model_validate(read_ref(sample_ref))
    require_parent_identity(origin, IngestStage.SAMPLE_QC, receipt)
    module = converter_path(repo_root, current.policy)
    relative = module.relative_to(repo_root).as_posix()
    original_bytes = subprocess.check_output(["git", "show", f"{origin.source_revision}:{relative}"], cwd=repo_root)
    converter_sha256 = hashlib.sha256(original_bytes).hexdigest()
    if file_sha256(StoragePath(str(module))) != converter_sha256:
        raise ValueError("The converter changed; publication-only continuation is ineligible")
    parent = PublicationParent(
        execution=ArtifactRef(uri=str(original), sha256=file_sha256(original)),
        sample_receipt=sample_ref,
        converter_sha256=converter_sha256,
    )
    reference = seal_manifest(parent.model_dump(mode="json"), str(output / "publication-parent.json"))
    execution = current.model_copy(
        update={
            "worker_argv": publication_argv(current.policy.mode.value),
            "initial_artifacts": {**current.initial_artifacts, PARENT_ROLE: reference},
        }
    )
    return execution.model_copy(
        update={
            "artifact_root": prefix_join(
                current.artifact_root, f"publication-continuations/{publication_inputs_sha256(execution)}"
            )
        }
    )
