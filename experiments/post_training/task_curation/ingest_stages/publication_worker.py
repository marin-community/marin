# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run only publication with current code and explicitly cited earlier evidence."""

import argparse
import json
from pathlib import Path

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import canonical_sha256
from taskcompendium.runtime.local import local_factory

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.eligibility import require_current_starting_state
from experiments.post_training.task_curation.ingest_stages.graph import (
    IngestExecution,
    StageJob,
    execution_pin,
    parent_receipt,
)
from experiments.post_training.task_curation.ingest_stages.guard import (
    assert_bundle_allowed,
    converter_path,
    verify_source_witness,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestMode
from experiments.post_training.task_curation.ingest_stages.licensing import LicenseAssessment
from experiments.post_training.task_curation.ingest_stages.placement import regional_worker
from experiments.post_training.task_curation.ingest_stages.publication import publish_qualification
from experiments.post_training.task_curation.ingest_stages.publication_parent import (
    PARENT_ROLE,
    PublicationParent,
    publication_argv,
)
from experiments.post_training.task_curation.ingest_stages.qc import QCOutcome, QCRequest, sample_outcome
from experiments.post_training.task_curation.ingest_stages.receipts import (
    IngestStage,
    StageInputs,
    StageReceipt,
    seal_db_receipt,
    verify_evidence,
)
from experiments.post_training.task_curation.ingest_stages.worker import (
    LANDING_FILENAME,
    REPORT_FILENAME,
    WorkerPhase,
    WorkerRequest,
)
from experiments.post_training.task_curation.license_publication import require_publication_license
from experiments.post_training.task_curation.release_stages.manifest import read_ref
from experiments.post_training.task_curation.remediation_publish import retention_repo


def publication_job(request: WorkerRequest, repo_root: Path) -> StageJob:
    """Validate parent evidence in-region and preserve its producer identities."""
    current = request.execution
    parent_ref = current.initial_artifacts[PARENT_ROLE]
    binding = PublicationParent.model_validate(read_ref(parent_ref))
    origin = IngestExecution.model_validate(read_ref(binding.execution))
    if origin.policy != current.policy or origin.source_revision == current.source_revision:
        raise ValueError("Publication parent belongs to another policy or lacks a distinct producer")
    if file_sha256(StoragePath(str(converter_path(repo_root, current.policy)))) != binding.converter_sha256:
        raise ValueError("Publication converter differs from the sealed parent binding")
    receipt = parent_receipt(origin, IngestStage.SAMPLE_QC, binding.sample_receipt)
    require_current_starting_state(current.policy)
    assessment = LicenseAssessment.model_validate(read_ref(receipt.inputs.artifacts["license/assessment"]))
    require_publication_license(
        assessment.receipt,
        current.policy.source_id,
        current.policy.upstream.repository,
        current.policy.intended_use[0].value,
    )
    sample_request = QCRequest.model_validate(read_ref(receipt.outputs["request"]))
    if (sample_request.source_id, sample_request.source_revision) != (origin.policy.source_id, origin.source_revision):
        raise ValueError("SAMPLE request differs from the parent execution")
    outcome = QCOutcome.model_validate(read_ref(receipt.outputs["outcome"]))
    verified = sample_outcome(receipt.outputs["request"], outcome.job_id, 1 if outcome.review is None else 0)
    if outcome != verified:
        raise ValueError("Publication parent QC differs from verified observations")
    artifacts = {
        **receipt.inputs.artifacts,
        **{f"{IngestStage.SAMPLE_QC.value}/{name}": ref for name, ref in receipt.outputs.items()},
        **current.initial_artifacts,
    }
    inputs = StageInputs(
        stage=IngestStage.DECLARE,
        source_id=current.policy.source_id,
        config_sha256=current.policy.digest(),
        source_revision=current.source_revision,
        worker_argv_sha256=canonical_sha256({"argv": list(current.worker_argv)}),
        dependencies={IngestStage.SAMPLE_QC: binding.sample_receipt},
        artifacts=artifacts,
    )
    output = prefix_join(current.artifact_root, f"publication/{canonical_sha256(current.identity())}")
    return StageJob(execution=current, inputs=inputs, output_root=output)


def execute_request(request: WorkerRequest, workflow: IngestMode, repo_root: Path) -> dict:
    execution = request.execution
    if execution.policy.mode is not workflow or execution.worker_argv != publication_argv(workflow.value):
        raise ValueError("Publication argv or workflow differs from the reviewed execution")
    if request.phase not in (WorkerPhase.PREFLIGHT, WorkerPhase.PUBLICATION):
        raise ValueError("Publication worker refuses preparation or full-graph execution")
    if execution.source_revision != request.witness.source_revision:
        raise ValueError("Publication execution differs from the worker witness")
    verify_source_witness(repo_root, execution.policy, request.witness)
    if PARENT_ROLE not in execution.initial_artifacts:
        raise ValueError("Publication continuation requires an explicit sealed parent")
    repo = retention_repo(execution.policy.source_id, execution.source_revision)
    identity = canonical_sha256(execution.identity())
    if request.phase is WorkerPhase.PREFLIGHT:
        return {
            "phase": request.phase.value,
            "execution_sha256": identity,
            "publication_repo": repo,
            "stages": [IngestStage.DECLARE.value],
            "parent": execution.initial_artifacts[PARENT_ROLE].model_dump(mode="json"),
        }
    configure_coreweave_s3()
    regional_worker(execution.policy.cluster, execution.artifact_root, execution.artifact_root)
    assert_bundle_allowed(repo_root, execution.policy, request.witness, repo_root / LANDING_FILENAME)
    local_factory()
    job = publication_job(request, repo_root)
    verify_evidence([*job.inputs.dependencies.values(), *job.inputs.artifacts.values()])
    outputs = publish_qualification(job)
    receipt = seal_db_receipt(
        job.output_root, StageReceipt(inputs=job.inputs, outputs=outputs), execution_pin(job.execution)
    )
    result = {
        "phase": request.phase.value,
        "execution_sha256": identity,
        "parent": execution.initial_artifacts[PARENT_ROLE].model_dump(mode="json"),
        "stage_receipt": receipt.model_dump(mode="json"),
        "outputs": {name: ref.model_dump(mode="json") for name, ref in outputs.items()},
    }
    reference = seal_manifest(result, prefix_join(execution.artifact_root, f"{request.phase.value}-report.json"))
    return {**result, "report": reference.model_dump(mode="json")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", type=IngestMode, choices=list(IngestMode), required=True)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    request = WorkerRequest.model_validate_json(args.request.read_bytes())
    result = execute_request(request, args.workflow, Path(__file__).resolve().parents[4])
    Path(REPORT_FILENAME).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
