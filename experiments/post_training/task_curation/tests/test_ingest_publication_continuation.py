# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.graph import execution_pin
from experiments.post_training.task_curation.ingest_stages.guard import SourceWitness, converter_path
from experiments.post_training.task_curation.ingest_stages.licensing import LicenseAssessment
from experiments.post_training.task_curation.ingest_stages.publication_parent import (
    PARENT_ROLE,
    PublicationParent,
    publication_argv,
)
from experiments.post_training.task_curation.ingest_stages.publication_worker import publication_job
from experiments.post_training.task_curation.ingest_stages.qc import sample_outcome
from experiments.post_training.task_curation.ingest_stages.receipts import (
    IngestStage,
    StageInputs,
    StageReceipt,
    seal_db_receipt,
)
from experiments.post_training.task_curation.ingest_stages.worker import WorkerPhase, WorkerRequest, worker_argv
from experiments.post_training.task_curation.release_stages.manifest import read_ref
from experiments.post_training.task_curation.tests.license_fixtures import fixture_license

REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def publication_request(completed_campaign, staged_job, tmp_path):
    request_ref, campaign, _ = completed_campaign
    policy = staged_job.execution.policy.model_copy(update={"source_id": campaign.source_id})
    origin = staged_job.execution.model_copy(update={"policy": policy, "worker_argv": worker_argv(policy.mode)})
    assessment = LicenseAssessment(
        input_sha256="a" * 64,
        checker_version="fixture",
        source_id=policy.source_id,
        dataset_id=policy.upstream.repository,
        revision=policy.upstream.revision,
        inherited=False,
        disposition="permit",
        receipt=fixture_license(policy.source_id, policy.upstream.repository, policy.upstream.revision),
        checks={},
        refusals=(),
    )
    inputs = StageInputs(
        stage=IngestStage.SAMPLE_QC,
        source_id=policy.source_id,
        config_sha256=policy.digest(),
        source_revision=origin.source_revision,
        worker_argv_sha256=canonical_sha256({"argv": list(origin.worker_argv)}),
        dependencies={},
        artifacts={
            "license/assessment": seal_manifest(assessment.model_dump(mode="json"), str(tmp_path / "license.json")),
            "catalog-declarations": seal_manifest({"old": "catalog"}, str(tmp_path / "old-catalog.json")),
        },
    )
    outcome = sample_outcome(request_ref, "fixture-sample-job", 0)
    outcome_ref = seal_manifest(outcome.model_dump(mode="json"), str(tmp_path / "outcome.json"))
    old_receipt = seal_db_receipt(
        str(tmp_path / "old"),
        StageReceipt(inputs=inputs, outputs={"request": request_ref, "outcome": outcome_ref}),
        execution_pin(origin),
    )
    origin_ref = seal_manifest(origin.model_dump(mode="json"), str(tmp_path / "origin.json"))
    binding = PublicationParent(
        execution=origin_ref,
        sample_receipt=old_receipt,
        converter_sha256=file_sha256(StoragePath(str(converter_path(REPO_ROOT, policy)))),
    )
    parent = seal_manifest(binding.model_dump(mode="json"), str(tmp_path / "parent.json"))
    current = origin.model_copy(
        update={
            "source_revision": "b" * 40,
            "artifact_root": str(tmp_path / "new-publication"),
            "worker_argv": publication_argv(policy.mode.value),
            "initial_artifacts": {
                PARENT_ROLE: parent,
                "starting-declarations": seal_manifest({}, str(tmp_path / "starting.json")),
                "catalog-declarations": seal_manifest({"fresh": "catalog"}, str(tmp_path / "fresh.json")),
            },
        }
    )
    witness = SourceWitness(
        source_revision=current.source_revision, policy_sha256=policy.digest(), files={"fixture.py": "a" * 64}
    )
    return WorkerRequest(phase=WorkerPhase.PUBLICATION, execution=current, witness=witness), binding


def test_publication_uses_new_producer_and_fresh_catalog_without_relabeling_old_evidence(publication_request):
    request, binding = publication_request
    original = StoragePath(binding.sample_receipt.uri).read_bytes()
    job = publication_job(request, REPO_ROOT)
    assert job.inputs.source_revision == request.execution.source_revision == "b" * 40
    assert job.execution.source_revision == "b" * 40
    assert read_ref(binding.execution)["source_revision"] == "a" * 40
    assert job.inputs.dependencies == {IngestStage.SAMPLE_QC: binding.sample_receipt}
    assert read_ref(job.inputs.artifacts["catalog-declarations"]) == {"fresh": "catalog"}
    assert StoragePath(job.output_root).relative_to(StoragePath(request.execution.artifact_root))
    assert StoragePath(binding.sample_receipt.uri).read_bytes() == original


def test_publication_refuses_corrupt_parent_evidence(publication_request):
    request, binding = publication_request
    StoragePath(binding.sample_receipt.uri).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        publication_job(request, REPO_ROOT)


def test_publication_refuses_a_changed_converter(publication_request, tmp_path):
    request, _ = publication_request
    relative = converter_path(REPO_ROOT, request.execution.policy).relative_to(REPO_ROOT)
    module = tmp_path / "changed-checkout" / relative
    module.parent.mkdir(parents=True)
    module.write_text("changed converter bytes\n")
    with pytest.raises(ValueError, match="converter differs"):
        publication_job(request, tmp_path / "changed-checkout")
