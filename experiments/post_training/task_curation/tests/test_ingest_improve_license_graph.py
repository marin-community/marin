# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The improve license gate end to end: the re-measured assessment feeds stage-upstream.

The RST prepare's measured defect (2026-11-30): a carried LICENSE stage receipt cannot
produce the ``license/assessment`` artifact stage-upstream's acquisition consumes, because
the assessment binds the stage's current inputs. The improve license gate re-measures
through the generic handler — the registered receipt carries the license determination via
the license context — and this test drives the real handlers through the graph's
execute_stage: LICENSE re-measures, then STAGE_UPSTREAM acquires the staged candidate
bytes against the fresh assessment.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseReceipt
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution, StageJob, execute_stage
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestStage
from experiments.post_training.task_curation.ingest_stages.licensing import (
    LicenseContext,
    LicenseDisposition,
    license_stage,
)
from experiments.post_training.task_curation.ingest_stages.receipts import StageInputs, load_receipt
from experiments.post_training.task_curation.ingest_stages.upstream import stage_upstream
from experiments.post_training.task_curation.license_resolution import license_evidence
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref

REVISION = "0" * 40
SHA = "0" * 64
SOURCE_ID = "RST:laion/rts-1k-rootless-apptainer"
REPOSITORY = "open-athena/atlas-oracle-1e0af0ebe59e0eb380bf-repaired-20261127-v4"


def improve_policy() -> IngestConfig:
    return IngestConfig.model_validate(
        {
            "source_id": SOURCE_ID,
            "upstream": {"repository": REPOSITORY, "revision": REVISION, "path": "tasks.parquet"},
            "intended_use": ["train"],
            "converter_module": "experiments.post_training.task_curation.datasets.rst_improve",
            "cluster": "cw-us-east-02a",
            "mode": "improve",
            "improvement": {
                "changes": ["environment-rebuild", "ruled-row-exclusion"],
                "evidence": f"hf://datasets/a/b@{REVISION}/record.json",
                "build_context_root": "s3://bucket/contexts/",
            },
        }
    )


def execution(policy: IngestConfig, root: Path, initial: dict[str, ArtifactRef]) -> IngestExecution:
    return IngestExecution(
        policy=policy,
        source_revision=REVISION,
        artifact_version="2026.11.30.1",
        artifact_root=str(root / "artifacts"),
        worker_argv=("uv", "run", "python"),
        initial_artifacts=initial,
    )


def stage_inputs(
    policy: IngestConfig, execution: IngestExecution, stage: IngestStage, artifacts: dict[str, ArtifactRef]
) -> StageInputs:
    return StageInputs(
        stage=stage,
        source_id=policy.source_id,
        config_sha256=policy.digest(),
        source_revision=execution.source_revision,
        worker_argv_sha256=canonical_sha256({"argv": list(execution.worker_argv)}),
        dependencies={},
        artifacts=artifacts,
    )


def task_spec_document(doc_id: str) -> dict:
    return {
        "id": doc_id,
        "context": {"events": [{"type": "message", "role": "user", "content": "solve it"}]},
        "environment_requirements": {"docker_image": None, "docker_build": None},
        "grader": {"kind": "script", "environment": {"docker_image": None}},
        "labels": {},
        "resources": {"oracle": []},
    }


def served_release(root: Path, identities: list[str]) -> ArtifactRef:
    document = {
        "rows": [
            {"locator": f"tasks.parquet:{index}", "normalized": task_spec_document(identity)}
            for index, identity in enumerate(identities)
        ]
    }
    return seal_manifest(document, str(root / "served-release.json"))


def license_context(policy: IngestConfig, root: Path) -> ArtifactRef:
    receipt = LicenseReceipt(
        resolver_version=LICENSE_RESOLVER_VERSION,
        source_id=SOURCE_ID,
        dataset_id=REPOSITORY,
        revision=REVISION,
        resolved_at=datetime(2026, 11, 30, tzinfo=UTC).isoformat(),
        evidence=[license_evidence("https://example.test/LICENSE", b"SPDX-License-Identifier: MIT\n", "license_file")],
        bundled_third_party=False,
        model_generated_outputs=False,
    )
    context = LicenseContext(
        source_id=SOURCE_ID,
        policy_sha256=policy.digest(),
        registry_sha256=SHA,
        ingest_record=receipt,
        repackager=False,
    )
    return seal_manifest(context.model_dump(mode="json"), str(root / "license-context.json"))


def release_parquet(root: Path, name: str, identities: list[str]) -> ArtifactRef:
    documents = [(identity, json.dumps(task_spec_document(identity))) for identity in identities]
    table = pa.table(
        {
            "id": [identity for identity, _ in documents],
            "task_spec": [serialized for _, serialized in documents],
            "task_sha256": [hashlib.sha256(serialized.encode()).hexdigest() for _, serialized in documents],
        }
    )
    path = root / name
    pq.write_table(table, str(path))
    return ArtifactRef(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_improve_license_remeasure_feeds_stage_upstream(tmp_path, monkeypatch) -> None:
    """The real handlers chain through the graph's execute_stage: the re-measured license
    assessment flows into stage-upstream's acquisition dependency check."""
    policy = improve_policy()
    served = served_release(tmp_path, ["rst-validated-0", "rst-validated-1"])
    initial = {"license-context": license_context(policy, tmp_path), "served-release": served}
    exe = execution(policy, tmp_path, initial)
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.placement.regional_worker",
        lambda *args, **kwargs: "us-east-1",
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.upstream.regional_worker",
        lambda *args, **kwargs: "us-east-1",
    )

    # LICENSE re-measures through the generic handler: the registered receipt carries the
    # determination, and the assessment binds this stage's current inputs.
    license_job = StageJob(
        execution=exe,
        inputs=stage_inputs(policy, exe, IngestStage.LICENSE, dict(initial)),
        output_root=str(tmp_path / "license-out"),
    )
    license_artifact = execute_stage(license_stage, license_job)
    license_reference = license_artifact.receipt
    license_receipt = load_receipt(license_reference, license_job.inputs)
    assert (
        LicenseDisposition.PERMIT
        == __import__("experiments.post_training.task_curation.ingest_stages.licensing", fromlist=["LicenseAssessment"])
        .LicenseAssessment.model_validate(read_ref(license_receipt.outputs["assessment"]))
        .disposition
    )

    # STAGE_UPSTREAM re-measures against the fresh assessment: the acquisition's
    # dependency check reads license/assessment from the re-measured stage.
    upstream_artifacts = {
        **initial,
        **{f"{IngestStage.LICENSE.value}/{name}": ref for name, ref in license_receipt.outputs.items()},
    }
    upstream_inputs = stage_inputs(policy, exe, IngestStage.STAGE_UPSTREAM, upstream_artifacts)
    upstream_inputs = upstream_inputs.model_copy(update={"dependencies": {IngestStage.LICENSE: license_reference}})
    upstream_job = StageJob(execution=exe, inputs=upstream_inputs, output_root=str(tmp_path / "upstream-out"))

    inventory_path = tmp_path / "inventory.json"
    release = release_parquet(tmp_path, "tasks.parquet", ["rst-validated-0", "rst-validated-1"])
    payload = Path(release.uri).read_bytes()
    inventory = {
        "input_sha256": upstream_job.inputs.digest(),
        "source_id": SOURCE_ID,
        "upstream": policy.upstream.model_dump(mode="json"),
        "private": False,
        "files": [
            {
                "path": "tasks.parquet",
                "size": len(payload),
                "algorithm": "lfs-sha256",
                "digest": hashlib.sha256(payload).hexdigest(),
            }
        ],
    }
    inventory_path.write_text(json.dumps(inventory))
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.upstream.upstream_inventory",
        lambda job: __import__(
            "experiments.post_training.task_curation.ingest_stages.upstream", fromlist=["UpstreamInventory"]
        ).UpstreamInventory.model_validate_json(inventory_path.read_bytes()),
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.upstream.download_inventory",
        lambda inventory, root: {"tasks.parquet": release},
    )
    outputs = execute_stage(stage_upstream, upstream_job)
    receipt = load_receipt(outputs.receipt, upstream_job.inputs)
    staged = read_ref(receipt.outputs["staged"])
    assert list(staged["files"]) == ["tasks.parquet"]
    assert staged["files"]["tasks.parquet"]["sha256"] == inventory["files"][0]["digest"]
