# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The binding-reconciliation class: served-pin restatement, byte identity, the record."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.census_binding import (
    integrity_summary_for_actor,
    receipt_from_census,
)
from experiments.post_training.task_curation.ingest_stages import publication
from experiments.post_training.task_curation.ingest_stages.conversion import (
    ConvertedPopulation,
    improve_conversion_diff,
)
from experiments.post_training.task_curation.ingest_stages.eligibility import eligible_improve
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution, StageJob
from experiments.post_training.task_curation.ingest_stages.improve_binding import (
    RECONCILIATION_OUTPUT,
    BindingReconciliationRecord,
    census_receipt_binding,
    reconcile_census_receipt,
    reconciliation_declare_record,
)
from experiments.post_training.task_curation.ingest_stages.improve_diff import (
    ROW_LOCATOR_COLUMN,
    TASK_COLUMN,
    RowDiffManifest,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestStage
from experiments.post_training.task_curation.ingest_stages.publication import declare_stage
from experiments.post_training.task_curation.ingest_stages.receipts import StageInputs
from experiments.post_training.task_curation.ingest_stages.upstream import StagedUpstream
from experiments.post_training.task_curation.lexical_artifacts import ActorCensus
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref

REVISION = "0" * 40
OTHER_REVISION = "1" * 40
SERVED_REPO = "open-athena/terminal-example-ruled-subset"
SHA = "0" * 64
SOURCE_ID = "TaskTrove:DCAgent__selfinstruct-naive-sandboxes-2-verified-v3"
TASKS = 3
TASK_SPECS_SHA256 = "c" * 64
CONVERTER_VERSION = "2026.11.29.fixture"
CONVERTER_REVISION = "d" * 40
RULED_LOCATOR = "tasks.parquet:2420"
RULED_ID = "rst-validated-2420"


def task(doc_id: str, env_image: str | None = None) -> dict:
    return {
        "id": doc_id,
        "context": {"messages": ["solve it"]},
        "environment_requirements": {"docker_image": env_image, "docker_build": None},
        "grader": {"kind": "script", "environment": {"docker_image": env_image}},
        "labels": {},
        "resources": {"oracle": []},
    }


def locator(name: str) -> str:
    return f"tasks.parquet:{name}"


def reconciliation_policy(upstream_revision: str = REVISION) -> IngestConfig:
    return IngestConfig.model_validate(
        {
            "source_id": SOURCE_ID,
            "upstream": {"repository": SERVED_REPO, "revision": upstream_revision, "path": "."},
            "intended_use": ["train"],
            "converter_module": "experiments.post_training.task_curation.datasets.rst",
            "cluster": "cw-us-east-08a",
            "mode": "improve",
            "improvement": {
                "changes": ["binding-reconciliation"],
                "evidence": f"atlas://gaps/{SOURCE_ID}/receipt-pin-mismatch.json",
            },
        }
    )


def declaration(revision: str = REVISION) -> dict:
    return {
        "id": SOURCE_ID,
        "status": "Available",
        "dataset_id": SERVED_REPO,
        "dataset_revision": revision,
        "task_count": TASKS,
    }


def test_reconciliation_upstream_must_restate_the_served_pin() -> None:
    declarations = {SOURCE_ID: declaration()}
    starting = eligible_improve(reconciliation_policy(), declarations)
    assert starting.dataset_revision == REVISION
    with pytest.raises(ValueError, match=r"re-states the served pin"):
        eligible_improve(reconciliation_policy(upstream_revision=OTHER_REVISION), declarations)


def test_version_class_upstream_may_differ_from_the_served_pin() -> None:
    """Only the reconciliation class restates the served pin; a candidate release differs."""
    policy = IngestConfig.model_validate(
        {
            "source_id": SOURCE_ID,
            "upstream": {"repository": "a/b", "revision": OTHER_REVISION, "path": "."},
            "intended_use": ["train"],
            "converter_module": "experiments.post_training.task_curation.datasets.rst",
            "cluster": "cw-us-east-08a",
            "mode": "improve",
            "improvement": {
                "changes": ["environment-rebuild"],
                "evidence": f"hf://datasets/a/b@{OTHER_REVISION}/record.json",
                "build_context_root": "s3://bucket/contexts/",
            },
        }
    )
    assert eligible_improve(policy, {SOURCE_ID: declaration()}).dataset_revision == REVISION


def parquet_shard(root: Path, name: str, rows: dict[str, dict]) -> ArtifactRef:
    table = pa.table(
        {
            ROW_LOCATOR_COLUMN: list(rows),
            TASK_COLUMN: [json.dumps(document) for document in rows.values()],
        }
    )
    path = root / name
    pq.write_table(table, str(path))
    return ArtifactRef(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def served_document(root: Path, name: str, shard_rows: dict[str, dict]) -> ArtifactRef:
    """The served-release artifact: the sealed JSON rows document the host stages."""
    document = {
        "rows": [{ROW_LOCATOR_COLUMN: locator, TASK_COLUMN: document} for locator, document in shard_rows.items()]
    }
    return seal_manifest(document, str(root / name))


def release_parquet(root: Path, name: str, rows: dict[str, dict]) -> ArtifactRef:
    """The staged candidate release: one row per TaskSpec document, content-hash bound."""
    documents = [(identity, json.dumps(document)) for identity, document in rows.items()]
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


def conversion_population(root: Path, candidate_rows: dict[str, dict]) -> ConvertedPopulation:
    table = pa.table(
        {
            ROW_LOCATOR_COLUMN: [locator(str(index)) for index, identity in enumerate(sorted(candidate_rows))],
            TASK_COLUMN: [json.dumps(document) for _, document in sorted(candidate_rows.items())],
        }
    )
    path = root / "candidate.parquet"
    pq.write_table(table, str(path))
    shard = ArtifactRef(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return ConvertedPopulation(
        input_sha256=SHA,
        manifest=ArtifactRef(uri=str(root / "manifest.json"), sha256=SHA),
        normalized={"normalized/candidate.parquet": shard},
        drops={},
        grader={},
    )


def diff_job(root: Path, served_rows: dict[str, dict], candidate_rows: dict[str, dict] | None = None) -> StageJob:
    """Serve rows at positional locators (sorted-identity order) and stage the candidate release."""
    policy = reconciliation_policy()
    candidate_rows = (
        {identity: dict(document) for identity, document in served_rows.items()}
        if candidate_rows is None
        else candidate_rows
    )
    positions = {identity: locator(str(index)) for index, identity in enumerate(sorted(served_rows))}
    served = served_document(
        root, "served-release.json", {positions[identity]: row for identity, row in served_rows.items()}
    )
    release = release_parquet(root, "tasks.parquet", candidate_rows)
    staged = StagedUpstream(
        inventory=ArtifactRef(uri=str(root / "inventory.json"), sha256=SHA),
        worker_region="us-east-1",
        files={policy.upstream.path: release},
    )
    staged_ref = seal_manifest(staged.model_dump(mode="json"), str(root / "staged.json"))
    execution = IngestExecution(
        policy=policy,
        source_revision=REVISION,
        artifact_version="2026.11.30.1",
        artifact_root=str(root / "artifacts"),
        worker_argv=("uv", "run", "python"),
        initial_artifacts={"served-release": served},
    )
    inputs = StageInputs(
        stage=IngestStage.CONVERT,
        source_id=policy.source_id,
        config_sha256=policy.digest(),
        source_revision=REVISION,
        worker_argv_sha256=canonical_sha256({"argv": list(execution.worker_argv)}),
        dependencies={},
        artifacts={**execution.initial_artifacts, "stage-upstream/staged": staged_ref},
    )
    return StageJob(execution=execution, inputs=inputs, output_root=str(root / "out"))


def ruled_diff_job(root: Path, served_rows: dict[str, dict], candidate_rows: dict[str, dict] | None = None) -> StageJob:
    """Serve the ruled row at the real document's positional locator (tasks.parquet:2420)."""
    job = diff_job(
        root,
        {identity: row for identity, row in served_rows.items() if identity != RULED_ID},
        candidate_rows,
    )
    positions = {
        identity: locator(str(index))
        for index, identity in enumerate(sorted(identity for identity in served_rows if identity != RULED_ID))
    }
    positions[RULED_ID] = RULED_LOCATOR
    served = served_document(
        root, "served-release-ruled.json", {positions[identity]: row for identity, row in served_rows.items()}
    )
    execution = job.execution.model_copy(
        update={"initial_artifacts": {**job.execution.initial_artifacts, "served-release": served}}
    )
    inputs = job.inputs.model_copy(update={"artifacts": {**job.inputs.artifacts, "served-release": served}})
    return StageJob(execution=execution, inputs=inputs, output_root=job.output_root + "-ruled")


def test_reconciliation_diff_seals_the_zero_change_manifest(tmp_path) -> None:
    served = {
        "rst-validated-a": task("rst-validated-a", "img@1"),
        "rst-validated-b": task("rst-validated-b", "img@1"),
    }
    outputs = improve_conversion_diff(diff_job(tmp_path, served), conversion_population(tmp_path, served))
    manifest = json.loads(Path(outputs["improve-diff"].uri).read_text())
    assert (manifest["served_count"], manifest["candidate_count"]) == (2, 2)
    assert (manifest["unchanged_count"], manifest["improved_count"], manifest["dropped_count"]) == (2, 0, 0)


def test_reconciliation_diff_needs_no_converter_claims(tmp_path) -> None:
    """Zero byte change proves the class; the converter carries no IMPROVE_ROW_CLAIMS."""
    served = {"rst-validated-a": task("rst-validated-a", "img@1")}
    outputs = improve_conversion_diff(diff_job(tmp_path, served), conversion_population(tmp_path, served))
    assert "improve-diff" in outputs


def test_reconciliation_diff_refuses_a_byte_change(tmp_path) -> None:
    served = {
        "rst-validated-a": task("rst-validated-a", "img@1"),
        "rst-validated-b": task("rst-validated-b", "img@1"),
    }
    candidate = {
        "rst-validated-a": task("rst-validated-a", "img@2"),
        "rst-validated-b": task("rst-validated-b", "img@1"),
    }
    with pytest.raises(ValueError, match=r"CHANGE_CLASS_REFUSED.*re-routes"):
        improve_conversion_diff(diff_job(tmp_path, served, candidate), conversion_population(tmp_path, candidate))


def test_reconciliation_diff_refuses_a_ruled_drop(tmp_path) -> None:
    served = {"rst-validated-a": task("rst-validated-a", "img@1"), RULED_ID: task(RULED_ID, "img@1")}
    candidate = {"rst-validated-a": task("rst-validated-a", "img@1")}
    with pytest.raises(ValueError, match=r"CHANGE_CLASS_REFUSED.*re-routes"):
        improve_conversion_diff(ruled_diff_job(tmp_path, served, candidate), conversion_population(tmp_path, candidate))


def census_summary(root: Path, revision: str = REVISION) -> dict:
    return {
        "schema_version": 2,
        "groups": [
            {
                "count": TASKS,
                "dependency_state": None,
                "harness_policy": None,
                "id": None,
                "native_family": None,
                "present": False,
                "version": None,
            }
        ],
        "distinct_groups": 1,
        "absent_contract_tasks": TASKS,
        "required_shared_tasks": TASKS,
        "shared_missing_contract_tasks": TASKS,
        "example": None,
        "evidence_url": str(root / "integrity"),
        "dataset_id": SERVED_REPO,
        "dataset_revision": revision,
        "task_specs_sha256": TASK_SPECS_SHA256,
    }


def census_record(root: Path, revision: str = REVISION, task_count: int = TASKS) -> ActorCensus:
    return ActorCensus(
        path=str(root / "measurement"),
        source_id=SOURCE_ID,
        dataset_id=SERVED_REPO,
        dataset_revision=revision,
        converter_version=CONVERTER_VERSION,
        converter_revision=CONVERTER_REVISION,
        input_artifact=str(root / "population"),
        task_specs_sha256=TASK_SPECS_SHA256,
        task_count=task_count,
        daytona_safety="safe",
        daytona_snapshot_count=task_count,
        daytona_machine_slots=task_count,
        daytona_execution_failures=0,
        daytona_count_basis="fixture",
        daytona_unsafe_reasons=[],
        daytona_unsafe_details={},
        daytona_unsafe_counts={},
        daytona_roles={"agent": {"daytona": {"machine_slots": task_count, "failures": {}}}, "grader": {}},
        actor_environment_counts={"docker_image": task_count},
        empty_declared_environment_tasks={},
        snapshot_sizes={f"snap-{index}": 1 for index in range(2)},
        execution_failures={},
        mapping_failures={},
        integrity_contracts=census_summary(root, revision),
    )


def seal_census(root: Path, record: ActorCensus) -> ArtifactRef:
    """Seal the census document and its own evidence artifact the receipt points at."""
    measurement = root / "measurement"
    measurement.mkdir(parents=True, exist_ok=True)
    evidence = {
        "result": {
            "dataset_id": record.dataset_id,
            "dataset_revision": record.dataset_revision,
            "task_count": record.task_count,
            "task_specs_sha256": record.task_specs_sha256,
            "converter_version": record.converter_version,
            "converter_revision": record.converter_revision,
        }
    }
    (measurement / ".artifact.json").write_text(json.dumps(evidence))
    return seal_manifest(record.model_dump(mode="json"), str(root / "census.json"))


def declare_job(
    root: Path,
    declared_revision: str = REVISION,
    census_revision: str = REVISION,
    task_count: int = TASKS,
) -> StageJob:
    policy = reconciliation_policy()
    work = root / uuid4().hex
    manifest = RowDiffManifest(
        served_count=TASKS,
        candidate_count=TASKS,
        unchanged_count=TASKS,
        improved_count=0,
        dropped_count=0,
        rows=(),
    )
    diff_ref = seal_manifest(manifest.model_dump(mode="json"), str(work / "improve-diff.json"))
    starting_ref = seal_manifest({SOURCE_ID: declaration(declared_revision)}, str(work / "starting.json"))
    census_ref = seal_census(work, census_record(work, revision=census_revision, task_count=task_count))
    execution = IngestExecution(
        policy=policy,
        source_revision=REVISION,
        artifact_version="2026.11.30.1",
        artifact_root=str(root / "artifacts"),
        worker_argv=("uv", "run", "python"),
        initial_artifacts={},
    )
    inputs = StageInputs(
        stage=IngestStage.DECLARE,
        source_id=policy.source_id,
        config_sha256=policy.digest(),
        source_revision=REVISION,
        worker_argv_sha256=canonical_sha256({"argv": list(execution.worker_argv)}),
        dependencies={IngestStage.SAMPLE_QC: ArtifactRef(uri=str(work / "qc.json"), sha256=SHA)},
        artifacts={
            "starting-declarations": starting_ref,
            "convert/improve-diff": diff_ref,
            "census/actor-integrity": census_ref,
        },
    )
    return StageJob(execution=execution, inputs=inputs, output_root=str(root / "out"))


def test_reconciliation_declare_seals_the_record(tmp_path) -> None:
    job = declare_job(tmp_path)
    outputs = reconciliation_declare_record(job)
    record = BindingReconciliationRecord.model_validate(json.loads(Path(outputs[RECONCILIATION_OUTPUT].uri).read_text()))
    assert record.dataset_id == SERVED_REPO
    assert record.dataset_revision == REVISION
    assert record.changes == ("binding-reconciliation",)
    assert record.population_count == TASKS
    assert census_receipt_binding(record.census_receipt) == (SERVED_REPO, REVISION)
    assert record.census_receipt.input.measured_tasks == TASKS
    assert record.diff_manifest == job.inputs.artifacts["convert/improve-diff"]
    assert record.census_receipt_sha256 == job.inputs.artifacts["census/actor-integrity"].sha256


def test_reconciliation_declare_refuses_a_byte_changing_diff(tmp_path) -> None:
    job = declare_job(tmp_path)
    changed = RowDiffManifest(
        served_count=TASKS,
        candidate_count=TASKS,
        unchanged_count=TASKS - 1,
        improved_count=1,
        dropped_count=0,
        rows=(),
    )
    diff_ref = seal_manifest(changed.model_dump(mode="json"), str(tmp_path / uuid4().hex / "improve-diff.json"))
    inputs = job.inputs.model_copy(update={"artifacts": {**job.inputs.artifacts, "convert/improve-diff": diff_ref}})
    with pytest.raises(ValueError, match=r"CHANGE_CLASS_REFUSED.*re-routes"):
        reconciliation_declare_record(StageJob(execution=job.execution, inputs=inputs, output_root=job.output_root))


def test_reconciliation_declare_refuses_a_stale_census_binding(tmp_path) -> None:
    """A census receipt bound to another pin cannot reconcile: BINDING_UNRESOLVABLE."""
    job = declare_job(tmp_path, census_revision=OTHER_REVISION)
    with pytest.raises(ValueError, match=r"BINDING_UNRESOLVABLE.*not the served declaration pin"):
        reconciliation_declare_record(job)


def test_reconciliation_declare_refuses_a_count_mismatch(tmp_path) -> None:
    job = declare_job(tmp_path, task_count=TASKS + 1)
    with pytest.raises(ValueError, match=r"BINDING_UNRESOLVABLE.*measures"):
        reconciliation_declare_record(job)


def test_reconciliation_declare_refuses_an_unsupported_receipt(tmp_path) -> None:
    """A receipt claiming beyond its own evidence refuses (the re-pin-without-census guard)."""
    job = declare_job(tmp_path)
    census_ref = job.inputs.artifacts["census/actor-integrity"]
    census = ActorCensus.model_validate(read_ref(census_ref))
    evidence_path = Path(census.path) / ".artifact.json"
    evidence = json.loads(evidence_path.read_text())
    evidence["result"]["task_count"] = TASKS + 7
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="evidence disagrees"):
        reconciliation_declare_record(job)


def test_reconciliation_declare_requires_the_census(tmp_path) -> None:
    job = declare_job(tmp_path)
    stripped = StageJob(
        execution=job.execution,
        inputs=job.inputs.model_copy(
            update={
                "artifacts": {
                    name: ref for name, ref in job.inputs.artifacts.items() if name != "census/actor-integrity"
                }
            }
        ),
        output_root=job.output_root + "-2",
    )
    with pytest.raises(ValueError, match="actor-integrity census"):
        reconciliation_declare_record(stripped)


def test_declare_stage_dispatches_the_reconciliation_branch(tmp_path, monkeypatch) -> None:
    """Binding-only declare never publishes a qualification; it seals the record."""
    monkeypatch.setattr(publication, "regional_worker", lambda *args, **kwargs: "fixture")
    monkeypatch.setattr(publication, "parent_receipt", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        publication,
        "publish_qualification",
        lambda job: (_ for _ in ()).throw(AssertionError("reconciliation declare must not publish")),
    )
    outputs = declare_stage(declare_job(tmp_path))
    assert RECONCILIATION_OUTPUT in outputs


def test_reconcile_census_receipt_names_the_mismatch(tmp_path) -> None:
    work = tmp_path / uuid4().hex
    work.mkdir()
    record = census_record(work, revision=OTHER_REVISION)
    raw = record.model_dump(mode="json")
    receipt = receipt_from_census(
        raw, integrity_summary_for_actor(raw, {**raw, "summary": census_summary(work, OTHER_REVISION)})
    )
    with pytest.raises(ValueError, match=r"BINDING_UNRESOLVABLE.*not the served declaration pin"):
        reconcile_census_receipt(receipt, declaration())
