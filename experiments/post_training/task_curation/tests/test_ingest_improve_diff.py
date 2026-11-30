# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The improve conservation machinery: partition, per-row diffs, fail-closed checks."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from taskcompendium.identity import canonical_sha256

import experiments.post_training.task_curation.datasets.rst as rst_module
from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.conversion import (
    ConvertedPopulation,
    improve_conversion_diff,
)
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution, StageJob
from experiments.post_training.task_curation.ingest_stages.improve_diff import (
    ROW_LOCATOR_COLUMN,
    TASK_COLUMN,
    RowChange,
    RowDiffManifest,
    assert_allowed_fields,
    changed_paths,
    improve_declare_record,
    partition,
    task_digest,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    ImprovementChange,
    IngestConfig,
    IngestStage,
)
from experiments.post_training.task_curation.ingest_stages.receipts import StageInputs
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef

REVISION = "0" * 40
SHA = "0" * 64


def task(env_image: str | None = None, docker_build: dict | None = None, **overrides) -> dict:
    document = {
        "context": {"messages": ["solve it"]},
        "environment_requirements": {"docker_image": env_image, "docker_build": docker_build},
        "grader": {"kind": "script", "environment": {"docker_image": env_image}},
        "labels": {},
        "resources": {"oracle": []},
    }
    document.update(overrides)
    return document


def locator(name: str) -> str:
    return f"tasks.parquet:{name}"


def test_partition_accounts_for_every_row() -> None:
    served = {
        locator("a"): task(env_image="img@1"),
        locator("b"): task(env_image="img@1"),
        locator("c"): task(env_image="img@1"),
        locator("d"): task(env_image="img@1"),
    }
    candidate = {
        locator("a"): task(env_image="img@1"),
        locator("b"): task(env_image="img@2"),
        locator("c"): task(env_image="img@1"),
    }
    ruled = {locator("d")}
    manifest = partition(served, candidate, ruled)
    assert (manifest.served_count, manifest.candidate_count) == (4, 3)
    assert (manifest.unchanged_count, manifest.improved_count, manifest.dropped_count) == (2, 1, 1)
    improved = [row for row in manifest.rows if row.change is RowChange.IMPROVED]
    assert [row.row_locator for row in improved] == [locator("b")]
    assert improved[0].changed_paths == ("environment_requirements.docker_image", "grader.environment.docker_image")
    dropped = [row for row in manifest.rows if row.change is RowChange.DROPPED_RULED]
    assert [row.row_locator for row in dropped] == [locator("d")]


def test_partition_refuses_a_new_candidate_row() -> None:
    served = {locator("a"): task()}
    candidate = {locator("a"): task(), locator("new"): task()}
    with pytest.raises(ValueError, match=r"CONSERVATION_VIOLATION.*new"):
        partition(served, candidate, set())


def test_partition_refuses_an_unruled_drop() -> None:
    served = {locator("a"): task(), locator("b"): task()}
    candidate = {locator("a"): task()}
    with pytest.raises(ValueError, match=r"CONSERVATION_VIOLATION.*without a ruled exclusion"):
        partition(served, candidate, set())


def test_changed_paths_are_leaf_level_dotted() -> None:
    served = task(env_image="img@1", labels={"note": "x"})
    candidate = task(env_image="img@2", docker_build={"context": "c"}, labels={"note": "y"})
    paths = changed_paths(served, candidate)
    assert "environment_requirements.docker_build" in paths
    assert "environment_requirements.docker_image" in paths
    assert "labels.note" in paths
    assert "grader.environment.docker_image" in paths


def test_task_digest_is_canonical_over_bytes_not_key_order() -> None:
    left = task(env_image="img@1")
    right = {
        "labels": {},
        "grader": {"kind": "script", "environment": {"docker_image": "img@1"}},
        "resources": {"oracle": []},
        "environment_requirements": {"docker_build": None, "docker_image": "img@1"},
        "context": {"messages": ["solve it"]},
    }
    assert task_digest(left) == task_digest(right)


def test_assert_allowed_fields_per_class() -> None:
    environment = ("environment_requirements.docker_image", "labels")
    assert assert_allowed_fields(ImprovementChange.ENVIRONMENT_REBUILD, environment) is None
    with pytest.raises(ValueError, match=r"CHANGE_CLASS_REFUSED.*may not change"):
        assert_allowed_fields(ImprovementChange.ENVIRONMENT_REBUILD, ("context.messages",))
    assert assert_allowed_fields(ImprovementChange.GRADER_REPAIR, ("grader.kind",)) is None
    with pytest.raises(ValueError, match=r"CHANGE_CLASS_REFUSED.*may not change"):
        assert_allowed_fields(ImprovementChange.GRADER_REPAIR, ("environment_requirements.docker_image",))
    with pytest.raises(ValueError, match=r"CHANGE_CLASS_REFUSED.*changes no TaskSpec fields"):
        assert_allowed_fields(ImprovementChange.RULED_ROW_EXCLUSION, ("labels.note",))
    assert assert_allowed_fields(ImprovementChange.RULED_ROW_EXCLUSION, ()) is None


def parquet_shard(root: Path, name: str, rows: dict[str, dict]) -> ArtifactRef:
    table = pa.table(
        {
            ROW_LOCATOR_COLUMN: list(rows),
            TASK_COLUMN: [json.dumps(task) for task in rows.values()],
        }
    )
    path = root / name
    pq.write_table(table, str(path))
    return ArtifactRef(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def conversion_population(root: Path, candidate_rows: dict[str, dict]) -> ConvertedPopulation:
    shard = parquet_shard(root, "candidate.parquet", candidate_rows)
    return ConvertedPopulation(
        input_sha256=SHA,
        manifest=ArtifactRef(uri=str(root / "manifest.json"), sha256=SHA),
        normalized={"normalized/candidate.parquet": shard},
        drops={},
        grader={},
    )


def improve_job(
    root: Path,
    served_rows: dict[str, dict],
    candidate_rows: dict[str, dict],
    changes: tuple[str, ...] = ("environment-rebuild", "ruled-row-exclusion"),
) -> tuple[StageJob, dict[str, dict]]:
    # The ruled set comes from the checked-in ruled_task_exclusions document; this test's
    # drop fixture uses a locator the document genuinely rules out.
    payload = {
        "source_id": "TaskTrove:DCAgent__selfinstruct-naive-sandboxes-2-verified-v3",
        "upstream": {"repository": "a/b", "revision": REVISION, "path": "."},
        "intended_use": ["train"],
        "converter_module": "experiments.post_training.task_curation.datasets.rst",
        "cluster": "cw-us-east-08a",
        "mode": "improve",
        "improvement": {
            "changes": list(changes),
            "evidence": f"hf://datasets/a/b@{REVISION}/record.json",
            **({"build_context_root": "s3://bucket/contexts/"} if "environment-rebuild" in changes else {}),
        },
    }
    policy = IngestConfig.model_validate(payload)
    served = parquet_shard(root, "served.parquet", served_rows)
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
        artifacts=dict(execution.initial_artifacts),
    )
    return StageJob(execution=execution, inputs=inputs, output_root=str(root / "out")), candidate_rows


RULED_LOCATOR = "tasks.parquet:2420"


def test_improve_conversion_diff_seals_the_partition(tmp_path, monkeypatch) -> None:
    served = {
        locator("a"): task(env_image="img@1"),
        locator("b"): task(env_image="img@1"),
        RULED_LOCATOR: task(),
    }
    candidate = {locator("a"): task(env_image="img@1"), locator("b"): task(env_image="img@2")}
    monkeypatch.setattr(
        rst_module,
        "IMPROVE_ROW_CLAIMS",
        {"environment-rebuild": [locator("b")], "ruled-row-exclusion": []},
        raising=False,
    )
    job, _ = improve_job(tmp_path, served, candidate)
    converted = conversion_population(tmp_path, candidate)
    outputs = improve_conversion_diff(job, converted)
    manifest = json.loads(Path(outputs["improve-diff"].uri).read_text())
    assert manifest["served_count"] == 3 and manifest["candidate_count"] == 2
    assert (manifest["unchanged_count"], manifest["improved_count"], manifest["dropped_count"]) == (1, 1, 1)


def test_improve_conversion_diff_refuses_an_unclaimed_improvement(tmp_path, monkeypatch) -> None:
    served = {locator("a"): task(env_image="img@1"), locator("b"): task(env_image="img@1")}
    candidate = {locator("a"): task(env_image="img@1"), locator("b"): task(env_image="img@2")}
    monkeypatch.setattr(rst_module, "IMPROVE_ROW_CLAIMS", {}, raising=False)
    job, _ = improve_job(tmp_path, served, candidate, changes=("environment-rebuild",))
    with pytest.raises(ValueError, match=r"CHANGE_CLASS_REFUSED.*not claimed"):
        improve_conversion_diff(job, conversion_population(tmp_path, candidate))


def test_improve_conversion_diff_refuses_a_claim_that_did_not_change(tmp_path, monkeypatch) -> None:
    served = {locator("a"): task(env_image="img@1"), locator("b"): task(env_image="img@1")}
    candidate = {locator("a"): task(env_image="img@1"), locator("b"): task(env_image="img@1")}
    monkeypatch.setattr(
        rst_module,
        "IMPROVE_ROW_CLAIMS",
        {"environment-rebuild": [locator("b")], "ruled-row-exclusion": []},
        raising=False,
    )
    job, _ = improve_job(tmp_path, served, candidate, changes=("environment-rebuild",))
    with pytest.raises(ValueError, match=r"CONSERVATION_VIOLATION.*did not change"):
        improve_conversion_diff(job, conversion_population(tmp_path, candidate))


def test_improve_conversion_diff_refuses_escaping_paths(tmp_path, monkeypatch) -> None:
    served = {locator("a"): task(env_image="img@1")}
    candidate = {locator("a"): task(env_image="img@1", context={"messages": ["changed"]})}
    monkeypatch.setattr(
        rst_module,
        "IMPROVE_ROW_CLAIMS",
        {"environment-rebuild": [locator("a")], "ruled-row-exclusion": []},
        raising=False,
    )
    job, _ = improve_job(tmp_path, served, candidate, changes=("environment-rebuild",))
    with pytest.raises(ValueError, match=r"CHANGE_CLASS_REFUSED.*may not change"):
        improve_conversion_diff(job, conversion_population(tmp_path, candidate))


def test_improve_conversion_diff_refuses_a_ruled_survivor(tmp_path, monkeypatch) -> None:
    served = {locator("a"): task(), RULED_LOCATOR: task()}
    candidate = {locator("a"): task(), RULED_LOCATOR: task()}
    monkeypatch.setattr(rst_module, "IMPROVE_ROW_CLAIMS", {"ruled-row-exclusion": []}, raising=False)
    job, _ = improve_job(tmp_path, served, candidate, changes=("ruled-row-exclusion",))
    with pytest.raises(ValueError, match=r"CONSERVATION_VIOLATION.*ruled rows survive"):
        improve_conversion_diff(job, conversion_population(tmp_path, candidate))


def test_improve_conversion_diff_requires_the_served_release(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(rst_module, "IMPROVE_ROW_CLAIMS", {}, raising=False)
    job, _ = improve_job(tmp_path, {}, {})
    job.execution.initial_artifacts.pop("served-release")
    with pytest.raises(ValueError, match="served-release"):
        improve_conversion_diff(job, conversion_population(tmp_path, {}))


def test_improve_conversion_diff_requires_converter_claims(tmp_path, monkeypatch) -> None:
    served = {locator("a"): task()}
    candidate = {locator("a"): task()}
    monkeypatch.delattr("experiments.post_training.task_curation.datasets.rst.IMPROVE_ROW_CLAIMS", raising=False)
    job, _ = improve_job(tmp_path, served, candidate)
    with pytest.raises(ValueError, match="IMPROVE_ROW_CLAIMS"):
        improve_conversion_diff(job, conversion_population(tmp_path, candidate))


def improve_policy(changes: tuple[str, ...]) -> IngestConfig:
    payload = {
        "source_id": "TaskTrove:DCAgent__selfinstruct-naive-sandboxes-2-verified-v3",
        "upstream": {"repository": "a/b", "revision": REVISION, "path": "."},
        "intended_use": ["train"],
        "converter_module": "experiments.post_training.task_curation.datasets.rst",
        "cluster": "cw-us-east-08a",
        "mode": "improve",
        "improvement": {
            "changes": list(changes),
            "evidence": f"hf://datasets/a/b@{REVISION}/record.json",
            **({"build_context_root": "s3://bucket/contexts/"} if "environment-rebuild" in changes else {}),
        },
    }
    return IngestConfig.model_validate(payload)


def declare_job(root: Path, counts: dict) -> StageJob:
    policy = improve_policy(("environment-rebuild", "ruled-row-exclusion"))
    work = root / uuid4().hex
    manifest = RowDiffManifest(rows=(), **counts)
    diff_ref = seal_manifest(manifest.model_dump(mode="json"), str(work / "improve-diff.json"))
    starting_ref = seal_manifest(
        {
            "TaskTrove:DCAgent__selfinstruct-naive-sandboxes-2-verified-v3": {
                "dataset_id": "original/d",
                "dataset_revision": "e" * 40,
                "status": "Available",
            }
        },
        str(work / "starting.json"),
    )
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
        dependencies={},
        artifacts={"starting-declarations": starting_ref, "convert/improve-diff": diff_ref},
    )
    return StageJob(execution=execution, inputs=inputs, output_root=str(root / "out"))


def test_improve_declare_seals_the_record(tmp_path) -> None:
    outputs = improve_declare_record(
        declare_job(
            tmp_path,
            {"served_count": 3, "candidate_count": 2, "unchanged_count": 1, "improved_count": 1, "dropped_count": 1},
        )
    )
    record = json.loads(Path(outputs["improvement-record"].uri).read_text())
    assert record["served_dataset_id"] == "original/d"
    assert record["served_revision"] == "e" * 40
    assert record["candidate_revision"] == REVISION
    assert record["changes"] == ["environment-rebuild", "ruled-row-exclusion"]
    assert (record["served_count"], record["candidate_count"]) == (3, 2)


def test_improve_declare_reverifies_conservation(tmp_path) -> None:
    with pytest.raises(ValueError, match=r"CONSERVATION_VIOLATION.*does not partition"):
        improve_declare_record(
            declare_job(
                tmp_path,
                {"served_count": 5, "candidate_count": 2, "unchanged_count": 1, "improved_count": 1, "dropped_count": 1},
            )
        )
    with pytest.raises(ValueError, match=r"CONSERVATION_VIOLATION.*does not equal"):
        improve_declare_record(
            declare_job(
                tmp_path,
                {"served_count": 3, "candidate_count": 3, "unchanged_count": 1, "improved_count": 1, "dropped_count": 1},
            )
        )


def test_improve_declare_requires_the_diff_and_the_starting_pin(tmp_path) -> None:
    job = declare_job(
        tmp_path,
        {"served_count": 3, "candidate_count": 2, "unchanged_count": 1, "improved_count": 1, "dropped_count": 1},
    )
    stripped = StageJob(
        execution=job.execution,
        inputs=job.inputs.model_copy(
            update={"artifacts": {"starting-declarations": job.inputs.artifacts["starting-declarations"]}}
        ),
        output_root=job.output_root + "-2",
    )
    with pytest.raises(ValueError, match="improve-diff manifest"):
        improve_declare_record(stripped)
    bare = StageJob(
        execution=job.execution,
        inputs=job.inputs.model_copy(
            update={"artifacts": {"convert/improve-diff": job.inputs.artifacts["convert/improve-diff"]}}
        ),
        output_root=job.output_root + "-3",
    )
    with pytest.raises(ValueError, match="starting declaration"):
        improve_declare_record(bare)
