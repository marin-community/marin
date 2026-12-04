# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The improve conservation machinery: partition, per-row diffs, fail-closed checks."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rigging.secrets import resolve_secret_spec
from taskcompendium.identity import canonical_sha256

import experiments.post_training.task_curation.datasets.rst as rst_module
import experiments.post_training.task_curation.ingest_stages.host_inputs as host_inputs
from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.candidate_platform import (
    CandidatePlatformRefused,
    _manifest_platforms,
    _pull_token,
    registry_auth_from_docker_config,
    verify_candidate_platform,
)
from experiments.post_training.task_curation.ingest_stages.conversion import (
    ConvertedPopulation,
    improve_conversion_diff,
)
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution, StageJob
from experiments.post_training.task_curation.ingest_stages.host_inputs import served_release_document
from experiments.post_training.task_curation.ingest_stages.improve_diff import (
    ROW_LOCATOR_COLUMN,
    TASK_COLUMN,
    RowChange,
    RowDiffManifest,
    assert_allowed_fields,
    changed_paths,
    improve_declare_record,
    partition,
    release_rows,
    served_rows,
    task_digest,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    ImprovementChange,
    IngestConfig,
    IngestStage,
)
from experiments.post_training.task_curation.ingest_stages.receipts import StageInputs
from experiments.post_training.task_curation.ingest_stages.upstream import StagedUpstream
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef

REVISION = "0" * 40
SHA = "0" * 64


def task(doc_id: str, env_image: str | None = None, docker_build: dict | None = None, **overrides) -> dict:
    document = {
        "id": doc_id,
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
        "rst-validated-a": task("rst-validated-a", env_image="img@1"),
        "rst-validated-b": task("rst-validated-b", env_image="img@1"),
        "rst-validated-c": task("rst-validated-c", env_image="img@1"),
        "rst-validated-d": task("rst-validated-d", env_image="img@1"),
    }
    candidate = {
        "rst-validated-a": task("rst-validated-a", env_image="img@1"),
        "rst-validated-b": task("rst-validated-b", env_image="img@2"),
        "rst-validated-c": task("rst-validated-c", env_image="img@1"),
    }
    ruled = {"rst-validated-d"}
    manifest = partition(served, candidate, ruled)
    assert (manifest.served_count, manifest.candidate_count) == (4, 3)
    assert (manifest.unchanged_count, manifest.improved_count, manifest.dropped_count) == (2, 1, 1)
    improved = [row for row in manifest.rows if row.change is RowChange.IMPROVED]
    assert [row.row_locator for row in improved] == ["rst-validated-b"]
    assert improved[0].changed_paths == ("environment_requirements.docker_image", "grader.environment.docker_image")
    dropped = [row for row in manifest.rows if row.change is RowChange.DROPPED_RULED]
    assert [row.row_locator for row in dropped] == ["rst-validated-d"]


def test_partition_rows_key_by_identity_not_position() -> None:
    """The dropped-middle-row shape (623 → 621): a candidate that drops a middle row
    keeps matching later rows by their stable TaskSpec identity, not their shifted
    positional locator (coordinator ruling 2026-11-30)."""
    served = {
        "rst-validated-a": task("rst-validated-a", env_image="img@1"),
        "rst-validated-b": task("rst-validated-b", env_image="img@1"),
        "rst-validated-c": task("rst-validated-c", env_image="img@1"),
        "rst-validated-d": task("rst-validated-d", env_image="img@1"),
        "rst-validated-e": task("rst-validated-e", env_image="img@1"),
    }
    # The candidate drops the middle row c; every later row shifts one position earlier.
    candidate = {
        "rst-validated-a": task("rst-validated-a", env_image="img@1"),
        "rst-validated-b": task("rst-validated-b", env_image="img@1"),
        "rst-validated-d": task("rst-validated-d", env_image="img@1"),
        "rst-validated-e": task("rst-validated-e", env_image="img@1"),
    }
    manifest = partition(served, candidate, ruled={"rst-validated-c"})
    assert (manifest.served_count, manifest.candidate_count) == (5, 4)
    assert (manifest.unchanged_count, manifest.improved_count, manifest.dropped_count) == (4, 0, 1)
    assert [row.row_locator for row in manifest.rows if row.change is RowChange.DROPPED_RULED] == ["rst-validated-c"]
    # With positional keying, d and e would collide with shifted documents and false-flag
    # as improved; identity keying keeps them unchanged.


def test_partition_refuses_a_new_candidate_row() -> None:
    served = {"rst-validated-a": task("rst-validated-a")}
    candidate = {"rst-validated-a": task("rst-validated-a"), "rst-validated-new": task("rst-validated-new")}
    with pytest.raises(ValueError, match=r"CONSERVATION_VIOLATION.*new"):
        partition(served, candidate, set())


def test_partition_refuses_an_unruled_drop() -> None:
    served = {"rst-validated-a": task("rst-validated-a"), "rst-validated-b": task("rst-validated-b")}
    candidate = {"rst-validated-a": task("rst-validated-a")}
    with pytest.raises(ValueError, match=r"CONSERVATION_VIOLATION.*without a ruled exclusion"):
        partition(served, candidate, set())


def test_changed_paths_are_leaf_level_dotted() -> None:
    served = task("rst-validated-a", env_image="img@1", labels={"note": "x"})
    candidate = task("rst-validated-a", env_image="img@2", docker_build={"context": "c"}, labels={"note": "y"})
    paths = changed_paths(served, candidate)
    assert "environment_requirements.docker_build" in paths
    assert "environment_requirements.docker_image" in paths
    assert "labels.note" in paths
    assert "grader.environment.docker_image" in paths


def test_task_digest_is_canonical_over_bytes_not_key_order() -> None:
    left = task("rst-validated-a", env_image="img@1")
    right = {
        "id": "rst-validated-a",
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


def test_environment_rebuild_covers_a_re_pinned_grader_package_lock() -> None:
    """A grader environment whose package lock moves with its image digest is one
    environment rebuild (the curriculum-easy 2026-12-04 ruling): the lock is the
    environment's own pinned dependency surface, so ``grader.environment.packages_lock``
    sits inside the class's allowed prefixes like the docker fields beside it."""
    paths = (
        "environment_requirements.docker_image",
        "grader.environment.docker_image",
        "grader.environment.packages_lock",
    )
    assert assert_allowed_fields(ImprovementChange.ENVIRONMENT_REBUILD, paths) is None
    with pytest.raises(ValueError, match=r"CHANGE_CLASS_REFUSED.*may not change"):
        assert_allowed_fields(ImprovementChange.ENVIRONMENT_REBUILD, ("grader.environment.package_spec",))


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


def staged_upstream(root: Path, path: str, release: ArtifactRef) -> ArtifactRef:
    staged = StagedUpstream(
        inventory=ArtifactRef(uri=str(root / "inventory.json"), sha256=SHA),
        worker_region="us-east-1",
        files={path: release},
    )
    document = root / "staged.json"
    document.write_text(staged.model_dump_json())
    return ArtifactRef(uri=str(document), sha256=hashlib.sha256(document.read_bytes()).hexdigest())


def conversion_population(root: Path, candidate_rows: dict[str, dict]) -> ConvertedPopulation:
    manifest = seal_manifest({"converted_rows": len(candidate_rows), "rejections": {}}, str(root / "manifest.json"))
    return ConvertedPopulation(
        input_sha256=SHA,
        manifest=manifest,
        normalized={"normalized/candidate.parquet": manifest},
        drops={},
        grader={},
    )


def served_document(root: Path, name: str, shard_rows: dict[str, dict]) -> ArtifactRef:
    """The served-release artifact: the sealed JSON rows document the host stages."""
    document = {
        "rows": [{ROW_LOCATOR_COLUMN: locator, TASK_COLUMN: document} for locator, document in shard_rows.items()]
    }
    return seal_manifest(document, str(root / name))


def improve_job(
    root: Path,
    served_rows: dict[str, dict],
    candidate_rows: dict[str, dict],
    changes: tuple[str, ...] = ("environment-rebuild", "ruled-row-exclusion"),
) -> StageJob:
    """Serve rows at positional locators (sorted-identity order) and stage the candidate release."""
    policy_payload = {
        "source_id": "TaskTrove:DCAgent__selfinstruct-naive-sandboxes-2-verified-v3",
        "upstream": {"repository": "a/b", "revision": REVISION, "path": "tasks.parquet"},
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
    policy = IngestConfig.model_validate(policy_payload)
    positions = {identity: locator(str(index)) for index, identity in enumerate(sorted(served_rows))}
    served = served_document(
        root, "served-release.json", {positions[identity]: row for identity, row in served_rows.items()}
    )
    release = release_parquet(root, "tasks.parquet", candidate_rows)
    staged = staged_upstream(root, policy.upstream.path, release)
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
        artifacts={**execution.initial_artifacts, "stage-upstream/staged": staged},
    )
    return StageJob(execution=execution, inputs=inputs, output_root=str(root / "out"))


RULED_LOCATOR = "tasks.parquet:2420"
RULED_ID = "rst-validated-2420"


def diff_rows() -> tuple[dict[str, dict], dict[str, dict]]:
    """Served rows incl. the ruled row at the real document locator, and the candidate."""
    served = {
        "rst-validated-a": task("rst-validated-a", env_image="img@1"),
        "rst-validated-b": task("rst-validated-b", env_image="img@1"),
        RULED_ID: task(RULED_ID),
    }
    candidate = {
        "rst-validated-a": task("rst-validated-a", env_image="img@1"),
        "rst-validated-b": task("rst-validated-b", env_image="img@2"),
    }
    return served, candidate


def ruled_job(root: Path, served_rows: dict[str, dict], candidate_rows: dict[str, dict], changes) -> StageJob:
    """Serve the ruled row at the real document's positional locator (tasks.parquet:2420)."""
    job = improve_job(root, served_rows, candidate_rows, changes)
    served = {**served_rows}
    positions = {identity: locator(str(index)) for index, identity in enumerate(sorted(served))}
    positions[RULED_ID] = RULED_LOCATOR
    shard_rows = {positions[identity]: row for identity, row in served.items()}
    served_ref = served_document(root, "served-release-ruled.json", shard_rows)
    execution = job.execution.model_copy(
        update={"initial_artifacts": {**job.execution.initial_artifacts, "served-release": served_ref}}
    )
    inputs = job.inputs.model_copy(
        update={
            "artifacts": {
                **job.inputs.artifacts,
                "served-release": served_ref,
            }
        }
    )
    return StageJob(execution=execution, inputs=inputs, output_root=job.output_root)


def test_improve_conversion_diff_seals_the_partition(tmp_path, monkeypatch) -> None:
    served, candidate = diff_rows()
    monkeypatch.setattr(
        rst_module,
        "IMPROVE_ROW_CLAIMS",
        {"environment-rebuild": ["rst-validated-b"], "ruled-row-exclusion": []},
        raising=False,
    )
    job = ruled_job(tmp_path, served, candidate, ("environment-rebuild", "ruled-row-exclusion"))
    outputs = improve_conversion_diff(job, conversion_population(tmp_path, candidate))
    manifest = json.loads(Path(outputs["improve-diff"].uri).read_text())
    assert manifest["served_count"] == 3 and manifest["candidate_count"] == 2
    assert (manifest["unchanged_count"], manifest["improved_count"], manifest["dropped_count"]) == (1, 1, 1)
    assert [row["row_locator"] for row in manifest["rows"] if row["change"] == "dropped-ruled"] == [RULED_ID]


def test_improve_conversion_diff_refuses_an_unclaimed_improvement(tmp_path, monkeypatch) -> None:
    served, candidate = diff_rows()
    monkeypatch.setattr(rst_module, "IMPROVE_ROW_CLAIMS", {}, raising=False)
    job = ruled_job(tmp_path, served, candidate, ("environment-rebuild",))
    with pytest.raises(ValueError, match=r"CHANGE_CLASS_REFUSED.*not claimed"):
        improve_conversion_diff(job, conversion_population(tmp_path, candidate))


def test_improve_conversion_diff_refuses_a_claim_that_did_not_change(tmp_path, monkeypatch) -> None:
    served, _ = diff_rows()
    candidate = {
        "rst-validated-a": task("rst-validated-a", env_image="img@1"),
        "rst-validated-b": task("rst-validated-b", env_image="img@1"),
    }
    monkeypatch.setattr(
        rst_module,
        "IMPROVE_ROW_CLAIMS",
        {"environment-rebuild": ["rst-validated-b"], "ruled-row-exclusion": []},
        raising=False,
    )
    job = ruled_job(tmp_path, served, candidate, ("environment-rebuild",))
    with pytest.raises(ValueError, match=r"CONSERVATION_VIOLATION.*did not change"):
        improve_conversion_diff(job, conversion_population(tmp_path, candidate))


def test_improve_conversion_diff_refuses_escaping_paths(tmp_path, monkeypatch) -> None:
    served = {"rst-validated-a": task("rst-validated-a", env_image="img@1")}
    candidate = {"rst-validated-a": task("rst-validated-a", env_image="img@1", context={"messages": ["changed"]})}
    monkeypatch.setattr(
        rst_module,
        "IMPROVE_ROW_CLAIMS",
        {"environment-rebuild": ["rst-validated-a"], "ruled-row-exclusion": []},
        raising=False,
    )
    job = improve_job(tmp_path, served, candidate, ("environment-rebuild",))
    with pytest.raises(ValueError, match=r"CHANGE_CLASS_REFUSED.*may not change"):
        improve_conversion_diff(job, conversion_population(tmp_path, candidate))


def test_improve_conversion_diff_refuses_a_ruled_survivor(tmp_path, monkeypatch) -> None:
    served = {"rst-validated-a": task("rst-validated-a"), RULED_ID: task(RULED_ID)}
    candidate = {"rst-validated-a": task("rst-validated-a"), RULED_ID: task(RULED_ID)}
    monkeypatch.setattr(rst_module, "IMPROVE_ROW_CLAIMS", {"ruled-row-exclusion": []}, raising=False)
    job = ruled_job(tmp_path, served, candidate, ("ruled-row-exclusion",))
    with pytest.raises(ValueError, match=r"CONSERVATION_VIOLATION.*ruled rows survive"):
        improve_conversion_diff(job, conversion_population(tmp_path, candidate))


def test_improve_conversion_diff_requires_the_served_release(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(rst_module, "IMPROVE_ROW_CLAIMS", {}, raising=False)
    job = improve_job(tmp_path, {}, {})
    job.execution.initial_artifacts.pop("served-release")
    with pytest.raises(ValueError, match="served-release"):
        improve_conversion_diff(job, conversion_population(tmp_path, {}))


def test_improve_conversion_diff_requires_the_staged_release(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(rst_module, "IMPROVE_ROW_CLAIMS", {}, raising=False)
    job = improve_job(tmp_path, {}, {})
    stripped = StageJob(
        execution=job.execution,
        inputs=job.inputs.model_copy(
            update={
                "artifacts": {name: ref for name, ref in job.inputs.artifacts.items() if name != "stage-upstream/staged"}
            }
        ),
        output_root=job.output_root + "-2",
    )
    with pytest.raises(ValueError, match="stage-upstream/staged"):
        improve_conversion_diff(stripped, conversion_population(tmp_path, {}))


def test_improve_conversion_diff_requires_converter_claims(tmp_path, monkeypatch) -> None:
    served, candidate = diff_rows()
    monkeypatch.delattr("experiments.post_training.task_curation.datasets.rst.IMPROVE_ROW_CLAIMS", raising=False)
    job = ruled_job(tmp_path, served, candidate, ("environment-rebuild", "ruled-row-exclusion"))
    with pytest.raises(ValueError, match="IMPROVE_ROW_CLAIMS"):
        improve_conversion_diff(job, conversion_population(tmp_path, candidate))


def test_improve_conversion_diff_translates_only_the_pin_locators(tmp_path, monkeypatch) -> None:
    """Ruled locators the served release carries translate; the rest are inert at this pin."""
    served = {"rst-validated-a": task("rst-validated-a")}
    candidate = {"rst-validated-a": task("rst-validated-a")}
    monkeypatch.setattr(rst_module, "IMPROVE_ROW_CLAIMS", {"ruled-row-exclusion": []}, raising=False)
    job = improve_job(tmp_path, served, candidate, ("environment-rebuild",))
    outputs = improve_conversion_diff(job, conversion_population(tmp_path, candidate))
    manifest = json.loads(Path(outputs["improve-diff"].uri).read_text())
    assert manifest["dropped_count"] == 0


def test_improve_conversion_diff_refuses_a_vacuous_drop_class(tmp_path, monkeypatch) -> None:
    """A ruled-row-exclusion execution whose ruling names no row at this pin refuses."""
    served = {"rst-validated-a": task("rst-validated-a")}
    candidate = {"rst-validated-a": task("rst-validated-a")}
    monkeypatch.setattr(rst_module, "IMPROVE_ROW_CLAIMS", {"ruled-row-exclusion": []}, raising=False)
    job = improve_job(tmp_path, served, candidate, ("ruled-row-exclusion",))
    with pytest.raises(ValueError, match="RULED_EXCLUSION_MISMATCH"):
        improve_conversion_diff(job, conversion_population(tmp_path, candidate))


def test_improve_conversion_diff_refuses_a_lossy_conversion(tmp_path, monkeypatch) -> None:
    """The conversion must reproduce every candidate row the release bytes carry."""
    served, candidate = diff_rows()
    monkeypatch.setattr(
        rst_module,
        "IMPROVE_ROW_CLAIMS",
        {"environment-rebuild": ["rst-validated-b"], "ruled-row-exclusion": []},
        raising=False,
    )
    job = ruled_job(tmp_path, served, candidate, ("environment-rebuild", "ruled-row-exclusion"))
    lossy = conversion_population(tmp_path, {"rst-validated-a": candidate["rst-validated-a"]})
    with pytest.raises(ValueError, match=r"CONSERVATION_VIOLATION.*conversion produced"):
        improve_conversion_diff(job, lossy)


def test_release_rows_verify_the_content_hash_and_identity(tmp_path) -> None:
    _, candidate = diff_rows()
    release = release_parquet(tmp_path, "tasks.parquet", candidate)
    assert set(release_rows(release.uri)) == {"rst-validated-a", "rst-validated-b"}
    # A row whose serialized TaskSpec differs from its recorded content hash refuses.
    document = json.dumps(candidate["rst-validated-a"])
    table = pa.table(
        {
            "id": ["rst-validated-a"],
            "task_spec": [document],
            "task_sha256": [hashlib.sha256(b"tampered").hexdigest()],
        }
    )
    path = tmp_path / "tampered.parquet"
    pq.write_table(table, str(path))
    with pytest.raises(ValueError, match="recorded content hash"):
        release_rows(str(path))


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


def test_conversion_parity_reads_the_real_shard_schema(tmp_path) -> None:
    """Regression (the RST prepare's measured convert failure): the converted population's
    shards carry the conversion pipeline's own columns — task_id, source_row, task_json,
    tags, labels, normalization_* — not the diff's locator/normalized pair. The parity
    check binds the conversion manifest's post-dedupulation converted count and never
    reads the shard columns."""
    served = {
        "rst-validated-a": task("rst-validated-a", env_image="img@1"),
        "rst-validated-b": task("rst-validated-b", env_image="img@1"),
    }
    candidate = {
        "rst-validated-a": task("rst-validated-a", env_image="img@1"),
        "rst-validated-b": task("rst-validated-b", env_image="img@2"),
    }
    # The real converted-shard schema, as the QUICK pipeline writes it.
    shard_rows = [
        {
            "task_id": f"RST:laion/rts-1k-rootless-apptainer-{identity}",
            "source_dataset": "fixture",
            "source_revision": REVISION,
            "source_row": f"tasks.parquet:{index}",
            "task_json": json.dumps(document),
            "tags": [],
            "labels": {"x": "1"},
            "normalization_kind": None,
            "normalization_reason": None,
            "normalization_detail": None,
            "normalization_changes": [],
            "grading_environment": None,
            "source_locator": f"tasks.parquet:{index}",
            "raw_input_sha256": None,
            "raw_sha256": None,
            "detected_task_format": "taskspec",
        }
        for index, (identity, document) in enumerate([(key, candidate[key]) for key in sorted(candidate)])
    ]
    table = pa.table({key: [row[key] for row in shard_rows] for key in shard_rows[0]})
    shard_path = tmp_path / "normalize" / "part-000000.parquet"
    shard_path.parent.mkdir()
    pq.write_table(table, str(shard_path))
    manifest = seal_manifest({"converted_rows": len(candidate), "rejections": {}}, str(tmp_path / "manifest.json"))
    converted = ConvertedPopulation(
        input_sha256=SHA,
        manifest=manifest,
        normalized={
            "normalized/part-000000.parquet": ArtifactRef(
                uri=str(shard_path), sha256=hashlib.sha256(shard_path.read_bytes()).hexdigest()
            )
        },
        drops={},
        grader={},
    )
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(
            rst_module,
            "IMPROVE_ROW_CLAIMS",
            {"environment-rebuild": ["rst-validated-b"], "ruled-row-exclusion": []},
            raising=False,
        )
        job = improve_job(tmp_path, served, candidate, changes=("environment-rebuild",))
        outputs = improve_conversion_diff(job, converted)
    finally:
        monkey.undo()
    diff = json.loads(Path(outputs["improve-diff"].uri).read_text())
    assert diff["candidate_count"] == 2
    assert diff["improved_count"] == 1
    # The diff's identity keys are the stable TaskSpec ids, not the shard's task_id column.
    assert [row["row_locator"] for row in diff["rows"] if row["change"] == "improved"] == ["rst-validated-b"]


def test_served_release_document_builds_from_the_real_served_pin() -> None:
    """The host's served-release staging against the real served RST pin: 623 rows keyed by
    the release's stable ids, with the positional locators the ruled document binds."""
    declaration = {
        "dataset_id": "open-athena/atlas-oracle-1e0af0ebe59e0eb380bf-20261117of1",
        "dataset_revision": "3fe05149a182c3d9ab141ccc7ef2b8fb27b44d00",
    }
    document = served_release_document(declaration)
    reference = seal_manifest(document, "/tmp/rst-served-release-regression.json")
    shard = served_rows(reference)
    assert len(shard.by_identity) == 623
    assert (
        shard.locator_identities["tasks.parquet:18"]
        == "rst-validated-0e00a6e483fc283adc79051ba3842301812ebd91833c0d77ede0bc2b92ff2fb2"
    )
    assert (
        shard.locator_identities["tasks.parquet:89"]
        == "rst-validated-2cd7d4f2f031d83fc3c29838353a06bac97657233c53ae603234b9f6fc4404fd"
    )


def test_candidate_platform_gate_refuses_the_arm64_only_v4_candidate() -> None:
    """The RST improve's measured finding, as a regression: the candidate platform gate
    refuses the v4 candidate's pinned images (arm64-only) against the consumer platform
    (linux/amd64)."""
    v4_image = "ghcr.io/marin-community/rl-data-rst-rts-1k@sha256:fc625b749951f82cb9657949a99b5c28337af76b"
    with pytest.raises(CandidatePlatformRefused, match="CANDIDATE_PLATFORM_REFUSED"):
        verify_candidate_platform([v4_image], docker_config=b'{"auths": {"ghcr.io": {"auth": "eA=="}}}')


def test_candidate_platform_gate_accepts_a_multi_arch_manifest(monkeypatch) -> None:
    """A manifest list carrying linux/amd64 passes; the platforms are measured per digest."""
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.candidate_platform._pull_token",
        lambda registry, repository, auth: "token",
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.candidate_platform._manifest_platforms",
        lambda registry, repository, digest, token: ["linux/amd64", "linux/arm64"],
    )
    docker_config = json.dumps({"auths": {"ghcr.io": {"auth": "eA=="}}}).encode()
    platforms = verify_candidate_platform(
        ["ghcr.io/marin-community/rl-data-rst-rts-1k@sha256:" + "a" * 64],
        docker_config=docker_config,
    )
    assert next(iter(platforms.values())) == ["linux/amd64", "linux/arm64"]


def test_v5_merged_digests_probe_with_the_sha256_prefix() -> None:
    """The GHCR digest-form quirk (measured 2026-11-30): ghcr.io's manifest GET resolves
    the digest WITH its sha256: prefix and 404s on the bare hex — the v5 candidate's
    merged digests verify through the colon-bearing form."""
    with open("/Users/benfeuer/Documents/experiments/active/atlas-improve-design/v5-merged-digests.json") as stream:
        merged = json.load(stream)
    identity = sorted(merged)[0]
    full_digest = merged[identity]["manifest_list_digest"]
    docker_config = resolve_secret_spec(
        "gcp-secret://projects/hai-gcp-models/secrets/GHCR_READ_PULL_DOCKER_CONFIG/versions/latest"
    ).value.encode()
    token = _pull_token(
        "ghcr.io", "marin-community/rl-data-rst-rts-1k", registry_auth_from_docker_config(docker_config, "ghcr.io")
    )
    platforms = _manifest_platforms("ghcr.io", "marin-community/rl-data-rst-rts-1k", full_digest, token)
    assert platforms == ["linux/arm64", "linux/amd64"]


def test_candidate_platform_gate_reads_the_grader_environment_too(monkeypatch, tmp_path) -> None:
    """The v5 first cut's measured gap, as a regression: the gate read only the actor
    environment's docker_image, so a candidate whose grader environment kept the parent's
    arm64-only digests passed the gate and failed the collect-grader controls' machine
    check at backend-oracle. The gate must verify every pinned docker_image the claimed
    rows carry — actor AND grader environments."""

    def collect(images, *, docker_config):
        # The probe sees actor and grader pins alike; record what the collector gathered.
        collect.images = list(images)
        return {"probes": {}}

    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.host_inputs.hf_hub_download",
        lambda repository, path, revision, repo_type: str(_gate_parquet(tmp_path)),
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.host_inputs.importlib.import_module",
        lambda name: SimpleNamespace(IMPROVE_ROW_CLAIMS={"environment-rebuild": [_gate_row_id()]}),
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.host_inputs.resolve_secret_spec",
        lambda spec: SimpleNamespace(value='{"auths": {}}'),
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.host_inputs.verify_candidate_platform",
        collect,
    )
    policy = SimpleNamespace(
        converter_module="experiments.post_training.task_curation.datasets.rst_improve",
        upstream=SimpleNamespace(
            repository="open-athena/atlas-oracle-1e0af0ebe59e0eb380bf-repaired-20261127-v5",
            path="tasks.parquet",
            revision="1fd9a2235a971728181fde54630ec4d024aab981",
        ),
    )
    platforms = host_inputs.candidate_platform_gate(policy)
    assert platforms == {"probes": {}}
    actor = "ghcr.io/marin-community/rl-data-rst-rts-1k@sha256:" + "a" * 64
    grader = "ghcr.io/marin-community/rl-data-rst-rts-1k@sha256:" + "b" * 64
    assert collect.images.count(actor) == 1 and collect.images.count(grader) == 1


def test_candidate_platform_gate_skips_the_release_read_for_zero_claims(monkeypatch, tmp_path) -> None:
    """The binding-reconciliation class claims no rows, and not every release parquet
    carries the id column (the swegym-v5 taskspec release keys rows by path). The gate
    must not download or index the release at all when nothing is claimed — a claimed
    row still fails closed on a missing id column."""

    def refuse_download(**kwargs):
        raise AssertionError("the gate downloaded the release with zero claimed rows")

    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.host_inputs.hf_hub_download",
        refuse_download,
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.host_inputs.importlib.import_module",
        lambda name: SimpleNamespace(IMPROVE_ROW_CLAIMS={}),
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.host_inputs.resolve_secret_spec",
        lambda spec: SimpleNamespace(value='{"auths": {}}'),
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.host_inputs.verify_candidate_platform",
        lambda images, *, docker_config: {"probes": {}},
    )
    policy = SimpleNamespace(
        converter_module="experiments.post_training.task_curation.datasets.tasktrove.taskspec_oracle_repair",
        upstream=SimpleNamespace(
            repository="open-athena/laion__swegym-tasks-patched-validated-v5-82c022d4-taskspec-20261126a",
            path="tasks.parquet",
            revision="e6d7df04fa930942e302ec78968334bfcdbf6d76",
        ),
    )
    assert host_inputs.candidate_platform_gate(policy) == {"probes": {}}


def _gate_row_id() -> str:
    return "rst-validated-004948799384dd00837e6f3ce83a674917f10652c465abff3bf8004e50e6ae64"


def _gate_parquet(tmp_path):
    """One claimed row carrying distinct actor and grader image pins, as the v5 rows do."""
    row_id = _gate_row_id()
    actor = "ghcr.io/marin-community/rl-data-rst-rts-1k@sha256:" + "a" * 64
    grader = "ghcr.io/marin-community/rl-data-rst-rts-1k@sha256:" + "b" * 64
    task_spec = json.dumps(
        {
            "id": row_id,
            "environment_requirements": {"docker_image": actor},
            "grader": {"environment": {"docker_image": grader}},
        }
    )
    table = pa.table({"id": pa.array([row_id]), "task_spec": pa.array([task_spec])})
    path = tmp_path / "tasks.parquet"
    pq.write_table(table, path)
    return path
