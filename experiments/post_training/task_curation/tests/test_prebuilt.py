# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The prebuilt importer admits a cohort only as published and only when valid."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.status_taxonomy import DataRestriction
from marin.execution.lazy import run
from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    EnvironmentRequirements,
    FileReward,
    GraderMachine,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.models import IntendedUse
from taskcompendium.pipeline.source_processing import SourceProcessingMode

from experiments.post_training.task_curation import prebuilt
from experiments.post_training.task_curation.campaign import CampaignRuntime
from experiments.post_training.task_curation.config import PipelineOptions
from experiments.post_training.task_curation.driver import _write_corpus
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

IMAGE = "ubuntu:24.04@sha256:" + "a" * 64


def _task(task_id: str, *, image: str | None = IMAGE, capabilities: tuple[str, ...] = ()) -> dict:
    requirements = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=image,
        working_directory="/app",
        setup_commands=("true",),
        capabilities=capabilities,
    )
    grader = ScriptGrader(
        argv=("true",),
        placement=GraderMachine(
            environment=EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=image)
        ),
        reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),)),
    )
    spec = TaskSpec(
        id=task_id,
        context=ConversationInput(events=(TextMessage(role="user", content="Do the task."),)),
        environment_requirements=requirements,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=grader,
        source=Source(dataset="d", revision="r", row=task_id, importer_revision="1"),
        resources=ResourceGroups(),
    )
    return {
        "path": task_id,
        "lowered_task_spec": json.dumps({"task": spec.model_dump(mode="json"), "runtime": {"task_machine": {}}}),
    }


def _write(tmp_path, rows: list[dict]):
    path = tmp_path / "tasks.parquet"
    table = pa.Table.from_pylist(rows, schema=pa.schema([("path", pa.string()), ("lowered_task_spec", pa.string())]))
    pq.write_table(table, path)
    return path


def _cohort(rows: int):
    return prebuilt.PrebuiltCohort(name="c", version="2026.11.12.1", repo="org/repo", revision="rev", expected_rows=rows)


def test_a_published_cohort_is_downloaded_and_validated(tmp_path, monkeypatch):
    path = _write(tmp_path, [_task("a"), _task("b")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    assert prebuilt.import_cohort(_cohort(2)) == str(path)


def test_a_cohort_smaller_than_recorded_is_refused(tmp_path, monkeypatch):
    path = _write(tmp_path, [_task("a")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with pytest.raises(ValueError, match="has 1 rows, expected 2"):
        prebuilt.import_cohort(_cohort(2))


def test_an_envelope_without_machine_shapes_is_refused(tmp_path, monkeypatch):
    row = _task("a")
    row["lowered_task_spec"] = json.dumps({"task": json.loads(row["lowered_task_spec"])["task"]})
    path = _write(tmp_path, [row])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with pytest.raises(ValueError, match="no runtime machines"):
        prebuilt.import_cohort(_cohort(1))


def _canonical_task(task_id: str) -> dict:
    spec = _task(task_id)["lowered_task_spec"]
    serialized = json.dumps(json.loads(spec)["task"])
    return {
        "task_spec": serialized,
        "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
    }


def _write_canonical(tmp_path, rows: list[dict]):
    path = tmp_path / "tasks.parquet"
    table = pa.Table.from_pylist(rows, schema=pa.schema([("task_spec", pa.string()), ("task_sha256", pa.string())]))
    pq.write_table(table, path)
    return path


def test_a_canonical_cohort_is_validated_without_lowering(tmp_path, monkeypatch):
    path = _write_canonical(tmp_path, [_canonical_task("a"), _canonical_task("b")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    assert prebuilt.import_taskcompendium_cohort(_cohort(2)) == str(path)


def test_a_canonical_row_that_differs_from_its_recorded_hash_is_refused(tmp_path, monkeypatch):
    row = _canonical_task("a")
    row["task_spec"] = json.dumps(json.loads(row["task_spec"]) | {"id": "changed"})
    path = _write_canonical(tmp_path, [row])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with pytest.raises(ValueError, match="differs from its recorded hash"):
        prebuilt.import_taskcompendium_cohort(_cohort(1))


def test_a_duplicate_canonical_task_is_refused(tmp_path, monkeypatch):
    path = _write_canonical(tmp_path, [_canonical_task("a"), _canonical_task("a")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with pytest.raises(ValueError, match="Duplicate published task"):
        prebuilt.import_taskcompendium_cohort(_cohort(2))


def test_a_canonical_row_without_a_usable_environment_is_refused(tmp_path, monkeypatch):
    row = _canonical_task("a")
    task = json.loads(row["task_spec"])
    task["environment_requirements"]["docker_image"] = None
    task["environment_requirements"]["capabilities"] = ["network"]
    row["task_spec"] = json.dumps(task)
    row["task_sha256"] = hashlib.sha256(row["task_spec"].encode()).hexdigest()
    path = _write_canonical(tmp_path, [row])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with pytest.raises(ValueError, match="declares no environment"):
        prebuilt.import_taskcompendium_cohort(_cohort(1))


@pytest.mark.parametrize("mode", [SourceProcessingMode.SAMPLE, SourceProcessingMode.FULL])
def test_prebuilt_import_publishes_readable_admitted_and_converted_views(tmp_path, monkeypatch, mode):
    published = _write(tmp_path, [_task("a"), _task("b")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(published))
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    monkeypatch.setattr("rigging.filesystem.cluster_config.region_from_metadata", lambda: None)
    source = RlDataSource(
        config=_cohort(2),
        pipeline=prebuilt.import_prebuilt,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="static",
            upstream_name="static",
            build_path="test",
            origin=SourceOrigin.MARIN,
        ),
    )
    artifact = run(prebuilt.import_prebuilt(source, PipelineOptions(mode, CampaignRuntime())))[0]
    destination = Path(artifact.path)
    manifest = json.loads((destination / "manifest.json").read_text())
    assert (manifest["mode"], manifest["intended_use"]) == (mode.value, "train")
    assert (destination / "tasks.parquet").read_bytes() == published.read_bytes()
    for view in ("normalize", "final"):
        rows = pq.read_table(next((destination / view).glob("*.parquet"))).to_pylist()
        assert [TaskSpec.model_validate_json(row["task_json"]).id for row in rows] == ["a", "b"]

    _write_corpus({"fixture": str(destination)}, [], str(tmp_path / "report.json"), "converted")
    corpus = json.loads((tmp_path / "corpus.json").read_text())
    assert corpus["sources"][0]["converted_rows"] == 2


def test_the_manifest_records_the_cohorts_declared_use(tmp_path, monkeypatch):
    published = _write(tmp_path, [_task("a")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(published))
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    monkeypatch.setattr("rigging.filesystem.cluster_config.region_from_metadata", lambda: None)
    source = RlDataSource(
        config=replace(_cohort(1), intended_use=IntendedUse.EVAL),
        pipeline=prebuilt.import_prebuilt,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="static",
            upstream_name="static",
            build_path="test",
            origin=SourceOrigin.MARIN,
        ),
    )
    artifact = run(prebuilt.import_prebuilt(source, PipelineOptions(SourceProcessingMode.FULL, CampaignRuntime())))[0]
    manifest = json.loads((Path(artifact.path) / "manifest.json").read_text())
    assert manifest["intended_use"] == "eval"


def test_a_canonical_release_publishes_its_exact_task_bytes_and_views(tmp_path, monkeypatch):
    published = _write_canonical(tmp_path, [_canonical_task("a"), _canonical_task("b")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(published))
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    monkeypatch.setattr("rigging.filesystem.cluster_config.region_from_metadata", lambda: None)
    source = RlDataSource(
        config=_cohort(2),
        pipeline=prebuilt.import_taskcompendium_prebuilt,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="static",
            upstream_name="static",
            build_path="test",
            origin=SourceOrigin.MARIN,
        ),
    )
    artifact = run(
        prebuilt.import_taskcompendium_prebuilt(source, PipelineOptions(SourceProcessingMode.FULL, CampaignRuntime()))
    )[0]
    destination = Path(artifact.path)
    assert (destination / "tasks.parquet").read_bytes() == published.read_bytes()
    for view in ("normalize", "final"):
        rows = pq.read_table(next((destination / view).glob("*.parquet"))).to_pylist()
        assert [TaskSpec.model_validate_json(row["task_json"]).id for row in rows] == ["a", "b"]
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["row_count"] == 2
