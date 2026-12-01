# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The retained importer admits a retention release only as published and only when valid."""

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.curation import DatasetRelease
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

from experiments.post_training.task_curation import retained_release
from experiments.post_training.task_curation.campaign import CampaignRuntime
from experiments.post_training.task_curation.config import PipelineOptions
from experiments.post_training.task_curation.retained_release import RetainedCohort
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, SourceReference

IMAGE = "ubuntu:24.04@sha256:" + "a" * 64


def _task(task_id: str) -> dict:
    requirements = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=IMAGE,
        working_directory="/app",
        setup_commands=("true",),
    )
    grader = ScriptGrader(
        argv=("true",),
        placement=GraderMachine(
            environment=EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=IMAGE)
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
    serialized = spec.model_dump_json()
    return {
        "task_spec": serialized,
        "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        "runtime": "{}",
    }


def _write(tmp_path, rows: list[dict]):
    path = tmp_path / "tasks.parquet"
    table = pa.Table.from_pylist(
        rows,
        schema=pa.schema(
            [("task_spec", pa.string()), ("task_sha256", pa.string()), ("runtime", pa.large_string())]
        ),
    )
    pq.write_table(table, path, compression="zstd")
    return path


def _cohort(path: Path, rows: int):
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return RetainedCohort(
        name="retained-cohort",
        version="2026.12.01.1",
        release=DatasetRelease(repo="org/retained", revision="rev", url="https://example.org/retained/tree/rev"),
        original_dataset=SourceReference("org/original", "rev0", "https://example.org/original/tree/rev0"),
        expected_rows=rows,
        tasks_parquet_sha256=sha,
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://example/retention-evidence.json",
    )


def _source(cohort: RetainedCohort) -> RlDataSource:
    return RlDataSource(
        pipeline=retained_release.import_retained,
        config=cohort,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="retained",
            upstream_name="retained",
            build_path="test",
            origin=SourceOrigin.MARIN,
        ),
    )


def test_a_retained_release_is_downloaded_and_validated(tmp_path, monkeypatch):
    path = _write(tmp_path, [_task("a"), _task("b")])
    monkeypatch.setattr(retained_release, "hf_hub_download", lambda *_args, **_kwargs: str(path))
    source = _source(_cohort(path, 2))
    artifact = run(
        retained_release.import_retained(source, PipelineOptions(SourceProcessingMode.FULL, CampaignRuntime()))
    )[0]
    destination = Path(artifact.path)
    assert (destination / "tasks.parquet").read_bytes() == path.read_bytes()
    manifest = json.loads((destination / "manifest.json").read_text())
    assert (manifest["intended_use"], manifest["admitted_rows"], manifest["input_rows"]) == ("train", 2, 2)
    assert manifest["retention_evidence"].startswith("s3://")
    for view in ("normalize", "final"):
        rows = pq.read_table(next((destination / view).glob("*.parquet"))).to_pylist()
        assert [TaskSpec.model_validate_json(row["task_json"]).id for row in rows] == ["a", "b"]
        assert all(row["runtime"] == "{}" for row in rows)


def test_a_release_that_differs_from_its_recorded_sha_is_refused(tmp_path, monkeypatch):
    path = _write(tmp_path, [_task("a")])
    cohort = _cohort(path, 1)
    object.__setattr__(cohort, "tasks_parquet_sha256", "0" * 64)
    monkeypatch.setattr(retained_release, "hf_hub_download", lambda *_args, **_kwargs: str(path))
    invocation = retained_release.RetainedImport(cohort, str(tmp_path / "out"), SourceProcessingMode.FULL)
    with pytest.raises(ValueError, match="differs from its publication readback receipt"):
        retained_release.run_retained_import(invocation)


def test_a_retained_task_whose_bytes_changed_after_publication_is_refused(tmp_path, monkeypatch):
    rows = [_task("a"), _task("a")]
    rows[1]["task_sha256"] = "0" * 64
    path = _write(tmp_path, rows)
    cohort = _cohort(path, 2)
    monkeypatch.setattr(retained_release, "hf_hub_download", lambda *_args, **_kwargs: str(path))
    invocation = retained_release.RetainedImport(cohort, str(tmp_path / "out"), SourceProcessingMode.FULL)
    with pytest.raises(ValueError, match="Repeated or changed retained task"):
        retained_release.run_retained_import(invocation)


def test_a_retained_release_smaller_than_its_frozen_plan_is_refused(tmp_path, monkeypatch):
    path = _write(tmp_path, [_task("a")])
    cohort = _cohort(path, 2)
    monkeypatch.setattr(retained_release, "hf_hub_download", lambda *_args, **_kwargs: str(path))
    invocation = retained_release.RetainedImport(cohort, str(tmp_path / "out"), SourceProcessingMode.FULL)
    with pytest.raises(ValueError, match="differs from its frozen plan"):
        retained_release.run_retained_import(invocation)
