# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The prebuilt importer admits a cohort only as published and only when valid."""

import hashlib
import json
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.status_taxonomy import DataRestriction
from marin.execution.lazy import run
from shellbox.machine import CommandSemantics
from taskcompendium.models import (
    AnswerType,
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
from taskcompendium.pipeline.source_processing import SourceProcessingMode

from experiments.post_training.task_curation import prebuilt
from experiments.post_training.task_curation.campaign import CampaignRuntime
from experiments.post_training.task_curation.config import PipelineOptions
from experiments.post_training.task_curation.datasets.campaign_releases import read_atlas_row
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


def _canonical_row(task_id: str, *, extra_fields: dict | None = None) -> dict:
    """A canonical ``task_spec`` row at schema 0.30, optionally with sibling-publisher nulls."""
    spec = _task(task_id)["lowered_task_spec"]
    document = json.loads(spec)["task"]
    document["schema_version"] = "0.30"
    for name, value in (extra_fields or {}).items():
        document[name] = value
    serialized = json.dumps(document)
    return {"path": task_id, "task_spec": serialized, "task_sha256": hashlib.sha256(serialized.encode()).hexdigest()}


def _write_canonical(tmp_path, rows: list[dict]):
    path = tmp_path / "tasks.parquet"
    table = pa.Table.from_pylist(
        rows,
        schema=pa.schema([("path", pa.string()), ("task_spec", pa.string()), ("task_sha256", pa.string())]),
    )
    pq.write_table(table, path)
    return path


def _write(tmp_path, rows: list[dict]):
    path = tmp_path / "tasks.parquet"
    table = pa.Table.from_pylist(rows, schema=pa.schema([("path", pa.string()), ("lowered_task_spec", pa.string())]))
    pq.write_table(table, path)
    return path


def _atlas_row(task_id: str) -> dict:
    spec = json.loads(_task(task_id)["lowered_task_spec"])["task"]
    return {"task_id": task_id, "grader_config_json": json.dumps({"taskcompendium_spec": spec})}


def _write_atlas(tmp_path, rows: list[dict]):
    path = tmp_path / "atlas_tasks.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def _cohort(rows: int):
    return prebuilt.PrebuiltCohort(name="c", version="2026.11.12.1", repo="org/repo", revision="rev", expected_rows=rows)


def test_a_published_cohort_is_downloaded_and_validated(tmp_path, monkeypatch):
    path = _write(tmp_path, [_task("a"), _task("b")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with prebuilt.import_cohort(_cohort(2)) as local:
        assert local == path


def test_a_cohort_smaller_than_recorded_is_refused(tmp_path, monkeypatch):
    path = _write(tmp_path, [_task("a")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with pytest.raises(ValueError, match="has 1 rows, expected 2"):
        with prebuilt.import_cohort(_cohort(2)):
            pytest.fail("a cohort smaller than recorded must be refused")


def test_an_envelope_without_machine_shapes_is_refused(tmp_path, monkeypatch):
    row = _task("a")
    row["lowered_task_spec"] = json.dumps({"task": json.loads(row["lowered_task_spec"])["task"]})
    path = _write(tmp_path, [row])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with pytest.raises(ValueError, match="no runtime machines"):
        with prebuilt.import_cohort(_cohort(1)):
            pytest.fail("an envelope without machine shapes must be refused")


def test_a_canonical_cohort_validates_its_rows_and_ignores_sibling_publisher_nulls(tmp_path, monkeypatch):
    rows = [
        _canonical_row("a", extra_fields={"integrity_contract": None, "execution_requirements": None}),
        _canonical_row("b"),
    ]
    path = _write_canonical(tmp_path, rows)
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with prebuilt.canonical_cohort(_cohort(2)) as local:
        assert local == path


def test_a_canonical_task_that_differs_from_its_recorded_hash_is_refused(tmp_path, monkeypatch):
    row = _canonical_row("a")
    row["task_sha256"] = "0" * 64
    path = _write_canonical(tmp_path, [row])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with pytest.raises(ValueError, match="differs from its recorded hash"):
        with prebuilt.canonical_cohort(_cohort(1)):
            pytest.fail("a task that differs from its recorded hash must be refused")


def test_a_canonical_cohort_with_a_duplicate_task_is_refused(tmp_path, monkeypatch):
    path = _write_canonical(tmp_path, [_canonical_row("a"), _canonical_row("a")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with pytest.raises(ValueError, match="Duplicate published task"):
        with prebuilt.canonical_cohort(_cohort(2)):
            pytest.fail("a duplicate published task must be refused")


@pytest.mark.parametrize(
    "layout, rows, pipeline",
    [
        ("lowered", [_task("a"), _task("b")], prebuilt.import_prebuilt),
        ("canonical", [_canonical_row("a"), _canonical_row("b")], prebuilt.import_canonical_prebuilt),
        ("atlas", [_atlas_row("a"), _atlas_row("b")], prebuilt.canonical_prebuilt_pipeline(read_atlas_row)),
    ],
    ids=["lowered", "canonical", "atlas"],
)
@pytest.mark.parametrize("mode", [SourceProcessingMode.SAMPLE, SourceProcessingMode.FULL])
def test_prebuilt_import_publishes_readable_admitted_and_converted_views(
    tmp_path, monkeypatch, mode, layout, rows, pipeline
):
    published = {"lowered": _write, "canonical": _write_canonical, "atlas": _write_atlas}[layout](tmp_path, rows)
    cohort: prebuilt.CohortSource = _cohort(2)
    if layout == "atlas":
        cohort = prebuilt.StorageCohort(
            name="c",
            version="2026.11.12.1",
            repo="org/repo",
            expected_rows=2,
            url=published.as_uri(),
            sha256=hashlib.sha256(published.read_bytes()).hexdigest(),
        )
        pipeline = prebuilt.canonical_prebuilt_pipeline(read_atlas_row)
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    else:
        monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(published))
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    monkeypatch.setattr("rigging.filesystem.cluster_config.region_from_metadata", lambda: None)
    source = RlDataSource(
        config=cohort,
        pipeline=pipeline,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="static",
            upstream_name="static",
            build_path="test",
            origin=SourceOrigin.MARIN,
        ),
    )
    artifact = run(pipeline(source, PipelineOptions(mode, CampaignRuntime())))[0]
    destination = Path(artifact.path)
    manifest = json.loads((destination / "manifest.json").read_text())
    assert (manifest["mode"], manifest["intended_use"]) == (mode.value, "train")
    assert (destination / "tasks.parquet").read_bytes() == published.read_bytes()
    for view in ("normalize", "final"):
        rows = pq.read_table(next((destination / view).glob("*.parquet"))).to_pylist()
        assert [TaskSpec.model_validate_json(row["task_json"]).id for row in rows] == ["a", "b"]
        assert [row["original_path"] for row in rows] == ["a", "b"]
    if layout == "atlas":
        assert not list(tmp_path.glob("prebuilt-cohort-*"))

    _write_corpus({"fixture": str(destination)}, [], str(tmp_path / "report.json"), "converted")
    corpus = json.loads((tmp_path / "corpus.json").read_text())
    assert corpus["sources"][0]["converted_rows"] == 2


def test_a_direct_url_cohort_with_a_mismatched_digest_is_refused(tmp_path: Path):
    published = _write_atlas(tmp_path, [_atlas_row("a"), _atlas_row("b")])
    cohort = prebuilt.StorageCohort(
        name="c",
        version="2026.11.12.1",
        repo="org/repo",
        expected_rows=2,
        url=published.as_uri(),
        sha256="0" * 64,
    )
    with pytest.raises(ValueError):
        with prebuilt.canonical_cohort(cohort, read_atlas_row):
            pytest.fail("a mismatched digest must be refused")
