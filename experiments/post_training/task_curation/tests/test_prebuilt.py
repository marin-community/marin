# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The prebuilt importer admits a cohort only as published and only when valid."""

import hashlib
import json
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.status_taxonomy import DataRestriction
from marin.execution.lazy import StepContext, run
from shellbox.machine import CommandSemantics
from taskcompendium.convert.answers import unsupported
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    FileReward,
    GraderMachine,
    NoGrader,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.models import NormalizedTask, field_change
from taskcompendium.pipeline.source_processing import SourceProcessingMode
from taskcompendium.runtime.environment import task_shell
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation import prebuilt
from experiments.post_training.task_curation.campaign import CampaignRuntime
from experiments.post_training.task_curation.config import PipelineOptions
from experiments.post_training.task_curation.datasets.swe_rebench_v2 import sealed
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
    """A canonical ``task_spec`` row at schema 0.30, optionally with fields from a sibling schema."""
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


def _cohort(rows: int):
    return prebuilt.PrebuiltCohort(name="c", version="2026.11.12.1", repo="org/repo", revision="rev", expected_rows=rows)


def _source(pipeline, rows: int) -> RlDataSource:
    return RlDataSource(
        config=_cohort(rows),
        pipeline=pipeline,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="static",
            upstream_name="static",
            build_path="test",
            origin=SourceOrigin.MARIN,
        ),
    )


def _run_import(tmp_path, pipeline, expected_rows: int):
    options = PipelineOptions(SourceProcessingMode.FULL, CampaignRuntime())
    step = pipeline(_source(pipeline, expected_rows), options)
    context = StepContext.for_run(str(tmp_path / "output"), str(tmp_path))
    step.run(step.build_config(context))


def test_a_cohort_smaller_than_recorded_is_refused(tmp_path, monkeypatch):
    path = _write(tmp_path, [_task("a")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with pytest.raises(ValueError, match="has 1 rows, expected 2"):
        _run_import(tmp_path, prebuilt.import_prebuilt, 2)
    assert not (tmp_path / "output").exists()


def test_an_envelope_without_machine_shapes_is_refused(tmp_path, monkeypatch):
    row = _task("a")
    row["lowered_task_spec"] = json.dumps({"task": json.loads(row["lowered_task_spec"])["task"]})
    path = _write(tmp_path, [row])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with pytest.raises(ValueError, match="no runtime machines"):
        _run_import(tmp_path, prebuilt.import_prebuilt, 1)


def test_a_canonical_cohort_validates_its_rows_and_ignores_sibling_publisher_nulls(tmp_path, monkeypatch):
    rows = [
        _canonical_row("a", extra_fields={"integrity_contract": None, "execution_requirements": None}),
        _canonical_row("b"),
    ]
    path = _write_canonical(tmp_path, rows)
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    assert prebuilt.canonical_cohort(_cohort(2)) == str(path)


def test_a_canonical_task_that_differs_from_its_recorded_hash_is_refused(tmp_path, monkeypatch):
    row = _canonical_row("a")
    row["task_sha256"] = "0" * 64
    path = _write_canonical(tmp_path, [_canonical_row("valid"), row])
    monkeypatch.setattr(prebuilt, "ROW_BATCH", 1)
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with pytest.raises(ValueError, match="differs from its recorded hash"):
        _run_import(tmp_path, prebuilt.import_canonical_prebuilt, 2)
    assert not (tmp_path / "output").exists()


def test_a_canonical_cohort_with_a_duplicate_task_is_refused(tmp_path, monkeypatch):
    path = _write_canonical(tmp_path, [_canonical_row("a"), _canonical_row("a")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with pytest.raises(ValueError, match="Duplicate published task"):
        prebuilt.canonical_cohort(_cohort(2))


@pytest.mark.parametrize(
    "layout, rows, pipeline",
    [
        ("lowered", [_task("a"), _task("b")], prebuilt.import_prebuilt),
        ("canonical", [_canonical_row("a"), _canonical_row("b")], prebuilt.import_canonical_prebuilt),
    ],
    ids=["lowered", "canonical"],
)
@pytest.mark.parametrize("mode", [SourceProcessingMode.SAMPLE, SourceProcessingMode.FULL])
def test_prebuilt_import_publishes_readable_admitted_and_converted_views(
    tmp_path, monkeypatch, mode, layout, rows, pipeline
):
    if layout == "lowered":
        published = _write(tmp_path, rows)
    else:
        published = _write_canonical(tmp_path, rows)
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(published))
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    monkeypatch.setattr("rigging.filesystem.cluster_config.region_from_metadata", lambda: None)
    artifact = run(pipeline(_source(pipeline, 2), PipelineOptions(mode, CampaignRuntime())))[0]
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


def test_canonical_import_keeps_repairs_and_rejects_only_from_final(tmp_path, monkeypatch):
    published = _write_canonical(tmp_path, [_canonical_row("held"), _canonical_row("old")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(published))
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    monkeypatch.setattr("rigging.filesystem.cluster_config.region_from_metadata", lambda: None)

    def rename(document: str) -> NormalizedTask:
        original = TaskSpec.model_validate_json(document)
        task = original.model_copy(update={"id": f"new-{original.id}"})
        return NormalizedTask(task, field_change("id", original=original.id, replacement=task.id, reason="Rename"))

    def holdout(task: TaskSpec):
        if task.id == "new-held":
            return unsupported("held_out", "Reserved for evaluation")
        return None

    source = _source(prebuilt.import_canonical_prebuilt, 2)
    options = PipelineOptions(SourceProcessingMode.FULL, CampaignRuntime())
    step = prebuilt.import_canonical_prebuilt(source, options, read_task=rename, reject_task=holdout)
    destination = Path(run(step)[0].path)
    rejected, admitted = pq.read_table(destination / "normalize").to_pylist()
    assert rejected["task_json"] is None
    assert rejected["normalization_reason"] == "held_out"
    assert rejected["normalization_detail"] == "Reserved for evaluation"
    assert rejected["normalization_changes"] == [
        {"field": "id", "original": "held", "replacement": "new-held", "reason": "Rename"}
    ]
    assert admitted["normalization_changes"] == [
        {"field": "id", "original": "old", "replacement": "new-old", "reason": "Rename"}
    ]
    assert pq.read_table(destination / "final").to_pylist() == [admitted]
    manifest = json.loads((destination / "manifest.json").read_text())
    assert (manifest["input_rows"], manifest["converted_rows"], manifest["admitted_rows"]) == (2, 1, 1)
    assert manifest["rejections"] == {"held_out": 1}
    assert (destination / "tasks.parquet").read_bytes() == published.read_bytes()


SEALED_PACKAGE = {
    "task.toml": (
        """\
version = "1.0"

[agent]
timeout_sec = 3000.0
user = "10001"

[verifier]
timeout_sec = 2400.0

[environment]
cpus = 4
memory_mb = 8192
storage_mb = 10240
allow_internet = true
workdir = "/testbed"

[environment.setup]
command = "set -euo pipefail; [[ -o posix ]] && exit 1; touch setup-ran"
timeout_sec = 3600.0
"""
    ),
    "instruction.md": "Fix the repository.\n",
    "environment/Dockerfile": f"FROM {IMAGE}\nWORKDIR /testbed\n",
    "setup_files/input.zlib": "payload",
    "tests/test.sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
}


def _sealed_row(task_id: str) -> dict:
    """A sealed release row: a Harbor package that only Harbor grades."""
    wrapper = TaskSpec(
        id=task_id,
        context=ConversationInput(events=(TextMessage(role="user", content=SEALED_PACKAGE["instruction.md"]),)),
        environment_requirements=EnvironmentRequirements(setup_commands=("true",)),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=NoGrader(reason="Harbor grades the completed trial"),
        source=Source(dataset="d", revision="r", row=task_id, importer_revision="1"),
        resources=ResourceGroups(
            verifier=tuple(inline_resource(path, content.encode()) for path, content in SEALED_PACKAGE.items()),
            oracle=(inline_resource("solution/solve.sh", b"#!/bin/bash\ntrue\n"),),
        ),
        tags=("harbor", "swe-rebench"),
    )
    serialized = wrapper.model_dump_json()
    return {"task_spec": serialized, "task_sha256": hashlib.sha256(serialized.encode()).hexdigest()}


def test_a_sealed_swe_rebench_package_is_admitted_with_its_own_grader_and_size(tmp_path, monkeypatch):
    published = tmp_path / "tasks.parquet"
    pq.write_table(pa.Table.from_pylist([_sealed_row(task_id) for task_id in ("a", "b")]), published)
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(published))
    monkeypatch.setattr(prebuilt, "ROW_BATCH", 1)
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    monkeypatch.setattr("rigging.filesystem.cluster_config.region_from_metadata", lambda: None)

    options = PipelineOptions(SourceProcessingMode.FULL, CampaignRuntime())
    artifact = run(sealed.import_sealed_release(_source(sealed.import_sealed_release, 2), options))[0]
    admitted = pq.read_table(next((Path(artifact.path) / "final").glob("*.parquet"))).to_pylist()
    tasks = [TaskSpec.model_validate_json(row["task_json"]) for row in admitted]
    assert [task.id for task in tasks] == ["a", "b"]
    for task in tasks:
        requirements = task.environment_requirements
        assert (requirements.cpus, requirements.memory_mb, requirements.storage_mb) == (4, 8192, 10240)
        assert isinstance(task.grader, ScriptGrader)
        assert (task.grader.placement, task.grader.argv) == (AgentMachine(), ("bash", "/tests/test.sh"))
        assert [resource.path for resource in task.resources.worker] == ["setup_files/input.zlib"]
        assert [resource.path for resource in task.resources.oracle] == ["solution/solve.sh"]
        assert task.tags == ("harbor", "swe-rebench")
    subprocess.run(task_shell(tasks[0].environment_requirements.setup_commands[-1]), cwd=tmp_path, check=True)
    assert (tmp_path / "setup-ran").exists()


def _defective_cohort(rows: int, defects: set[str]):
    return prebuilt.PrebuiltCohort(
        name="c",
        version="2026.11.12.1",
        repo="org/repo",
        revision="rev",
        expected_rows=rows,
        defect_keys=frozenset(defects),
    )


def test_a_canonical_cohort_drops_a_pinned_defective_task(tmp_path, monkeypatch):
    path = _write_canonical(tmp_path, [_canonical_row("a"), _canonical_row("b"), _canonical_row("c")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    assert prebuilt.canonical_cohort(_defective_cohort(2, {"b"})) == str(path)


def test_a_defect_pin_the_cohort_no_longer_holds_is_refused(tmp_path, monkeypatch):
    path = _write_canonical(tmp_path, [_canonical_row("a"), _canonical_row("b")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    with pytest.raises(ValueError, match=r"no longer holds the pinned defective tasks \['z'\]"):
        prebuilt.canonical_cohort(_defective_cohort(1, {"z"}))


def test_a_lowered_cohort_drops_a_pinned_defective_task(tmp_path, monkeypatch):
    path = _write(tmp_path, [_task("a"), _task("b")])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    assert prebuilt.import_cohort(_defective_cohort(1, {"b"})) == str(path)
