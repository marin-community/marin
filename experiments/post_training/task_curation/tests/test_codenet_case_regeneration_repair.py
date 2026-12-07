# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The codenet case-regeneration repair converts the sealed artifact's floored rows."""

import base64
import hashlib
import json

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, RawRow, Source

import experiments.post_training.task_curation.datasets.tasktrove.codenet_case_regeneration_repair as binding
from experiments.post_training.task_curation.datasets.tasktrove.codenet_case_regeneration_repair import (
    INGEST_CONVERTER,
    UNDER_FLOOR_CENSUS,
    UNDER_FLOOR_REASON,
    convert,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter

RELEASE_REPO = "open-athena/task-trove-laion-exp-rpt-codenet-python-v4-36a8f53c-taskcompendium-20261112"
RELEASE_REVISION = "339b44af844aa0742706a9f8ab8a4d6a145f36f0"


def parent_context():
    return ConversionContext({}, None)


def release_row(record: dict) -> RawRow:
    return RawRow(
        record["path"],
        Source(dataset=RELEASE_REPO, revision=RELEASE_REVISION, row=record["path"], importer_revision="repair"),
        record,
    )


@pytest.fixture(scope="module")
def first_row():
    file_path = hf_hub_download(
        repo_id=RELEASE_REPO,
        repo_type="dataset",
        filename="tasks.parquet",
        revision=RELEASE_REVISION,
    )
    return release_row(pq.read_table(file_path).slice(0, 1).to_pylist()[0])


@pytest.fixture()
def sealed_record(first_row):
    """A sealed artifact record in the real shape: digest cases + parallel payload lists, at the floor."""
    document = json.loads(first_row.data["task_spec"])
    seeds = [
        base64.b64decode(item["source"]["content_base64"]).decode()
        for item in document["resources"]["verifier"]
        if str(item.get("path", "")).startswith("tests/inputs/")
    ]
    inputs = [seeds[index % len(seeds)] for index in range(20)]
    outputs = [f"{hashlib.sha256(payload.encode()).hexdigest()[:8]}\n" for payload in inputs]
    cases = [
        {
            "input_sha256": hashlib.sha256(payload.encode()).hexdigest(),
            "output_sha256": hashlib.sha256(output.encode()).hexdigest(),
        }
        for payload, output in zip(inputs, outputs, strict=True)
    ]
    return {
        "path": first_row.data["path"],
        "cases": cases,
        "inputs": inputs,
        "outputs": outputs,
        "shortfall": 0,
        "note": None,
    }


def test_binding_declares_the_campaign_controls_and_the_under_floor_census():
    assert (
        load_converter(
            "experiments.post_training.task_curation.datasets.tasktrove.codenet_case_regeneration_repair"
        ).convert
        is INGEST_CONVERTER.convert
    )
    assert INGEST_CONVERTER.expected_rejections == UNDER_FLOOR_CENSUS


@pytest.mark.data_integration
def test_convert_rebuilds_the_verifier_package_from_the_sealed_artifact(first_row, sealed_record, monkeypatch):
    monkeypatch.setattr(binding, "_RECORDS", {sealed_record["path"]: sealed_record})
    monkeypatch.setattr(binding, "resolve_base_digest", lambda base: f"{base}@sha256:{'a' * 64}", raising=False)
    result = convert(first_row, parent_context())
    assert not isinstance(result, ImportRejection)
    task = result.task
    assert task.id == first_row.id and task.source == first_row.source
    # The grader stays the row's own native-package verifier, untouched.
    assert task.grader is None or getattr(task.grader, "kind", None) == "none"
    verifier_paths = [resource.path for resource in task.resources.verifier]
    generated = [path for path in verifier_paths if path.startswith("tests/inputs/input_")]
    assert len(generated) == len(sealed_record["cases"]) >= 20
    for resource in task.resources.verifier:
        if resource.path.startswith("tests/inputs/"):
            index = int(resource.path.rsplit("_", 1)[1].split(".")[0])
            expected = sealed_record["inputs"][index]
            assert base64.b64decode(resource.source.content_base64) == expected.encode()
    metadata = next(resource for resource in task.resources.verifier if resource.path == "metadata.json")
    lineage = json.loads(base64.b64decode(metadata.source.content_base64))["case_regeneration"]
    assert lineage["cases"] == len(sealed_record["cases"]) and lineage["floor"] == 20
    fields = {change.field for change in result.changes}
    assert fields <= {"id", "source", "environment_requirements.docker_build"}


@pytest.mark.data_integration
def test_convert_pins_the_declared_contexts_floating_base(first_row, sealed_record, monkeypatch):
    """The actor Dockerfile's floating FROM lands digest-pinned (the environment build's gate)."""
    monkeypatch.setattr(binding, "_RECORDS", {sealed_record["path"]: sealed_record})
    monkeypatch.setattr(binding, "resolve_base_digest", lambda base: f"{base}@sha256:{'b' * 64}")
    result = convert(first_row, parent_context())
    task = result.task
    build = task.environment_requirements.docker_build
    dockerfile = next(
        base64.b64decode(item.source.content_base64).decode()
        for item in build.files
        if item.path.lower().endswith("dockerfile")
    )
    assert f"FROM python:3.12-slim@sha256:{'b' * 64}" in dockerfile
    assert "FROM python:3.12-slim\n" not in dockerfile
    pin_change = next(change for change in result.changes if change.field == "environment_requirements.docker_build")
    assert "python:3.12-slim" in pin_change.original


@pytest.mark.data_integration
def test_convert_rejects_an_under_floor_row_as_a_reviewed_defection(first_row, sealed_record, monkeypatch):
    under_floor = {**sealed_record, "cases": sealed_record["cases"][:3], "shortfall": 17}
    monkeypatch.setattr(binding, "_RECORDS", {under_floor["path"]: under_floor})
    serialized = first_row.data["task_spec"]
    row = RawRow(
        "under-floor",
        first_row.source,
        {
            "path": under_floor["path"],
            "task_spec": serialized,
            "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        },
    )
    result = convert(row, parent_context())
    assert isinstance(result, ImportRejection)
    assert result.kind is ImportFailureKind.SOURCE_DEFECT
    assert result.reason == UNDER_FLOOR_REASON
    assert "3 cases below the 20-case floor" in result.detail


@pytest.mark.data_integration
def test_convert_fails_closed_on_a_missing_record(first_row, sealed_record, monkeypatch):
    monkeypatch.setattr(binding, "_RECORDS", {"some-other-row": sealed_record})
    with pytest.raises(ValueError, match="absent from the sealed generation artifact"):
        convert(first_row, parent_context())


@pytest.mark.data_integration
def test_convert_fails_closed_on_a_hash_mismatch(sealed_record, monkeypatch):
    monkeypatch.setattr(binding, "_RECORDS", {sealed_record["path"]: sealed_record})
    row = RawRow(
        sealed_record["path"],
        Source(dataset=RELEASE_REPO, revision=RELEASE_REVISION, row="x", importer_revision="repair"),
        {"path": "x", "task_spec": "{}", "task_sha256": "0" * 64},
    )
    with pytest.raises(ValueError, match="differs from its recorded content hash"):
        convert(row, parent_context())
