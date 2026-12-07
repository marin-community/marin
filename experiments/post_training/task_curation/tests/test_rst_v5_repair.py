# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The second-order RST repair converter passes the digest-pinned retained rows through."""

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.models import DockerBuildContext, Source, TaskSpec
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.rst_v5_repair import convert
from experiments.post_training.task_curation.shell_heredoc_repair import REPAIR_VERSION

RETAINED_REPO = (
    "open-athena/rst-laion-rts-1k-rootless-apptainer-1e0af0eb-retained-63af5aa5ea66f72622595b198173ce20ef9e167e"
)
RETAINED_REVISION = "f644f115ceee65b34711025f32110d11cd2010fe"
HEREDOC_LABEL = "heredoc_repair_version"


class FakeRow:
    """The staged-row shape the converter consumes: id, positional locator, parquet columns."""

    def __init__(self, record: dict, index: int, row_id: str | None = None):
        self.id = row_id if row_id is not None else record["id"]
        self.source = Source(
            dataset=RETAINED_REPO,
            revision=RETAINED_REVISION,
            row=f"tasks.parquet:{index}",
            importer_revision="test",
        )
        self.data = record


def _rows() -> list[dict]:
    path = Path(hf_hub_download(RETAINED_REPO, "tasks.parquet", repo_type="dataset", revision=RETAINED_REVISION))
    return pq.read_table(path).to_pylist()


@pytest.fixture(scope="module")
def retained() -> list[dict]:
    return _rows()


def _strip_identity(spec: dict) -> dict:
    """Drop the fields the repair retargets: the derived id and source provenance."""
    return {key: value for key, value in spec.items() if key not in ("id", "source")}


def _with_environment(spec: TaskSpec, environment: dict) -> TaskSpec:
    grader = spec.grader
    return spec.model_copy(
        update={
            "environment_requirements": spec.environment_requirements.model_copy(update=environment),
            "grader": (
                grader.model_copy(update={"environment": grader.environment.model_copy(update=environment)})
                if grader.environment is not None
                else grader
            ),
        }
    )


@pytest.mark.data_integration
def test_every_retained_row_passes_through(retained) -> None:
    """All 621 rows convert: environments stay digest-pinned, bytes unchanged."""
    assert len(retained) == 621
    heredoc = 0
    for index, record in enumerate(retained):
        normalized = convert(FakeRow(record, index), None)
        produced = json.loads(normalized.task.model_dump_json())
        expected = json.loads(record["task_spec"])
        assert _strip_identity(produced) == _strip_identity(expected), record["id"]
        assert produced["environment_requirements"]["docker_build"] is None
        assert produced["environment_requirements"]["docker_image"] is not None
        if HEREDOC_LABEL in (expected.get("labels") or {}):
            heredoc += 1
            assert produced["labels"][HEREDOC_LABEL] == REPAIR_VERSION
    assert heredoc == 50, f"expected the 50 heredoc-repaired rows, found {heredoc}"


@pytest.mark.data_integration
def test_the_identity_retargets_to_the_staged_row(retained) -> None:
    """The produced id/source bind the converting row: the pipeline's derived id and its locator."""
    record = retained[0]
    normalized = convert(FakeRow(record, 7, row_id="derived-from-the-converting-tip"), None)
    assert normalized.task.id == "derived-from-the-converting-tip"
    assert normalized.task.source.row == "tasks.parquet:7"
    assert normalized.task.source.dataset == RETAINED_REPO


@pytest.mark.data_integration
def test_a_docker_build_row_refuses(retained) -> None:
    """A build-context row is not the digest-pinned release's input."""
    spec = TaskSpec.model_validate_json(retained[0]["task_spec"])
    build = DockerBuildContext(files=(inline_resource("Dockerfile", b"FROM ubuntu:24.04\n"),))
    record_spec = _with_environment(spec, {"docker_build": build, "docker_image": None})
    encoded = record_spec.model_dump_json()
    record = {"id": record_spec.id, "task_spec": encoded}
    with pytest.raises(ValueError, match="docker build context"):
        convert(FakeRow(record, 0), None)


@pytest.mark.data_integration
def test_an_unpinned_row_refuses(retained) -> None:
    """An actor environment with neither pin is a shape defect, never a silent passthrough."""
    spec = TaskSpec.model_validate_json(retained[0]["task_spec"])
    record_spec = spec.model_copy(
        update={
            "environment_requirements": spec.environment_requirements.model_copy(
                update={"docker_build": None, "docker_image": None}
            )
        }
    )
    encoded = record_spec.model_dump_json()
    record = {"id": record_spec.id, "task_spec": encoded}
    with pytest.raises(ValueError, match="no registry image pin"):
        convert(FakeRow(record, 0), None)


@pytest.mark.data_integration
def test_a_mismatched_staged_id_refuses(retained) -> None:
    """The staged parquet's id column must agree with its TaskSpec."""
    record = dict(retained[0])
    record["id"] = "another-id"
    with pytest.raises(ValueError, match="id differs from its TaskSpec"):
        convert(FakeRow(record, 0), None)
