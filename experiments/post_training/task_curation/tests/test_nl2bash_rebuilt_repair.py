# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The nl2bash rebuilt repair converts the published envelopes, retaining reviewed defects."""

import json

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.models import VerifyitGrader
from taskcompendium.pipeline.models import ImportRejection, RawRow, Source

from experiments.post_training.task_curation.datasets.tasktrove import nl2bash
from experiments.post_training.task_curation.datasets.tasktrove.nl2bash_rebuilt_repair import (
    INGEST_CONVERTER,
    convert,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter
from experiments.post_training.task_curation.tests.conversion import fixture_context

RELEASE_REPO = "open-athena/nl2bash-v1-rebuilt-taskcompendium-20261111"
RELEASE_REVISION = "1be6be13a89ab3"


def parent_context():
    """The context the source pipeline supplies, from the maintained fixture builder."""
    recipe = next(
        source.config
        for source in nl2bash.sources()
        if source.info.id == "TaskTrove:DCAgent2__nl2bash-tasks-cleaned-oracle-v2"
    )
    return fixture_context(recipe)


def envelope_row(record: dict) -> RawRow:
    return RawRow(
        record["path"],
        Source(dataset=RELEASE_REPO, revision=RELEASE_REVISION, row=record["path"], importer_revision="repair"),
        record,
    )


@pytest.fixture(scope="module")
def pin_rows():
    path = hf_hub_download(
        repo_id=RELEASE_REPO,
        repo_type="dataset",
        filename="tasks.parquet",
        revision=RELEASE_REVISION,
    )
    return pq.read_table(path).to_pylist()


@pytest.fixture(scope="module")
def first_row(pin_rows):
    return envelope_row(pin_rows[0])


@pytest.fixture(scope="module")
def defect_row(pin_rows):
    return next(envelope_row(row) for row in pin_rows if row["path"] == "task_138")


def test_binding_declares_the_reviewed_defect_census():
    assert (
        load_converter("experiments.post_training.task_curation.datasets.tasktrove.nl2bash_rebuilt_repair").convert
        is INGEST_CONVERTER.convert
    )
    assert INGEST_CONVERTER.expected_rejections == {"source_defect:reviewed_defect": 4}


@pytest.mark.data_integration
def test_convert_retains_a_reviewed_defect_as_a_typed_rejection(defect_row):
    result = convert(defect_row, parent_context())
    assert isinstance(result, ImportRejection)
    assert result.kind.value == "source_defect"
    assert result.reason == "reviewed_defect"
    assert "demo/dirB" in result.detail


@pytest.mark.data_integration
def test_convert_unwraps_the_envelope_and_rebinds_the_grader(first_row):
    result = convert(first_row, parent_context())
    assert not isinstance(result, ImportRejection)
    task = result.task
    assert task.id == first_row.id and task.source == first_row.source
    assert isinstance(task.grader, VerifyitGrader)
    envelope = json.loads(first_row.data["lowered_task_spec"])
    published_lock = envelope["task"]["grader"]["environment"]["packages_lock"]
    assert published_lock is not None
    assert task.grader.environment.packages_lock != published_lock
    fields = {change.field for change in result.changes}
    assert fields == {"source", "grader.environment"}


@pytest.mark.data_integration
def test_oracle_population_runs_the_solve_script_golden_control(first_row):
    result = convert(first_row, parent_context())
    assert not isinstance(result, ImportRejection)
    oracle_paths = {resource.path for resource in result.task.resources.oracle}
    assert "solution/solve.sh" in oracle_paths
    golden = INGEST_CONVERTER.controls.golden(result.task)
    assert golden is not None and golden.command == "bash /solution/solve.sh"


def test_convert_rejects_an_unparsable_envelope():
    row = RawRow(
        "broken",
        Source(dataset=RELEASE_REPO, revision=RELEASE_REVISION, row="broken", importer_revision="repair"),
        {"path": "broken", "lowered_task_spec": "not-a-json-envelope"},
    )
    with pytest.raises(ValueError, match="no parsable TaskSpec"):
        convert(row, parent_context())
