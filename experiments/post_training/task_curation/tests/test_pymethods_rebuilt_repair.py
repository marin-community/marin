# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The pymethods2test rebuilt repair converts the published envelopes on the campaign's controls."""

import json

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.models import VerifyitGrader
from taskcompendium.pipeline.models import ImportRejection, RawRow, Source

from experiments.post_training.task_curation.datasets.tasktrove import python_tests
from experiments.post_training.task_curation.datasets.tasktrove.pymethods_rebuilt_repair import (
    INGEST_CONVERTER,
    convert,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter
from experiments.post_training.task_curation.tests.conversion import fixture_context

RELEASE_REPO = "open-athena/tasktrove-pymethods2test-v1-taskcompendium-20261112"
RELEASE_REVISION = "f6a20442763e"


def parent_context():
    """The context the source pipeline supplies, from the maintained fixture builder."""
    recipe = next(
        source.config
        for source in python_tests.sources()
        if source.info.id == "TaskTrove:DCAgent__exp_rpt_pymethods2test-v3"
    )
    return fixture_context(recipe)


def envelope_row(record: dict) -> RawRow:
    return RawRow(
        record["path"],
        Source(dataset=RELEASE_REPO, revision=RELEASE_REVISION, row=record["path"], importer_revision="repair"),
        record,
    )


@pytest.fixture(scope="module")
def first_row():
    path = hf_hub_download(
        repo_id=RELEASE_REPO,
        repo_type="dataset",
        filename="tasks.parquet",
        revision=RELEASE_REVISION,
    )
    return envelope_row(pq.read_table(path).slice(0, 1).to_pylist()[0])


def test_binding_declares_the_campaign_controls():
    assert (
        load_converter("experiments.post_training.task_curation.datasets.tasktrove.pymethods_rebuilt_repair").convert
        is INGEST_CONVERTER.convert
    )


@pytest.mark.data_integration
def test_convert_unwraps_the_envelope_and_rebinds_the_grader(first_row):
    result = convert(first_row, parent_context())
    assert not isinstance(result, ImportRejection)
    task = result.task
    assert task.id == first_row.id and task.source == first_row.source
    assert isinstance(task.grader, VerifyitGrader)
    # The published envelope's frozen recorded package lock rebinds to the
    # pipeline's built grader environment.
    envelope = json.loads(first_row.data["lowered_task_spec"])
    published_lock = envelope["task"]["grader"]["environment"]["packages_lock"]
    assert published_lock is not None
    assert task.grader.environment.packages_lock != published_lock
    fields = {change.field for change in result.changes}
    # The published row id already equals the derived row id, so the identity
    # retarget records only the source change beside the grader rebind.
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
