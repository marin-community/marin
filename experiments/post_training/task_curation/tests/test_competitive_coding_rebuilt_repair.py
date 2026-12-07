# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The competitive-coding rebuilt repair converts the retained release's canonical rows."""

import json

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.models import VerifyitGrader
from taskcompendium.pipeline.models import ImportRejection, RawRow, Source

from experiments.post_training.task_curation.datasets.tasktrove import code
from experiments.post_training.task_curation.datasets.tasktrove.competitive_coding_rebuilt_repair import (
    INGEST_CONVERTER,
    convert,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter
from experiments.post_training.task_curation.tests.conversion import fixture_context

RELEASE_REPO = "open-athena/campaign-release-tasktrove-competitive-coding-rebuilt-v-6ce7836f-retained-20261113-v1"
RELEASE_REVISION = "93e1cc49e06e2efba6fd5cf1cb611596644f7f9d"


def parent_context():
    """The context the source pipeline supplies, from the maintained fixture builder."""
    recipe = next(
        source.config
        for source in code.sources()
        if source.info.id == "TaskTrove:laion__nemotron-gym-competitive-coding-v2"
    )
    return fixture_context(recipe)


def release_row(record: dict) -> RawRow:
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
    return release_row(pq.read_table(path).slice(0, 1).to_pylist()[0])


def test_binding_declares_the_campaign_controls():
    assert (
        load_converter(
            "experiments.post_training.task_curation.datasets.tasktrove.competitive_coding_rebuilt_repair"
        ).convert
        is INGEST_CONVERTER.convert
    )


@pytest.mark.data_integration
def test_convert_verifies_the_hash_and_rebinds_the_grader(first_row):
    result = convert(first_row, parent_context())
    assert not isinstance(result, ImportRejection)
    task = result.task
    assert task.id == first_row.id and task.source == first_row.source
    assert isinstance(task.grader, VerifyitGrader)
    # The retained release's frozen recorded package lock rebinds to the
    # pipeline's built grader environment.
    serialized = json.loads(first_row.data["task_spec"])
    published_lock = serialized["grader"]["environment"]["packages_lock"]
    assert published_lock is not None
    assert task.grader.environment.packages_lock != published_lock
    fields = {change.field for change in result.changes}
    assert fields == {"source", "grader.environment"}


@pytest.mark.data_integration
def test_archived_environment_population_runs_the_no_oracle_control(first_row):
    result = convert(first_row, parent_context())
    assert not isinstance(result, ImportRejection)
    oracle_paths = {resource.path for resource in result.task.resources.oracle}
    assert "solution/solve.sh" not in oracle_paths
    assert INGEST_CONVERTER.controls.golden(result.task) is None


def test_convert_rejects_a_row_that_differs_from_its_recorded_hash():
    row = RawRow(
        "broken",
        Source(dataset=RELEASE_REPO, revision=RELEASE_REVISION, row="broken", importer_revision="repair"),
        {
            "path": "broken",
            "task_spec": json.dumps({"id": "tampered"}),
            "task_sha256": "0" * 64,
        },
    )
    with pytest.raises(ValueError, match="differs from its recorded content hash"):
        convert(row, parent_context())
