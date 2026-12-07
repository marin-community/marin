# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The backfill repair re-derives the pinned variants through the maintained chain."""

import json

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.pipeline.models import ImportRejection, RawRow, Source
from taskcompendium.pipeline.requirements import LABEL_KEY, REQUIREMENTS_REVISION

from experiments.post_training.task_curation.datasets.tasktrove import python_tests
from experiments.post_training.task_curation.datasets.tasktrove.backfill_pymethods_repair import (
    INGEST_CONVERTER as PYMETHODS_CONVERTER,
)
from experiments.post_training.task_curation.datasets.tasktrove.backfill_unitsyn_repair import (
    INGEST_CONVERTER as UNITSYN_CONVERTER,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter
from experiments.post_training.task_curation.tests.conversion import fixture_context

TASKTROVE_REVISION = "02923004846e4e73862c20962f823a6d05100e7a"
ROW_ID = "pymethods2test-0000"


def parent_context():
    """The context the source pipeline supplies, from the maintained fixture builder."""
    recipe = next(
        source.config
        for source in python_tests.sources()
        if source.info.id == "TaskTrove:DCAgent__exp_rpt_pymethods2test-large-v2"
    )
    return fixture_context(recipe)


def raw_row(data: dict) -> RawRow:
    return RawRow(
        "row-id",
        Source(
            dataset="open-thoughts/TaskTrove", revision=TASKTROVE_REVISION, row="tasks.parquet:0", importer_revision="v"
        ),
        data,
    )


@pytest.fixture
def archived_row():
    path = hf_hub_download(
        repo_id="open-thoughts/TaskTrove",
        repo_type="dataset",
        filename="DCAgent__exp_rpt_pymethods2test-large-v2/tasks.parquet",
        revision=TASKTROVE_REVISION,
    )
    record = pq.read_table(path).slice(0, 1).to_pylist()[0]
    assert record["path"] == ROW_ID
    return raw_row(dict(record))


def test_bindings_declare_the_parent_recipe_shape():
    for binding in (PYMETHODS_CONVERTER, UNITSYN_CONVERTER):
        assert binding.controls is not None and binding.controls.golden is not None
    assert (
        load_converter("experiments.post_training.task_curation.datasets.tasktrove.backfill_pymethods_repair").convert
        is PYMETHODS_CONVERTER.convert
    )


@pytest.mark.data_integration
def test_backfill_declares_requirements_and_records_the_change(archived_row):
    result = PYMETHODS_CONVERTER.convert(archived_row, parent_context())
    assert not isinstance(result, ImportRejection)
    task = result.task
    assert task.id == archived_row.id and task.source == archived_row.source
    capabilities = set(task.environment_requirements.capabilities)
    assert "python" in capabilities
    evidence = json.loads(task.labels[LABEL_KEY])
    assert evidence["policy_revision"] == "harbor-v2-r3" and evidence["revision"] == REQUIREMENTS_REVISION
    fields = {change.field for change in result.changes}
    assert fields == {"environment_requirements", "labels"}
    assert all("harbor-v2-r3" in change.reason for change in result.changes)


@pytest.mark.data_integration
def test_backfill_keeps_the_parent_oracle_contract(archived_row):
    result = PYMETHODS_CONVERTER.convert(archived_row, parent_context())
    assert not isinstance(result, ImportRejection)
    task = result.task
    oracle_paths = {resource.path for resource in task.resources.oracle}
    assert "solution/solve.sh" in oracle_paths
    assert PYMETHODS_CONVERTER.controls.golden(task) is not None
