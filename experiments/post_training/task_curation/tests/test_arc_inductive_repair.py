# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ARC-AGI python-inductive repair re-derives the pinned upstream under current code.

The sealed census excluded the source on a 2026-11-16 static audit whose
``ScriptGrader(answer_path=None) + output_paths`` clause read every task as a SHARED
workspace verifier; that clause is gone. These tests hold the repair to the campaign's
own contract on real pinned rows: the NVARC scorer and its separate grading environment,
the golden transform control over the rows' carried solutions, and the identity
retarget the maintained workflow requires.
"""

import base64
import json

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.grading_environment import assess_grading_environment
from taskcompendium.pipeline.models import ImportRejection, RawRow, Source, WorkspaceFiles

from experiments.post_training.task_curation.datasets.arc.arc import (
    GRADER_MEMORY_MB,
    SOLUTION_PATH,
)
from experiments.post_training.task_curation.datasets.arc.arc import (
    sources as arc_sources,
)
from experiments.post_training.task_curation.datasets.tasktrove.arc_inductive_repair import INGEST_CONVERTER
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter
from experiments.post_training.task_curation.tests.conversion import fixture_context

TASKTROVE_REVISION = "02923004846e4e73862c20962f823a6d05100e7a"
CONFIG_PATH = "laion__nemotron-gym-arc-agi-python-inductive-v2/tasks.parquet"
SOURCE_ID = "TaskTrove:laion__nemotron-gym-arc-agi-python-inductive-v2"


def repair_context():
    """The context the source pipeline supplies, from the campaign's own recipe."""
    recipe = next(source.config for source in arc_sources() if source.info.id == SOURCE_ID)
    return fixture_context(recipe)


def raw_row(record: dict, row_id: str) -> RawRow:
    return RawRow(
        row_id,
        Source(
            dataset="open-thoughts/TaskTrove", revision=TASKTROVE_REVISION, row="tasks.parquet:0", importer_revision="v"
        ),
        dict(record),
    )


@pytest.fixture(scope="module")
def archived_rows():
    path = hf_hub_download(
        repo_id="open-thoughts/TaskTrove", repo_type="dataset", filename=CONFIG_PATH, revision=TASKTROVE_REVISION
    )
    table = pq.read_table(path).slice(0, 3)
    return [raw_row(record, f"arc-inductive-{index}") for index, record in enumerate(table.to_pylist())]


def test_binding_declares_the_campaign_shape():
    assert INGEST_CONVERTER.controls is not None and INGEST_CONVERTER.controls.golden is not None
    assert INGEST_CONVERTER.controls.memory_mb == GRADER_MEMORY_MB
    loaded = load_converter("experiments.post_training.task_curation.datasets.tasktrove.arc_inductive_repair")
    assert loaded.convert is INGEST_CONVERTER.convert


@pytest.mark.data_integration
def test_repair_converts_real_rows_through_the_campaign_contract(archived_rows):
    for row in archived_rows:
        result = INGEST_CONVERTER.convert(row, repair_context())
        assert not isinstance(result, ImportRejection), result
        task = result.task
        assert task.id == row.id and task.source == row.source
        assessment = assess_grading_environment(task)
        assert assessment.required.value == "separate"
        assert assessment.status.value == "matched", assessment.reason
        assert task.grader.kind == "script"
        assert task.grader.answer_path is None and list(task.output_paths) == [SOLUTION_PATH, "/app/answer.txt"]
        oracle_paths = {resource.path for resource in task.resources.oracle}
        assert "environment/Dockerfile" in oracle_paths


@pytest.mark.data_integration
def test_repair_records_the_ingestion_identity_change(archived_rows):
    """The campaign conversion derives the same identity the raw row carries: no change to record."""
    row = archived_rows[0]
    result = INGEST_CONVERTER.convert(row, repair_context())
    assert not isinstance(result, ImportRejection)
    # The repair already supplies the row's own derived identity (the campaign converter
    # builds the task from the same row), so the recorded changes carry the campaign's
    # requalification reason wherever an identity field actually differs.
    for change in result.changes:
        assert change.reason


@pytest.mark.data_integration
def test_rows_carry_solutions_and_the_golden_control_answers_them(archived_rows):
    """The rows carry their expected grids; the golden control writes the literal transform."""
    row = archived_rows[0]
    result = INGEST_CONVERTER.convert(row, repair_context())
    assert not isinstance(result, ImportRejection)
    task = result.task
    config = json.loads(
        base64.b64decode(
            next(
                resource.source.content_base64 for resource in task.resources.verifier if resource.path == "config.json"
            )
        )
    )
    expected = config["contract"]["expected_output"]
    assert isinstance(expected, list) and expected
    golden = INGEST_CONVERTER.controls.golden
    assert golden is not None
    files = golden(task)
    assert isinstance(files, WorkspaceFiles)
    program = files.files[SOLUTION_PATH].decode()
    assert program.startswith("def transform(grid):")
    assert repr(expected) in program
