# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The oracle-bearing taskspec requalification binds the task's own solve.sh oracle."""

import base64

from taskcompendium.models import InlineFile, TaskResource
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection

from experiments.post_training.task_curation.datasets.tasktrove.taskspec_oracle_repair import (
    INGEST_CONVERTER as ORACLE_BINDING,
)
from experiments.post_training.task_curation.datasets.tasktrove.taskspec_repair import (
    INGEST_CONVERTER as NO_ORACLE_BINDING,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter
from experiments.post_training.task_curation.tests.test_taskspec_repair import (
    harbor_row,
    release_recipe,
    release_row,
)


def oracle_harbor_row(task_id: str):
    """The harbor fixture carrying the task's own solution/solve.sh oracle resource."""
    task = harbor_row(task_id)
    solve = TaskResource(
        path="solution/solve.sh",
        source=InlineFile(content_base64=base64.b64encode(b"#!/bin/sh\nexit 0\n").decode()),
    )
    return task.model_copy(update={"resources": task.resources.model_copy(update={"oracle": (solve,)})})


def test_the_binding_binds_the_tasks_own_solve_script_as_the_golden_control():
    assert ORACLE_BINDING.controls.golden is not None
    task = oracle_harbor_row("task-trove-fixture-1001")
    assert ORACLE_BINDING.controls.golden(task) is not None


def test_the_binding_binds_the_same_sha_verified_conversion_as_the_no_oracle_repair():
    assert ORACLE_BINDING.convert is NO_ORACLE_BINDING.convert
    assert ORACLE_BINDING.source_format is NO_ORACLE_BINDING.source_format
    assert ORACLE_BINDING.task_format is NO_ORACLE_BINDING.task_format


def test_requalification_of_an_oracle_bearing_row_keeps_contracts_and_records_the_identity_change():
    binding = load_converter("experiments.post_training.task_curation.datasets.tasktrove.taskspec_oracle_repair")
    assert binding.convert is ORACLE_BINDING.convert
    recipe = release_recipe()
    original = oracle_harbor_row("task-trove-fixture-1002")
    row = release_row(0, original, recipe)
    result = binding.convert(row, ConversionContext(inputs={}, grader_environment=None))
    assert not isinstance(result, ImportRejection)
    repaired = result.task
    assert repaired.id == row.id
    assert repaired.source == row.source
    assert repaired.resources.oracle == original.resources.oracle
    before, after = original.model_dump(mode="json"), repaired.model_dump(mode="json")
    del before["id"], before["source"]
    del after["id"], after["source"]
    assert before == after
