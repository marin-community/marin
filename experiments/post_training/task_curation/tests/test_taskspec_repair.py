# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The taskspec requalification keeps release contracts and refuses changed rows."""

import hashlib

import pytest
from taskcompendium.convert.tasks import workspace_task
from taskcompendium.models import (
    CommandSemantics,
    EnvironmentRequirements,
    NoGrader,
    Source,
    TaskSpec,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFiles, SourceFormat
from taskcompendium.pipeline.models import (
    ImportRejection,
    RawRow,
    SourceRecipe,
)
from verifyit.spec import ScriptSpec

from experiments.post_training.task_curation.datasets.tasktrove.taskspec_repair import INGEST_CONVERTER, convert
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter

RELEASE_REPO = "open-athena/dcagent__exp_rle_adversarial-v6-36115e18-taskspec-20261124g"
RELEASE_REVISION = "b7030315a2b8bdcc1f25937ef50d3e44803619db"
SOURCE_ID = "TaskTrove:DCAgent__exp_rle_adversarial-v6"

ENVIRONMENT = EnvironmentRequirements(
    command_semantics=CommandSemantics.LINUX_PROCESS,
    docker_image="fixture/task-image@sha256:" + "0" * 64,
)


def release_recipe(version: str = "0" * 40) -> SourceRecipe:
    return SourceRecipe(
        name=SOURCE_ID,
        version=version,
        source=SourceFiles(RELEASE_REPO, RELEASE_REVISION, ("tasks.parquet",), SourceFormat.PARQUET),
        convert=INGEST_CONVERTER.convert,
        rubric=None,
        controls=None,
        intended_use=None,
        grader_environment=None,
    )


def release_row(index: int, task: TaskSpec, recipe: SourceRecipe) -> RawRow:
    locator = f"tasks.parquet:{index}"
    source = Source(dataset=RELEASE_REPO, revision=RELEASE_REVISION, row=locator, importer_revision=recipe.version)
    serialized = task.model_dump_json()
    return RawRow(
        f"{recipe.name}-{hashlib.sha256(source.model_dump_json().encode()).hexdigest()}",
        source,
        {
            "path": locator,
            "task_spec": serialized,
            "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        },
    )


def harbor_row(task_id: str) -> TaskSpec:
    """A converted harbor-cohort row: the executable package grader over a build image."""
    row = RawRow(task_id, Source(dataset="fixture", revision="0" * 40, row="row-0", importer_revision="v"), {})
    return workspace_task(
        row,
        instruction="Restore the module the tests import.",
        spec=ScriptSpec(path="/tests/run.sh"),
        environment=ENVIRONMENT,
        grader_environment=ENVIRONMENT,
        output_paths=("/workspace/module.py",),
        tags=("harbor",),
    )


def test_requalification_keeps_contracts_and_records_the_identity_change():
    binding = load_converter("experiments.post_training.task_curation.datasets.tasktrove.taskspec_repair")
    assert binding.convert is INGEST_CONVERTER.convert
    recipe = release_recipe()
    original = harbor_row("task-trove-fixture-0001")
    row = release_row(0, original, recipe)
    result = convert(row, ConversionContext(inputs={}, grader_environment=None))
    assert not isinstance(result, ImportRejection)
    repaired = result.task
    assert repaired.id == row.id
    assert repaired.source == row.source
    before, after = original.model_dump(mode="json"), repaired.model_dump(mode="json")
    del before["id"], before["source"]
    del after["id"], after["source"]
    assert before == after
    assert {change.field for change in result.changes} == {"id", "source"}


def test_requalification_refuses_a_row_that_differs_from_its_recorded_hash():
    recipe = release_recipe()
    task = harbor_row("task-trove-fixture-0002")
    row = release_row(3, task, recipe)
    tampered = RawRow(
        row.id,
        row.source,
        {**row.data, "task_spec": task.model_copy(update={"tags": ("tampered",)}).model_dump_json()},
    )
    with pytest.raises(ValueError, match="differs from its recorded content hash"):
        convert(tampered, ConversionContext(inputs={}, grader_environment=None))


def test_requalification_requires_an_executable_grader():
    recipe = release_recipe()
    task = harbor_row("task-trove-fixture-0003")
    ungraded = task.model_copy(update={"grader": NoGrader(reason="fixture", contract={})})
    row = release_row(4, ungraded, recipe)
    with pytest.raises(ValueError, match="requires an executable grader"):
        convert(row, ConversionContext(inputs={}, grader_environment=None))
