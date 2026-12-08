# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Taskforge release rows keep their contract under the row identity, and their recorded answers grade."""

import json

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.convert.answers import numeric_answer_task
from taskcompendium.models import EnvironmentRequirements, ResourceGroups, Source, TaskSpec
from taskcompendium.pipeline.controls import run_controls
from taskcompendium.pipeline.conversion import convert_row
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import CheckStatus, ImportFailureKind, ImportRejection, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.taskforge import NO_ENVIRONMENT, sources

RELEASES = {source.name: source for source in sources()}
LOWERED_RELEASE = "forge-main-20261117"
TASKFORGE_ID = "d01.arithmetic.addition/07"
TASKFORGE_SOURCE = Source(dataset="forge-task-records", revision="0" * 64, row=TASKFORGE_ID, importer_revision="1")


def taskforge_task(*, recorded_answer: bytes | None = None, simulated_shell: bool = False) -> TaskSpec:
    task = numeric_answer_task(
        RawRow(TASKFORGE_ID, TASKFORGE_SOURCE, {}), prompt="What is 3 + 4?", answer="7", tolerance_abs=0, tolerance_rel=0
    )
    assert isinstance(task, TaskSpec)
    update: dict[str, object] = {}
    if recorded_answer is not None:
        update["resources"] = ResourceGroups(oracle=(inline_resource("solution/answer.txt", recorded_answer),))
    if simulated_shell:
        update["environment_requirements"] = EnvironmentRequirements(
            command_semantics=CommandSemantics.SHELL_SIMULATOR, capabilities=("shell",)
        )
    return task.model_copy(update=update)


def release_row(release: str, task: TaskSpec) -> RawRow:
    """The row the pipeline reads from a release, under the identity it derives for that row."""
    serialized = task.model_dump_json()
    if release == LOWERED_RELEASE:
        data = {"path": task.id, "lowered_task_spec": json.dumps({"task": json.loads(serialized), "runtime": {}})}
    else:
        data = {"path": task.id, "task_spec": serialized}
    recipe = RELEASES[release].config
    assert recipe is not None
    source = Source(
        dataset=recipe.source.repo,
        revision=recipe.source.revision,
        row="tasks.parquet:0",
        importer_revision=recipe.version,
    )
    return RawRow(f"{release}-row-0", source, data)


def converted(release: str, task: TaskSpec):
    recipe = RELEASES[release].config
    assert recipe is not None
    return convert_row(release_row(release, task), recipe.convert, ConversionContext({}, None))


@pytest.mark.parametrize("release", sorted(RELEASES))
def test_a_release_row_keeps_the_taskforge_contract_under_the_row_identity(release):
    task = taskforge_task()

    result = converted(release, task)

    assert not isinstance(result, ImportRejection)
    assert result.task.id == f"{release}-row-0"
    assert result.task.model_dump(exclude={"id", "source"}) == task.model_dump(exclude={"id", "source"})
    assert {change.field: change.original for change in result.changes} == {
        "id": TASKFORGE_ID,
        "source": TASKFORGE_SOURCE.model_dump_json(),
    }


@pytest.mark.parametrize("release", sorted(RELEASES))
def test_a_simulated_shell_task_without_an_environment_is_rejected_as_unsupported(release):
    result = converted(release, taskforge_task(simulated_shell=True))

    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (ImportFailureKind.UNSUPPORTED, NO_ENVIRONMENT)


@pytest.mark.parametrize(
    ("recorded_answer", "status"),
    [(b"7", CheckStatus.PASS), (b"8", CheckStatus.FAIL), (None, CheckStatus.PASS)],
)
def test_the_recorded_answer_is_the_golden_control(recorded_answer, status):
    release = "taskforge-kimi-rich-20261207"
    recipe = RELEASES[release].config
    assert recipe is not None and recipe.controls is not None
    result = converted(release, taskforge_task(recorded_answer=recorded_answer))
    assert not isinstance(result, ImportRejection)

    report = run_controls(result.task, controls=recipe.controls, machines=None)

    assert [check.status for check in report.checks] == [status]
