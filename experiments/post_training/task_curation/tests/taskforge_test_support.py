# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Small Taskforge release rows and matching authored workpieces for curation tests."""

import json

from taskcompendium.convert.answers import numeric_answer_task
from taskcompendium.grading_result import Outcome
from taskcompendium.models import ResourceGroups, Source, TaskSpec
from taskcompendium.pipeline.models import RawRow
from taskcompendium.runtime.resources import inline_resource
from taskforge.model.controls import CONTROLS, Candidate, Control, ControlKind, RewardBand

from experiments.post_training.task_curation.datasets.taskforge import sources
from lib.taskcompendium.tests.pipeline_stages import script_graded

RELEASES = {source.name: source for source in sources()}
LOWERED_RELEASE = "forge-main-20261117"
CANONICAL_RELEASE = "taskforge-kimi-rich-20261207"
TASKFORGE_ID = "d01.arithmetic.addition/07"
TASKFORGE_SOURCE = Source(dataset="forge-task-records", revision="0" * 64, row=TASKFORGE_ID, importer_revision="1")


def numeric_task(**solution: bytes) -> TaskSpec:
    """A verifyit-graded reply task whose answer is 7, with ``solution/`` files named by their stem."""
    task = numeric_answer_task(
        RawRow(TASKFORGE_ID, TASKFORGE_SOURCE, {}), prompt="What is 3 + 4?", answer="7", tolerance_abs=0, tolerance_rel=0
    )
    assert isinstance(task, TaskSpec)
    files = {"solve": "solution/solve.sh", "answer": "solution/answer.txt"}
    oracle = tuple(inline_resource(files[name], content) for name, content in solution.items())
    return task.model_copy(update={"resources": ResourceGroups(oracle=oracle)})


def reply_task(**solution: bytes) -> TaskSpec:
    """A reply graded in the grader image by comparing the staged /app/answer.txt with 7."""
    return script_graded(numeric_task(**solution), b'test "$(cat answer.txt)" = 7\n')


def release_row(release: str, task: TaskSpec, runtime: dict | None = None) -> RawRow:
    """The row the pipeline reads from a release, under the identity it derives for that row."""
    serialized = task.model_dump_json()
    if release == LOWERED_RELEASE:
        envelope = {"task": json.loads(serialized), "runtime": runtime or {}}
        data = {"path": task.id, "lowered_task_spec": json.dumps(envelope)}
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


def authored_workpiece():
    controls = (
        Control(Candidate("7"), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),
        Control(Candidate("8"), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
    )
    workpiece = {"terminal": "accepted", "submission": {"controls": CONTROLS.dump_python(controls, mode="json")}}
    return controls, workpiece
