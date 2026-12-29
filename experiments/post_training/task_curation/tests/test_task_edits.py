# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pytest
from finestore.rl.strata import read_selection_manifest
from marin.execution.lazy import ArtifactStep, run
from taskcompendium.models import (
    AnswerType,
    Boxed,
    ConversationInput,
    EnvironmentRequirements,
    Source,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)

from experiments.post_training.task_curation.selection import (
    SELECTION_PREFIX,
    SUMMARY_FILENAME,
    TRAIN_FILENAME,
    edited_training_step,
)
from experiments.post_training.task_curation.task_edits import (
    EditOutcome,
    MatchedEdits,
    TaskEdits,
    current_edits,
    pin_edits,
)
from experiments.post_training.task_curation.tests.test_selection import (
    _write_corpus,
    admitted_source,
    read_tasks,
)
from experiments.post_training.task_sets import training_source_ids
from experiments.post_training.task_sets.lock import lock_task_set


def math_task(row: int, *, expected: str = "12", revision: str = "r1", prompt: str | None = None) -> TaskSpec:
    return TaskSpec(
        id=f"math-{revision}-{row}",
        source=Source(dataset="math", revision=revision, row=str(row), importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt or f"Problem {row}?"),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=Boxed(),
        grader=VerifyitGrader(mode="math", parameters={"expected": expected}),
    )


def answer(value: str):
    def fix(task: TaskSpec) -> TaskSpec:
        grader = task.grader.model_copy(update={"parameters": {**task.grader.parameters, "expected": value}})
        return task.model_copy(update={"grader": grader})

    return fix


def prompt(text: str):
    context = ConversationInput(events=(TextMessage(role="user", content=text),))
    return lambda task: task.model_copy(update={"context": context})


def edited(root: str, tasks: list[TaskSpec]) -> tuple[dict[EditOutcome, list[str]], dict[str, TaskSpec]]:
    """Apply the stored edits to a training set that holds these tasks of the source."""
    edits = MatchedEdits.match(current_edits(root, ("math",)), [("math", task) for task in tasks])
    outcomes = {EditOutcome.NOT_IN_SET: list(edits.not_in_set)} if edits.not_in_set else {}
    kept = {}
    for task in tasks:
        if task.id in edits.by_task_id:
            outcome, result = edits.apply(task)
            outcomes.setdefault(outcome, []).append(task.id)
        else:
            result = task
        if result is not None:
            kept[task.id] = result
    return outcomes, kept


@pytest.fixture
def root(tmp_path, monkeypatch) -> str:
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    return str(tmp_path / "edits")


def test_concurrent_fixes_to_one_task_keep_every_field(root):
    task = math_task(1)

    def write(fix) -> None:
        with TaskEdits.open(root) as edits:
            edits.replace("math", task, fix, reason="fix")

    with ThreadPoolExecutor(2) as executor:
        list(executor.map(write, (answer("15"), prompt("Better problem 1?"))))

    outcomes, tasks = edited(root, [task])
    assert outcomes == {EditOutcome.REPLACED: [task.id]}
    assert tasks[task.id] == prompt("Better problem 1?")(answer("15")(task))


@pytest.mark.parametrize(
    "republished, expected, outcome",
    [
        pytest.param(math_task(1, prompt="Problem 1? Box it."), "15", EditOutcome.REPLACED, id="new-prompt-format"),
        pytest.param(math_task(7, revision="r2", prompt="Problem 1?"), "15", EditOutcome.REPLACED, id="row-moved"),
        pytest.param(math_task(1, expected="15"), "15", EditOutcome.ALREADY_FIXED, id="fixed-upstream"),
        pytest.param(math_task(1, expected="20"), None, EditOutcome.CONFLICT, id="other-answer-upstream"),
        pytest.param(math_task(1, revision="r2", prompt="New?"), "12", EditOutcome.NOT_IN_SET, id="row-reused"),
    ],
)
def test_a_fix_follows_its_task_into_a_new_import(root, republished, expected, outcome):
    with TaskEdits.open(root) as edits:
        edits.replace("math", math_task(1), answer("15"), reason="the answer is 15")

    outcomes, tasks = edited(root, [republished, math_task(2, revision=republished.source.revision)])
    assert list(outcomes) == [outcome]
    task = tasks.get(republished.id)
    assert (task.grader.parameters["expected"] if task is not None else None) == expected


def test_a_disable_reports_a_task_that_its_source_changed(root):
    task = math_task(1)
    with TaskEdits.open(root) as edits:
        edits.disable("math", task, reason="wrong answer")
    assert edited(root, [task]) == ({EditOutcome.DISABLED: [task.id]}, {})
    assert edited(root, [answer("15")(task)]) == ({EditOutcome.DISABLED_CHANGED_TASK: [task.id]}, {})


def test_edited_training_replaces_and_leaves_out_tasks_of_a_locked_set(tmp_path, root):
    directory = tmp_path / "definitions"
    directory.mkdir()
    definition = {
        "kind": "selection",
        "sources": {"math": "math_tir"},
        "family_limits": {"math_tir": 3},
        "heldout": [],
        "validation_per_family": 1,
        "seed": 0,
    }
    (directory / "fixture.json").write_text(json.dumps(definition))
    published = [math_task(row) for row in range(3)]
    admitted_source(tmp_path / "math", published)
    corpus = tmp_path / "corpus.json"
    _write_corpus({"math": str(tmp_path / "math")}, [], str(tmp_path / "report.json"), "admitted")
    artifacts = tmp_path / "artifacts"
    lock = lock_task_set(
        "fixture", (str(corpus),), directory=directory, artifact_root=str(artifacts), day=date(2026, 12, 29)
    )
    panel = artifacts / SELECTION_PREFIX / "fixture" / lock.version
    locked = ArtifactStep.adopt(f"{SELECTION_PREFIX}/fixture", lock.version, str(panel), read_only=True)
    source_ids = training_source_ids("fixture", json.loads((panel / SUMMARY_FILENAME).read_text())["recipe"], directory)

    def step() -> ArtifactStep:
        pin = pin_edits(root, source_ids.values())
        assert pin is not None
        return edited_training_step(locked, source_ids, pin)

    with TaskEdits.open(root) as edits:
        edits.replace("math", published[0], answer("15"), reason="the answer is 15")
        edits.disable("math", published[1], reason="ambiguous")
        first = step()
        edits.disable("another-source", published[2], reason="not a source of this set")
        assert (step().name, step().fingerprint()) == (first.name, first.fingerprint())
        edits.disable("math", published[0], reason="the fix is wrong")
        assert step().name != first.name

    # The first step still reads the edits that it was pinned to.
    (built,) = run(first)
    tasks = read_tasks(Path(built.path) / TRAIN_FILENAME)
    assert {task.id: task.grader.parameters["expected"] for task in tasks} == {
        published[0].id: "15",
        published[2].id: "12",
    }
    manifest = read_selection_manifest(built.path)
    assert manifest is not None and manifest.tasks.keys() == {published[0].id, published[2].id}
    summary = json.loads((Path(built.path) / SUMMARY_FILENAME).read_text())
    assert (summary["training_rows"], summary["training_family_counts"]) == (2, {"math_tir": 2})
    assert summary["task_edits"]["outcomes"] == {"replaced": [published[0].id], "disabled": [published[1].id]}
    assert len(read_tasks(panel / TRAIN_FILENAME)) == 3


def test_releases_locked_by_uri_get_the_source_id_of_the_definition(tmp_path):
    release = {"uri": "hf://datasets/owner/release@1/tasks.parquet", "source_id": "owner:release"}
    (tmp_path / "fixture.json").write_text(json.dumps({"released": [release]}))
    unnamed = {"uri": "hf://datasets/owner/other@1/tasks.parquet"}
    recipe = {"sources": {"math": "math_tir"}, "released": [{"uri": release["uri"]}, unnamed]}
    assert training_source_ids("fixture", recipe, tmp_path) == {"math": "math", release["uri"]: "owner:release"}
