# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest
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

from experiments.post_training.task_curation.selection import SELECTION_PREFIX, TRAIN_FILENAME
from experiments.post_training.task_curation.task_edits import (
    TASK_EDITS_PREFIX,
    EditOutcome,
    SourceEdits,
    TaskEdits,
    current_edits,
)
from experiments.post_training.task_curation.tests.test_selection import (
    _write_corpus,
    admitted_source,
    read_tasks,
)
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


def edited(root: str, tasks: list[TaskSpec]) -> tuple[dict[str, TaskSpec], dict[EditOutcome, list[str]]]:
    """Apply the stored edits to a new publication of the source."""
    records = [(task, task.model_dump_json()) for task in tasks]
    edits = SourceEdits.match(current_edits(root, ("math",)), records)
    applied = {task.id: edits.apply(task, raw) for task, raw in records}
    for task_id, record in applied.items():
        if record.outcome is not None:
            edits.outcomes[record.outcome].append(task_id)
    return {task_id: record.task for task_id, record in applied.items()}, dict(edits.outcomes)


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

    tasks, outcomes = edited(root, [task])
    assert outcomes == {EditOutcome.REPLACED: [task.id]}
    assert tasks[task.id] == prompt("Better problem 1?")(answer("15")(task))


@pytest.mark.parametrize(
    "republished, expected, outcome",
    [
        pytest.param(math_task(1, prompt="Problem 1? Box it."), "15", EditOutcome.REPLACED, id="new-prompt-format"),
        pytest.param(math_task(7, revision="r2", prompt="Problem 1?"), "15", EditOutcome.REPLACED, id="row-moved"),
        pytest.param(math_task(1, expected="15"), "15", EditOutcome.ALREADY_FIXED, id="fixed-upstream"),
        pytest.param(math_task(1, expected="20"), "20", EditOutcome.CONFLICT, id="other-answer-upstream"),
        pytest.param(math_task(1, revision="r2", prompt="New?"), "12", EditOutcome.UNMATCHED, id="row-reused"),
    ],
)
def test_a_fix_follows_its_task_into_a_new_import(root, republished, expected, outcome):
    with TaskEdits.open(root) as edits:
        edits.replace("math", math_task(1), answer("15"), reason="the answer is 15")

    tasks, outcomes = edited(root, [republished, math_task(2, revision=republished.source.revision)])
    assert list(outcomes) == [outcome]
    assert tasks[republished.id].grader.parameters["expected"] == expected


def test_a_disable_reports_a_task_that_its_source_changed(root):
    task = math_task(1)
    with TaskEdits.open(root) as edits:
        edits.disable("math", task, reason="wrong answer")
    assert edited(root, [task])[1] == {EditOutcome.DISABLED: [task.id]}
    assert edited(root, [answer("15")(task)])[1] == {EditOutcome.DISABLED_CHANGED_TASK: [task.id]}


def test_lock_applies_edits_and_rebuilds_only_when_its_sources_edits_change(tmp_path, root):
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
    options = {"directory": directory, "artifact_root": str(artifacts), "day": date(2026, 12, 29)}

    def answers(version: str) -> dict[str, str]:
        tasks = read_tasks(artifacts / SELECTION_PREFIX / "fixture" / version / TRAIN_FILENAME)
        return {task.id: task.grader.parameters["expected"] for task in tasks}

    before = lock_task_set("fixture", (str(corpus),), **options)
    assert before.edits is None
    with TaskEdits.open(str(artifacts / TASK_EDITS_PREFIX)) as edits:
        edits.replace("math", published[0], answer("15"), reason="the answer is 15")
        edits.disable("math", published[1], reason="ambiguous")
        fixed = lock_task_set("fixture", (), **options)
        assert answers(fixed.version) == {published[0].id: "15", published[2].id: "12"}
        assert len(answers(before.version)) == 3

        edits.disable("another-source", published[2], reason="not read by this set")
        assert lock_task_set("fixture", (), **options) == fixed

        edits.disable("math", published[0], reason="the fix is wrong")
        assert answers(lock_task_set("fixture", (), **options).version) == {published[2].id: "12"}
        for task in published[:2]:
            edits.withdraw("math", task, reason="the source is correct")
    withdrawn = lock_task_set("fixture", (), **options)
    assert withdrawn.edits is None
    assert withdrawn.content_sha256 == before.content_sha256
