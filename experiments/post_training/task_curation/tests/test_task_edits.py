# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
from finestore.rl.strata import read_selection_manifest
from marin.execution.lazy import ArtifactStep, run
from taskcompendium.models import (
    ConversationInput,
    TaskSpec,
    TextMessage,
)

from experiments.post_training.task_curation import task_edits
from experiments.post_training.task_curation.driver import _write_corpus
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
    pin_edits,
    stored_edits,
)
from experiments.post_training.task_curation.tests.selection_fixtures import admitted_source, math_task, read_tasks
from experiments.post_training.task_sets import training_source_ids
from experiments.post_training.task_sets.lock import lock_task_set


def answer(value: str):
    def fix(task: TaskSpec) -> TaskSpec:
        grader = task.grader.model_copy(update={"parameters": {**task.grader.parameters, "expected": value}})
        return task.model_copy(update={"grader": grader})

    return fix


def prompt(text: str):
    context = ConversationInput(events=(TextMessage(role="user", content=text),))
    return lambda task: task.model_copy(update={"context": context})


def matched(root: str, *tasks: TaskSpec) -> MatchedEdits:
    return MatchedEdits.match(stored_edits(root, ("math",)), [("math", task) for task in tasks])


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

    fixed = prompt("Better problem 1?")(answer("15")(task))
    assert matched(root, task).apply(task) == (EditOutcome.REPLACED, fixed)


@pytest.mark.parametrize(
    "republished, expected, outcome",
    [
        pytest.param(math_task(1, prompt="Problem 1? Box it."), "15", EditOutcome.REPLACED, id="new-prompt-format"),
        pytest.param(math_task(7, revision="r2", prompt="Problem 1?"), "15", EditOutcome.REPLACED, id="row-moved"),
        pytest.param(math_task(1, expected="15"), "15", EditOutcome.ALREADY_FIXED, id="fixed-upstream"),
        pytest.param(math_task(1, expected="20"), None, EditOutcome.CONFLICT, id="other-answer-upstream"),
    ],
)
def test_a_fix_follows_its_task_into_a_new_import(root, republished, expected, outcome):
    with TaskEdits.open(root) as edits:
        edits.replace("math", math_task(1), answer("15"), reason="the answer is 15")

    edits = matched(root, republished, math_task(2, revision=republished.source.revision))
    assert (list(edits.by_task_id), edits.not_in_set) == ([republished.id], ())
    actual, task = edits.apply(republished)
    assert (actual, task.grader.parameters["expected"] if task is not None else None) == (outcome, expected)


def test_a_fix_does_not_apply_to_another_task_that_takes_its_row(root):
    with TaskEdits.open(root) as edits:
        edits.replace("math", math_task(1), answer("15"), reason="the answer is 15")
    assert matched(root, math_task(1, revision="r2", prompt="New?")) == MatchedEdits({}, (math_task(1).id,))


def test_the_latest_edit_of_a_task_wins_across_source_revisions(root):
    old, current, republished = (math_task(1, revision=revision, prompt="Same?") for revision in ("r1", "r2", "r3"))
    with TaskEdits.open(root) as edits:
        edits.replace("math", old, answer("15"), reason="the answer is 15")
        # A second fix keeps the fields of the fix that it inherits.
        edits.replace("math", current, prompt("Better?"), reason="clearer text")
        assert matched(root, republished).apply(republished) == (
            EditOutcome.REPLACED,
            prompt("Better?")(answer("15")(republished)),
        )
        edits.disable("math", current, reason="still wrong")
        for task in (old, current, republished):
            assert matched(root, task).apply(task) == (EditOutcome.DISABLED, None)
        edits.withdraw("math", current, reason="the source is right")
    for task in (old, current, republished):
        assert matched(root, task).by_task_id == {}


def test_the_latest_commit_wins_when_an_earlier_writer_has_a_fast_clock(root, monkeypatch):
    class FastClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(hours=1)

    old, current = math_task(1, prompt="Same?"), math_task(1, revision="r2", prompt="Same?")
    with TaskEdits.open(root) as edits:
        with monkeypatch.context() as patch:
            patch.setattr(task_edits, "datetime", FastClock)
            edits.replace("math", old, answer("15"), reason="the answer is 15")
        edits.disable("math", current, reason="still wrong")
    assert matched(root, current).apply(current) == (EditOutcome.DISABLED, None)


def test_an_edit_does_not_apply_to_another_row_of_its_revision(root):
    task, twin = math_task(1, prompt="Same?"), math_task(2, prompt="Same?")
    with TaskEdits.open(root) as edits:
        edits.disable("math", task, reason="wrong answer")
    assert matched(root, twin) == MatchedEdits({}, (task.id,))


def test_a_disable_reports_a_task_that_its_source_changed(root):
    task = math_task(1)
    with TaskEdits.open(root) as edits:
        edits.disable("math", task, reason="wrong answer")
    changed = answer("15")(task)
    assert matched(root, task).apply(task) == (EditOutcome.DISABLED, None)
    assert matched(root, changed).apply(changed) == (EditOutcome.DISABLED_CHANGED_TASK, None)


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
