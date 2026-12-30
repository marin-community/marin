# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import click
import pytest
from marin.execution.step_status import STATUS_SUCCESS, get_status_path
from marin.rl.skyrl_records import RESOLVED_LAUNCH_FILENAME
from taskcompendium.models import TaskSpec

from experiments.post_training import rl
from experiments.post_training import rl_compose as recipe
from experiments.post_training.rl_measurements import RUN_INPUTS_FILENAME
from experiments.post_training.rl_presets import StoredResume
from experiments.post_training.rl_tests.fixtures import RL_TEST_MARKS, SELECTION_IDENTITY, FakeIris, cli
from experiments.post_training.snowball_rl import SNOWBALL
from experiments.post_training.task_curation.task_edits import TaskEdits
from experiments.post_training.task_curation.tests.selection_fixtures import math_task

pytestmark = RL_TEST_MARKS
PRESET = SNOWBALL.by_name["train-medium-agentic"]


def disable(task: TaskSpec) -> None:
    with TaskEdits.open(recipe.TASK_EDITS_ROOT) as edits:
        edits.disable("math", task, reason="wrong answer")


def edits_of(experiment: rl.RLExperiment) -> str | None:
    assert experiment.inputs is not None
    return experiment.inputs.task_edits.sha256 if experiment.inputs.task_edits is not None else None


@pytest.fixture
def editable(selection, tmp_path, monkeypatch):
    """A training set with one editable source, and a store without edits."""
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))
    path = Path(selection.path()) / recipe.SUMMARY_FILENAME
    summary = json.loads(path.read_text())
    summary["recipe"]["sources"] = {"math": "agentic"}
    path.write_text(json.dumps(summary))

    def launch(choice: str = rl.TaskEditsChoice.AUTO, **options) -> rl.RLExperiment:
        return rl.build_experiment(PRESET, table=SNOWBALL, tasks=selection, task_edits=choice, **options)

    return launch


def started(experiment: rl.RLExperiment, tmp_path: Path) -> Path:
    (step,) = experiment.runs
    output = Path(step.path(str(tmp_path)))
    output.mkdir(parents=True)
    assert experiment.inputs is not None
    (output / RUN_INPUTS_FILENAME).write_text(experiment.inputs.model_dump_json())
    return output


def test_a_new_run_gets_the_latest_edits_and_an_unfinished_run_keeps_its_edits(editable, tmp_path, capsys):
    unedited = editable()
    assert edits_of(unedited) is None

    disable(math_task(1))
    first = editable()
    assert edits_of(first) is not None
    assert first.runs[0].name != unedited.runs[0].name

    output = started(first, tmp_path)
    disable(math_task(2))
    assert editable().runs[0].name == first.runs[0].name
    assert "keeps the task edits it started with" in capsys.readouterr().err
    latest = editable(rl.TaskEditsChoice.LATEST)
    assert edits_of(latest) not in (None, edits_of(first))
    assert first.inputs is not None and first.inputs.task_edits is not None
    pinned = editable(first.inputs.task_edits.commit_id)
    assert (pinned.runs[0].name, pinned.runs[0].fingerprint()) == (first.runs[0].name, first.runs[0].fingerprint())
    assert editable(rl.TaskEditsChoice.NONE).runs[0].name == unedited.runs[0].name

    unfinished = started(latest, tmp_path)
    with pytest.raises(click.BadParameter, match="have different edits"):
        editable()
    for finished in (output, unfinished):
        status = Path(get_status_path(str(finished)))
        status.parent.mkdir(parents=True, exist_ok=True)
        status.write_text(STATUS_SUCCESS)
    disable(math_task(3))
    assert edits_of(editable()) not in (None, edits_of(first), edits_of(latest))


def test_a_resumed_run_keeps_the_edits_of_its_source(editable, tmp_path):
    disable(math_task(1))
    source = editable()
    output = started(source, tmp_path)
    (output / RESOLVED_LAUNCH_FILENAME).touch()
    Path(get_status_path(str(output))).parent.mkdir(parents=True, exist_ok=True)
    Path(get_status_path(str(output))).write_text(STATUS_SUCCESS)
    disable(math_task(2))
    step = source.runs[0]
    resume = StoredResume(
        artifact_name=step.name, artifact_version=step.version, step=4, checkpoint=str(output / "global_step_4")
    )
    assert edits_of(editable(resume=resume)) == edits_of(source)
    assert edits_of(editable(rl.TaskEditsChoice.LATEST, resume=resume)) != edits_of(source)


def test_a_resume_onto_a_changed_selection_pins_the_same_commit_for_its_sources(editable, selection, tmp_path):
    with TaskEdits.open(recipe.TASK_EDITS_ROOT) as edits:
        edits.disable("code", math_task(9), reason="wrong answer")
    disable(math_task(1))
    source = editable()
    output = started(source, tmp_path)
    (output / RESOLVED_LAUNCH_FILENAME).touch()
    resume = StoredResume(
        artifact_name=source.runs[0].name,
        artifact_version=source.runs[0].version,
        step=4,
        checkpoint=str(output / "global_step_4"),
    )
    path = Path(selection.path()) / recipe.SUMMARY_FILENAME
    summary = json.loads(path.read_text())
    summary["recipe"]["sources"]["code"] = "agentic"
    path.write_text(json.dumps(summary))

    assert source.inputs is not None and source.inputs.task_edits is not None
    launched = editable(resume=resume)
    # The coordinator receives only the commit, and must build the run that the launcher named.
    coordinator = editable(source.inputs.task_edits.commit_id, resume=resume)
    assert launched.runs[0].name == coordinator.runs[0].name


def test_gated_presets_train_on_the_locked_tasks(editable, selection):
    disable(math_task(1))
    gated = SNOWBALL.by_name["data-short"]
    build = {"table": SNOWBALL, "tasks": selection}
    assert edits_of(rl.build_experiment(gated, task_edits=rl.TaskEditsChoice.AUTO, **build)) is None
    with pytest.raises(click.BadParameter, match="locked tasks"):
        rl.build_experiment(gated, task_edits=rl.TaskEditsChoice.LATEST, **build)


def test_the_coordinator_trains_on_the_edits_of_its_submission(editable, monkeypatch):
    for name in ("DAYTONA_RL_API_KEY", "DAYTONA_EVAL_API_KEY"):
        monkeypatch.setenv(name, "test-only-mocked-submission")
    monkeypatch.setattr(rl, "_base_preset", lambda *_: (None, None))
    monkeypatch.setattr(rl, "_follow_detached", lambda *_: "/tmp/fixture-publication.log")
    disable(math_task(1))
    submitted = editable()
    iris = FakeIris(monkeypatch, name="coordinator")
    # An edit that arrives while the submission runs does not reach the coordinator.
    iris.on_submit = lambda *_: disable(math_task(2))
    module = "experiments.post_training.snowball_rl"
    result = cli(SNOWBALL, PRESET.name, "--tasks", SELECTION_IDENTITY, "--run", entry_module=module)
    assert result.exit_code == 0, (result.output, result.exception)
    (request,) = iris.requests
    option, commit = request["entrypoint"].command[-2:]
    assert option == "--task-edits"
    assert editable(commit).runs[0].fingerprint() == submitted.runs[0].fingerprint()
    assert editable().runs[0].fingerprint() != submitted.runs[0].fingerprint()
