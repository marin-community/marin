# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from click.testing import CliRunner
from finestore.rl.strata import TaskStrata
from marin.execution.lazy import ArtifactStep, materialized_config, run
from marin.experiment.cli import graph_handles
from shellbox.machine import CommandSemantics
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    PlainText,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)

from experiments.post_training import rl as snowball
from experiments.post_training import rl_compose as recipe
from experiments.post_training import snowball_rl as snowball_model
from experiments.post_training.mochi_rl import MOCHI
from experiments.post_training.rl_tests.fixtures import RL_TEST_MARKS, SELECTION_IDENTITY, fake_s3_checkpoint
from experiments.post_training.skyrl_test_support import run_native_test
from experiments.post_training.snowball_sft import OPENTHOUGHTS_32K_4NODE
from experiments.post_training.task_curation.selection import (
    SUMMARY_FILENAME,
    TASK_SCHEMA,
    TASK_SPEC_COLUMN,
    TRAIN_FILENAME,
    VALIDATION_FILENAME,
    TrainingHoldout,
    curriculum_holdout_step,
)

pytestmark = RL_TEST_MARKS


@pytest.mark.parametrize("model", ["mochi", "snowball"])
def test_curriculum_preset_trains_and_validates_on_one_unbuilt_holdout_selection(
    model, tmp_path, monkeypatch, selection, mochi_sft_presets
):
    prefix = "s3://marin-test/curriculum"
    monkeypatch.setenv("MARIN_PREFIX", prefix)
    fake_s3_checkpoint(monkeypatch, prefix, tmp_path / "cloud")
    monkeypatch.setattr(snowball, "read_skyrl_attempt", lambda _path: None)
    monkeypatch.setattr(recipe, "artifact_prefix", lambda _cluster: prefix)
    table = MOCHI if model == "mochi" else snowball_model.SNOWBALL
    sft = mochi_sft_presets["periodic"] if model == "mochi" else OPENTHOUGHTS_32K_4NODE
    plans = []
    monkeypatch.setattr("marin.experiment.cli._print_plan", plans.extend)
    arguments = [
        "--preset",
        "train-long-agentic-curriculum",
        "--tasks",
        SELECTION_IDENTITY,
        "--sft",
        sft.name,
        "--version",
        "2026.12.01.1",
        "--plan",
    ]
    command = snowball.command(table, argv=tuple(arguments), sft_presets=lambda: (sft,))
    result = CliRunner().invoke(command, arguments)
    assert result.exit_code == 0, (result.output, result.exception)
    run_step = plans[0]
    launch = yaml.safe_load(materialized_config(run_step, str(tmp_path)).launch_config_yaml)
    # Training and validation read the two halves of one derived selection.
    assert (
        launch["inputs"]["train_data"][0]["uri"].rsplit("/", 1)[0]
        == launch["inputs"]["validation_data"][0]["uri"].rsplit("/", 1)[0]
    )
    assert any("-holdout-" in step.name for step in graph_handles([run_step]))
    callbacks = {item["type"]: item for item in launch["skyrl"]["trainer"]["callbacks"]}
    preset = table.by_name["train-long-agentic-curriculum"]
    assert callbacks["best_checkpoint"]["selection_window"] == preset.best_window > 1
    assert callbacks["best_checkpoint"]["selection_interval"] == callbacks["evaluation"]["eval_steps"]


def _task_row(index: int, tags: dict) -> dict:
    identifier = f"task-{index}"
    task = TaskSpec(
        id=identifier,
        source=Source(dataset="fixture", revision="1", row=identifier, importer_revision="1"),
        # Each prompt belongs to two tasks, so holding one out must also drop its twin from training.
        context=ConversationInput(events=(TextMessage(role="user", content=f"Solve {index % 310}."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("python", "/grade.py"),
            placement=GraderMachine(
                environment=EnvironmentRequirements(
                    command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="numpy==2.3.5\n"
                )
            ),
        ),
    )
    # Omit a defaulted field, as rows written under an older TaskSpec schema do: the stored JSON differs from a re-dump.
    stored = task.model_dump(mode="json")
    del stored["reasoning_markup"]
    return {TASK_SPEC_COLUMN: json.dumps(stored), **tags}


def _write_selection(root: Path, rows: list[dict]) -> ArtifactStep:
    root.mkdir()
    pq.write_table(pa.Table.from_pylist(rows, schema=TASK_SCHEMA), root / TRAIN_FILENAME)
    (root / SUMMARY_FILENAME).write_text(
        json.dumps(
            {
                "recipe": {"sources": {}, "heldout": []},
                "selection_strata": {"name": "curriculum", "version": "2026.11.25"},
            }
        )
    )
    return ArtifactStep.adopt(f"tests/{root.name}", "2026.11.25", str(root))


def test_curriculum_holdout_is_seeded_disjoint_and_records_its_population(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "outputs"))
    tags = TaskStrata(family="nonagentic", source="fixture", aai_category="general").model_dump()
    rows = [_task_row(index, tags) for index in range(620)]
    source = _write_selection(tmp_path / "curriculum", rows)

    def ids(values):
        return {json.loads(row[TASK_SPEC_COLUMN])["id"] for row in values}

    def prompts(values):
        return {json.loads(row[TASK_SPEC_COLUMN])["context"]["events"][-1]["content"] for row in values}

    held_out = []
    for seed in (17, 18):
        step = curriculum_holdout_step(source, TrainingHoldout(count=200, seed=seed))
        run(step)
        directory = Path(step.path())
        train = pq.read_table(directory / TRAIN_FILENAME).to_pylist()
        validation = pq.read_table(directory / VALIDATION_FILENAME).to_pylist()
        assert len(validation) == 200
        assert prompts(train).isdisjoint(prompts(validation))
        dropped = [row for row in rows if json.loads(row[TASK_SPEC_COLUMN])["id"] not in ids(train) | ids(validation)]
        assert dropped and prompts(dropped) <= prompts(validation)
        assert len(train) == 620 - 200 - len(dropped)
        summary = json.loads((directory / SUMMARY_FILENAME).read_text())
        assert summary["training_holdout"]["count"] == 200
        assert summary["training_holdout"]["seed"] == seed
        assert summary["training_holdout"]["population"] == 620
        assert set(summary["validation_task_ids"]) == ids(validation)
        held_out.append(ids(validation))
    assert held_out[0] != held_out[1]
    reversed_source = _write_selection(tmp_path / "reversed", list(reversed(rows)))
    repeated = curriculum_holdout_step(reversed_source, TrainingHoldout(count=200, seed=17))
    run(repeated)
    assert ids(pq.read_table(Path(repeated.path()) / VALIDATION_FILENAME).to_pylist()) == held_out[0]


def test_best_checkpoint_uses_three_evaluation_mean_and_restores_window(tmp_path):
    result = run_native_test("cloud.iris.tests.native_best_checkpoint_window", [str(tmp_path)])
    assert result["windows"][:2] == [None, None]
    assert result["windows"][2:6] == pytest.approx([0.4, 1.1 / 3, 0.6, 1.7 / 3])
    # The skipped evaluation at step 21 empties the window: 0.8, 0.1 and 1.0 would otherwise beat 0.6 at step 24.
    assert result["windows"][6:8] == [None, None]
    assert result["windows"][8] == pytest.approx(1.0)
    assert result["saved"] == [9, 15, 30]
    assert result["selected"]["step"] == 30
    assert result["export"] == result["selected"]
