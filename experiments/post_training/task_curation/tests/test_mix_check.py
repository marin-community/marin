# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner
from finestore.rl.strata import TaskStrata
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

from experiments.post_training.task_curation.mix_check import cli
from experiments.post_training.task_curation.mix_report import CHECKS_FILENAME, TABLES_FILENAME, read_selection
from experiments.post_training.task_curation.mix_simulation import (
    PolicyKind,
    SamplingPolicy,
    horizon_counts,
    simulate,
)
from experiments.post_training.task_curation.selection import TASK_SCHEMA, TASK_SPEC_COLUMN

# The replay tests first sync the SkyRL CPU runtime, which takes minutes on a cold uv cache.
REPLAY_TIMEOUT = 600
LONG_PREFIX = "Read the following carefully and answer with a single integer in the requested format. "


def task(identifier: str, prompt: str, *, tags: tuple[str, ...] = ()) -> TaskSpec:
    return TaskSpec(
        id=identifier,
        source=Source(dataset="fixture", revision="1", row=identifier, importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("python", "/tests/grade.py"),
            placement=GraderMachine(
                environment=EnvironmentRequirements(
                    command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="numpy==2.3.5\n"
                )
            ),
        ),
        tags=tags,
    )


def write_selection(directory: Path, tasks: list[tuple[str, TaskSpec]]) -> Path:
    directory.mkdir(parents=True)
    rows = [
        {
            TASK_SPEC_COLUMN: spec.model_dump_json(),
            **TaskStrata(family=family, source=f"hf://{family}/tasks.parquet").model_dump(),
        }
        for family, spec in tasks
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=TASK_SCHEMA), directory / "train.parquet")
    return directory


def arithmetic_selection(directory: Path) -> Path:
    """Six templated alpha tasks, one an exact copy, and ten distinct agentic beta tasks."""
    alpha = [task(f"alpha-{index}", f"{LONG_PREFIX}What is {index} plus {index + 1}?") for index in range(5)]
    beta = [
        task(f"beta-{index}", f"{LONG_PREFIX}Name prime number {word}.", tags=("agentic",))
        for index, word in enumerate(("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"))
    ]
    return write_selection(
        directory, [*(("alpha", spec) for spec in [*alpha, alpha[0]]), *(("beta", spec) for spec in beta)]
    )


def tables(directory: Path) -> dict[str, pd.DataFrame]:
    payload = json.loads((directory / TABLES_FILENAME).read_text())
    return {name: pd.DataFrame(rows) for name, rows in payload.items()}


def test_report_counts_families_and_flags_copies_templates_and_summary_mismatches(tmp_path):
    selection = arithmetic_selection(tmp_path / "selection")
    (selection / "summary.json").write_text(
        json.dumps(
            {
                "training_rows": 16,
                "training_family_counts": {"alpha": 6, "beta": 9},
                "source_counts": {
                    "hf://alpha/tasks.parquet": {"selected": 6},
                    "hf://beta/tasks.parquet": {"selected": 9},
                },
            }
        )
    )

    result = CliRunner().invoke(cli, ["report", str(selection), "--out", str(tmp_path / "out")])
    rerun = CliRunner().invoke(cli, ["report", str(selection), "--out", str(tmp_path / "out")])

    assert result.exit_code == 0, result.output
    report = tables(tmp_path / "out")
    families = report["by_family"].set_index("family")["tasks"].to_dict()
    assert families == {"alpha": 6, "beta": 10}
    agentic = report["family_x_agentic"].set_index("family")
    assert agentic.loc["beta", "True"] == 10 and agentic.loc["alpha", "False"] == 6
    duplicates = report["duplicates"].set_index("family")
    assert duplicates.loc["alpha", "duplicate_digest"] == 1
    assert duplicates.loc["alpha", "duplicate_template"] == 5
    assert duplicates.loc["alpha", "top_template_share"] == 1.0
    assert duplicates.loc["beta", "duplicate_template"] == 0
    checks = json.loads((tmp_path / "out" / CHECKS_FILENAME).read_text())
    assert checks == [
        {"key": "family:beta", "summary": 9, "read": 10},
        {"key": "source:beta", "summary": 9, "read": 10},
    ]
    assert rerun.exit_code != 0 and "not empty" in rerun.output


def test_difficulty_labels_match_prompts_inside_labelled_prompts_and_skip_ambiguous_labels(tmp_path):
    selection = arithmetic_selection(tmp_path / "selection")
    alpha_two = f"{LONG_PREFIX}What is 2 plus 3?"
    beta_one = f"{LONG_PREFIX}Name prime number one."
    labels = pd.DataFrame(
        {
            "prompt": [
                json.dumps([{"role": "user", "content": f"{alpha_two} Give your answer as plain text."}]),
                json.dumps([{"role": "user", "content": alpha_two}]),
                json.dumps([{"role": "user", "content": f"{beta_one}\n{LONG_PREFIX}Name prime number two."}]),
                json.dumps([{"role": "user", "content": "Something no task asks about at all, long enough to window."}]),
            ],
            "n_passed": [8, 0, 8, 1],
            "n_attempts": [8, 8, 8, 8],
        }
    )
    labels.to_parquet(tmp_path / "labels.parquet")

    result = CliRunner().invoke(
        cli,
        [
            "report",
            str(selection),
            "--out",
            str(tmp_path / "out"),
            "--difficulty-labels",
            str(tmp_path / "labels.parquet"),
        ],
    )

    assert result.exit_code == 0, result.output
    facts = pd.read_parquet(tmp_path / "out" / "tasks.parquet").set_index("task_id")
    assert facts.loc["alpha-2", "pass_rate"] == 0.5
    assert facts.loc["alpha-2", "difficulty"] == "sometimes_solved"
    assert facts.loc["beta-0", "difficulty_origin"] == "none"
    assert (facts["difficulty_origin"] == "labels").sum() == 1
    join = json.loads((tmp_path / "out" / "label_join.json").read_text())
    assert join == {"matched_tasks": 1, "unmatched_labels": 1, "ambiguous_labels": 1}


def test_compare_reads_an_earlier_report_and_reports_bucket_and_membership_changes(tmp_path):
    old_selection = arithmetic_selection(tmp_path / "old")
    old = tmp_path / "old-report"
    assert CliRunner().invoke(cli, ["report", str(old_selection), "--out", str(old)]).exit_code == 0
    (old_selection / "train.parquet").unlink()
    kept = [("alpha", task(f"alpha-{index}", f"{LONG_PREFIX}What is {index} plus {index + 1}?")) for index in range(5)]
    moved = task("beta-0", f"{LONG_PREFIX}Name prime number one.", tags=("agentic",))
    new = write_selection(
        tmp_path / "new", [*kept, ("gamma", task("gamma-0", f"{LONG_PREFIX}Spell cat.")), ("gamma", moved)]
    )

    result = CliRunner().invoke(cli, ["compare", str(old), str(new), "--out", str(tmp_path / "out")])

    assert result.exit_code == 0, result.output
    report = tables(tmp_path / "out")
    family = report["by_family"].set_index("family")
    assert family.loc["beta", "tasks_delta"] == -10
    assert family.loc["gamma", "tasks_delta"] == 2
    membership = report["membership"].set_index("family")
    assert membership.loc["alpha"].to_dict() == {"kept": 5, "removed": 0, "added": 0}
    assert membership.loc["beta"].to_dict() == {"kept": 0, "removed": 10, "added": 0}
    assert membership.loc["gamma", "added"] == 2


def policy(kind: PolicyKind, horizons: tuple[int, ...], **fields) -> SamplingPolicy:
    return SamplingPolicy(
        name=kind.value,
        description="fixture",
        kind=kind,
        batch_size=4,
        seed=7,
        shuffle=True,
        max_staleness_steps=0,
        horizons=horizons,
        samples_per_prompt=8,
        **fields,
    )


@pytest.mark.timeout(REPLAY_TIMEOUT)
def test_family_quota_replay_draws_each_family_pool_once_before_repeating(tmp_path):
    facts = read_selection(arithmetic_selection(tmp_path / "selection") / "train.parquet").facts
    quota = policy(PolicyKind.FAMILY_QUOTA, (5, 6), shares={"alpha": "1/4", "beta": "3/4"})

    simulation = simulate(facts, quota)

    alpha = (facts["family"] == "alpha").to_numpy()
    at_five = horizon_counts(simulation, len(facts), 5)
    assert sorted(at_five[alpha]) == [0, 1, 1, 1, 1, 1]
    assert sorted(at_five[~alpha]) == [1] * 5 + [2] * 5
    assert horizon_counts(simulation, len(facts), 6)[alpha].tolist() == [1] * 6
    schedule = simulation.schedule.set_index("family")
    assert schedule.loc["alpha", "steps_per_pass"] == 6
    assert schedule.loc["alpha", "weight_vs_uniform"] == 0.25 / (6 / 16)


@pytest.mark.timeout(REPLAY_TIMEOUT)
def test_uniform_replay_draws_every_task_once_per_pass(tmp_path):
    facts = read_selection(arithmetic_selection(tmp_path / "selection") / "train.parquet").facts

    simulation = simulate(facts, policy(PolicyKind.UNIFORM, (4,)))

    assert horizon_counts(simulation, len(facts), 4).tolist() == [1] * 16
