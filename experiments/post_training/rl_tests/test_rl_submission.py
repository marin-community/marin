# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from click.testing import CliRunner
from finestore.rl.run_records import (
    AttemptRecord,
    read_attempt,
    write_attempt,
)
from iris.cluster.types import JobName
from iris.resources.state import JobState
from marin.execution.lazy import run

from experiments.post_training import rl as snowball
from experiments.post_training import rl_compose as recipe
from experiments.post_training import rl_gate as gate
from experiments.post_training import rl_index
from experiments.post_training import snowball_rl as snowball_model
from experiments.post_training.rl_tests.fixtures import (
    RL_TEST_MARKS,
    SELECTION_IDENTITY,
    FakeIris,
    FakeMarina,
    cohort_from_fixtures,
    controls,
)

pytestmark = RL_TEST_MARKS


@pytest.mark.parametrize("case, expected", [("guard", 1), ("missing", 3), ("native-failed", 2), ("data-short", 0)])
def test_wait_reports_native_and_gate_exit_codes(
    recorded_runs, selection, monkeypatch, preset_table, cache_native_compositions, case, expected
):
    table = snowball_model.SNOWBALL
    preset = table.by_name["data-short" if case == "data-short" else "speed-medium"]
    preset_table(preset)
    tasks = selection if case == "data-short" else None
    if preset.gated:
        controls(recorded_runs, preset.name)
    experiment = snowball.build_experiment(preset, table=table, tasks=tasks)
    step = experiment.runs[0]
    iris = FakeIris(monkeypatch, name="dashboard-coordinator")
    job = JobName.root(iris.owner, iris.name)
    source = recorded_runs(
        preset.name,
        step.name,
        inputs=experiment.inputs,
        fingerprint=step.fingerprint(),
        coordinator=str(job),
        state="failed" if case == "native-failed" else "succeeded",
        speed=150 if case == "guard" else 101,
    )
    if preset.gated:
        cohort = cohort_from_fixtures(source)
        monkeypatch.setattr(snowball, "_base_preset", lambda *_: ("commit-one", cohort.version))
    if case in {"guard", "data-short"} and preset.gated:
        build_gate = gate.gate_step(
            preset, experiment.runs, inputs=experiment.inputs, cohort=cohort, group_name=experiment.group_name
        )

        def complete():
            run(gate.completed_gate(build_gate))
            return JobState.SUCCEEDED

        iris.state_for_wait = complete
    else:
        iris.state_for_wait = lambda: JobState.FAILED if case == "native-failed" else JobState.SUCCEEDED
    rows = FakeMarina(monkeypatch, initial=rl_index.list_attempts()).history
    args = ["--preset", preset.name, "--version", recipe.RUN_ARTIFACT_VERSION, "--run", "--wait"]
    if case == "guard":
        args += ["--tracking-gh-issue", "marin-community/marin#73", "--description", "Compare candidate update time"]
    if tasks:
        args += ["--tasks", SELECTION_IDENTITY]
        export = str(source / "exports")
        stored = read_attempt(export, "recorded-attempt")
        assert stored is not None
        write_attempt(export, AttemptRecord(run_id=stored.run_id, attempt_id=stored.attempt_id, issue=73))
    result = CliRunner().invoke(snowball.command(table, argv=tuple(args), entry_module=snowball_model.__name__), args)
    assert result.exit_code == expected, (result.output, result.exception)
    [request] = iris.requests
    assert request["tags"].category == "rl"
    if case in {"data-short", "guard"}:
        assert request["tags"].gh_issue == "https://github.com/marin-community/marin/issues/73"
        [row] = rows
        assert row.issue == 73
        assert row.optimizer_steps == (0 if case == "data-short" else preset.updates)
        if case == "data-short":
            assert row.evaluation_data_identity
        else:
            assert request["description"] == "Compare candidate update time"
            assert row.gate_result.verdict == "fail"


@pytest.mark.parametrize(
    ("flag", "issue", "message"),
    [
        ("--tracking-gh-issue", "other-org/other-repo#73", "is not in marin-community/marin"),
        ("--tracking-gh-issue", "https://github.com/marin-community/marin/pull/73", "is not an issue"),
        ("--issue", "73", "No such option: --issue"),
    ],
)
def test_tracking_issue_refuses_invalid_references_and_legacy_spelling(flag, issue, message):
    arguments = ["--preset", "speed-short", "--version", "dev", "--plan", flag, issue]
    if flag == "--issue":
        arguments.append("--help")

    refused = CliRunner().invoke(snowball.command(snowball_model.SNOWBALL, argv=tuple(arguments)), arguments)

    assert refused.exit_code == 4 and message in refused.output
