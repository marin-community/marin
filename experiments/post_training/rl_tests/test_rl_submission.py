# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime
from types import SimpleNamespace

import duckdb
import pytest
from finestore.rl.run_records import (
    AttemptRecord,
    read_attempt,
    write_attempt,
)
from iris.cluster.types import JobName
from iris.resources.state import JobState
from marin.execution.lazy import run
from rigging.timing import Timestamp

from experiments.post_training import rl as snowball
from experiments.post_training import rl_gate as gate
from experiments.post_training import rl_index
from experiments.post_training import snowball_rl as snowball_model
from experiments.post_training.rl_tests.fixtures import (
    RL_TEST_MARKS,
    SELECTION_IDENTITY,
    FakeIris,
    FakeMarina,
    cli,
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
    args = ["--run", "--wait"]
    if case == "guard":
        args += ["--tracking-gh-issue", "marin-community/marin#73", "--description", "Compare candidate update time"]
    if tasks:
        args += ["--tasks", SELECTION_IDENTITY]
        export = str(source / "exports")
        stored = read_attempt(export, "recorded-attempt")
        assert stored is not None
        write_attempt(export, AttemptRecord(run_id=stored.run_id, attempt_id=stored.attempt_id, issue=73))
        native = stored.native.result
        assert native.started_at and native.finished_at
        start, finish = [
            Timestamp.from_seconds(datetime.fromisoformat(value).timestamp())
            for value in (native.started_at, native.finished_at)
        ]
        training_job = job.child("training")
        iris.tasks[training_job] = [
            SimpleNamespace(
                current_attempt_number=2,
                attempts=(
                    SimpleNamespace(
                        attempt_number=0,
                        attempt_uid="earlier-retry",
                        started_at=start.add_ms(-1000),
                        finished_at=start.add_ms(-100),
                    ),
                    SimpleNamespace(
                        attempt_number=1, attempt_uid="receipt-execution", started_at=start, finished_at=finish
                    ),
                    SimpleNamespace(
                        attempt_number=2,
                        attempt_uid="later-retry",
                        started_at=finish.add_ms(100),
                        finished_at=finish.add_ms(1000),
                    ),
                ),
            )
        ]

        def query_finelog(sql, *, max_rows):
            assert max_rows == 1
            with duckdb.connect() as db:
                db.execute("CREATE MACRO json_get(payload, name) AS json_extract_string(payload, name)")
                db.execute(
                    """CREATE TABLE "telemetry_v1.marinskyrl" (
                    service VARCHAR, run_id VARCHAR, job_id VARCHAR, execution_uid VARCHAR, timestamp_ms BIGINT,
                    attributes_json VARCHAR, unit VARCHAR, name VARCHAR, value DOUBLE)"""
                )
                db.executemany(
                    'INSERT INTO "telemetry_v1.marinskyrl" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    [
                        (
                            "marinskyrl",
                            stored.index_run_id,
                            str(training_job),
                            uid,
                            start.epoch_ms() + delay,
                            '{"metric_source":"vllm","engine":"engine-a"}',
                            "s",
                            name,
                            value,
                        )
                        for uid, delay, ready, idle in (
                            ("iris:earlier-retry", 700, 90, 62),
                            ("iris:receipt-execution", 800, 50, 15),
                            ("iris:receipt-execution", 1000, 120, 30),
                            ("iris:later-retry", 1000, 60, 55),
                        )
                        for name, value in (("ready_seconds", ready), ("idle_seconds", idle))
                    ],
                )
                return db.execute(sql).to_arrow_table()

        monkeypatch.setattr(iris, "query_finelog", query_finelog, raising=False)
    result = cli(table, preset.name, *args, entry_module=snowball_model.__name__)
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
            assert row.diagnostics.inference_activity is not None
            assert row.diagnostics.inference_activity.model_dump() == {"ready_seconds": 120, "idle_seconds": 30}
        else:
            assert request["description"] == "Compare candidate update time"
            assert row.gate_result.verdict == "fail"


@pytest.mark.parametrize(
    ("issue", "message"),
    [
        ("other-org/other-repo#73", "is not in marin-community/marin"),
        ("https://github.com/marin-community/marin/pull/73", "is not an issue"),
    ],
)
def test_tracking_issue_refuses_invalid_references(issue, message):
    refused = cli(snowball_model.SNOWBALL, "speed-short", "--plan", "--tracking-gh-issue", issue)

    assert refused.exit_code == 4 and message in refused.output
