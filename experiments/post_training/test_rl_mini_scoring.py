# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from subprocess import CompletedProcess
from threading import Event
from types import SimpleNamespace

import pytest
from evalrecords.records import RunStatus, TaskCoverage
from finestore.rl.run_records import AttemptRecord, ExportedPolicy, LaunchResult, LaunchState, write_attempt
from marin.execution.lazy import materialized_config
from marin.rl.skyrl_records import RESOLVED_LAUNCH_FILENAME

from experiments.post_training import rl_mini_scoring
from experiments.post_training.rl_mini import mini_serving_key
from vendor.skyrl.marinskyrl.checkpoint_paths import LATEST_CHECKPOINT_FILE, policy_export_path

COORDINATOR = "/fixture/coordinator"


def test_scoring_context_starts_and_drains_the_thread(monkeypatch):
    started = Event()
    completed = []

    def watch(output, serving, coordinator, finished):
        started.set()
        if finished.wait(timeout=2):
            completed.append((output, serving, coordinator))

    monkeypatch.setattr(rl_mini_scoring, "watch_checkpoints", watch)
    with rl_mini_scoring.score_checkpoints_during_run(("run-output",), "serving-key", COORDINATOR):
        assert started.wait(timeout=2)
        assert completed == []
    assert completed == [("run-output", "serving-key", COORDINATOR)]


@pytest.mark.parametrize(("second_scored", "expected"), [(3, 0.5), (2, None), (0, None)])
def test_mini_lite_averages_evaluations_with_complete_trials(monkeypatch, second_scored, expected):
    monkeypatch.setattr(rl_mini_scoring, "MINI_LITE_EVALUATIONS", ("short", "long"))
    records, benchmarks = {}, {}
    for name, value, scored, declared in (("short", 1.0, 1, 1), ("long", 0.0, second_scored, 3)):
        settings = SimpleNamespace(source_rows=("fixture:0",))
        evaluation = SimpleNamespace(name=name, curated=SimpleNamespace(settings=settings))
        records[name] = SimpleNamespace(status=RunStatus.SUCCEEDED, evaluation=evaluation, results_path=name)
        benchmarks[name] = {
            name: SimpleNamespace(
                protocol=SimpleNamespace(primary_metric="accuracy", trials=SimpleNamespace(count=declared)),
                metrics={"accuracy": value, "secondary": 1 - value} if scored else {},
                coverage=TaskCoverage(n_scored=scored, n_attempted=scored),
            ),
        }
    monkeypatch.setattr(rl_mini_scoring, "record_path", lambda _prefix, name: name)
    monkeypatch.setattr(rl_mini_scoring, "read_record", records.__getitem__)
    monkeypatch.setattr(rl_mini_scoring, "ReadView", str)
    monkeypatch.setattr(rl_mini_scoring, "benchmark_scores", benchmarks.__getitem__)
    scores, pooled = rl_mini_scoring.mini_lite_scores([SimpleNamespace(records_prefix="", run_ids=tuple(records))])
    assert scores["short"].value == 1
    assert ("long" in scores) == bool(second_scored)
    assert pooled == expected


def test_checkpoint_scoring_recovers_best_and_scores_the_terminal_export(tmp_path, monkeypatch):
    output, checkpoints = tmp_path / "run", tmp_path / "checkpoints"
    checkpoints.mkdir()
    export_root = str(output / "exports")
    marker = checkpoints / LATEST_CHECKPOINT_FILE
    marker.write_text("8")
    state = output / "checkpoint-scores/a123"
    state.mkdir(parents=True)
    best = state.parent / "best.json"
    (state / "4.json").write_text(
        json.dumps(
            {
                "step": 4,
                "attempt_id": "a123",
                "mini": "lite",
                "pooled_score": 0.3,
                "export_path": "fixture/older",
            }
        )
    )
    config = {
        "run": {"id": "training", "attempt_id": "a123", "coordinator_iris_job_id": COORDINATOR},
        "artifacts": {"checkpoint_root": str(checkpoints), "export_root": export_root},
        "iris": {"job_name": "fixture", "cluster": "cw-us-east-08a"},
        "inputs": {"model": {"tokenizer_uri": "org/training-tokenizer", "tokenizer_revision": "train-pin"}},
        "skyrl": {"trainer": {"max_steps": 30}},
    }
    (output / RESOLVED_LAUNCH_FILENAME).write_text(json.dumps({"config": config}))
    attempt = AttemptRecord(run_id="training", attempt_id="a123", config=config, resumed_step=8)
    write_attempt(export_root, attempt)

    attempted, scored = [], []
    updates = iter((10, 20, 25, 30, None))

    def new_checkpoint(_seconds):
        assert best.exists()
        if (step := next(updates)) is not None:
            marker.write_text(str(step))
            return
        model = ExportedPolicy(
            policy_export_uri=policy_export_path(export_root, 25),
            global_step=25,
            tokenizer_uri="org/training-tokenizer",
            tokenizer_revision="terminal-pin",
            checkpoint_root=str(checkpoints),
            terminal_manifest_uri=str(output / "terminal.json"),
        )
        outcome = LaunchResult(state=LaunchState.SUCCEEDED, model=model)
        write_attempt(export_root, attempt.model_copy(update={"result": outcome}))

    def export(command, **_kwargs):
        step = int(command[command.index("--checkpoint-step") + 1])
        attempted.append(step)
        assert json.loads(Path(command[command.index("--launch-config") + 1]).read_text()) == config
        return CompletedProcess(command, 2 if step == 10 else 0)

    def evaluate(step):
        launch = materialized_config(step, str(tmp_path))
        scored.append(launch)
        return [launch]

    def score(launches):
        job = launches[0]
        pooled = 0.8 if job.rl_attempt.step == 20 else 0.5 if job.model.tokenizer_revision == "terminal-pin" else None
        return {}, pooled

    monkeypatch.setattr(rl_mini_scoring, "run_skyrl_cpu", export)
    monkeypatch.setattr(rl_mini_scoring, "run", evaluate)
    monkeypatch.setattr(rl_mini_scoring, "mini_lite_scores", score)
    finished = SimpleNamespace(is_set=lambda: False, wait=new_checkpoint)
    rl_mini_scoring.watch_checkpoints(str(output), mini_serving_key("mochi"), COORDINATOR, finished)

    assert attempted == [10, 20, 25]
    assert [job.rl_attempt.step for job in scored] == [20, 20, 25, 25, 25, 25]
    assert len(scored[-2].evals) > len(scored[-4].evals)
    assert scored[-1].model.location == policy_export_path(export_root, 25)
    assert scored[-1].model.tokenizer_revision == "terminal-pin"
    result = json.loads((state / "25.json").read_text())
    assert (result["mini"], result["pooled_score"]) == ("full", 0.5)
    assert json.loads(best.read_text()) == {
        "step": 20,
        "attempt_id": "a123",
        "pooled_score": 0.8,
        "export_path": str(state / "exports/global_step_20/policy"),
    }
