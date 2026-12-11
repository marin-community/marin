# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from contextlib import nullcontext, suppress
from pathlib import Path
from subprocess import CompletedProcess
from threading import Event
from types import SimpleNamespace

import pytest
from evalrecords.records import RunStatus, TaskCoverage
from finestore.rl.run_records import AttemptRecord, ExportedPolicy, LaunchResult, LaunchState
from iris.client.client import IrisClient
from iris.cluster.types import JobName
from iris.rpc import job_pb2
from marin.execution.lazy import materialized_config

from experiments.post_training import rl_mini_scoring
from experiments.post_training.rl_mini import _SERVING
from vendor.skyrl.marinskyrl.checkpoint_paths import LATEST_CHECKPOINT_FILE, policy_export_path

COORDINATOR = "/fixture/coordinator"


@pytest.mark.parametrize("outcome", ["success", "failure", "expired"])
def test_scoring_context_waits_or_cancels_the_evaluation(monkeypatch, outcome):
    started, completed = Event(), Event()
    cancelled_jobs = []
    job_id = JobName.from_string(f"{COORDINATOR}/eval")
    if outcome == "expired":
        monkeypatch.setattr(rl_mini_scoring, "_DRAIN_SECONDS", 0)

    def watch(output, serving, coordinator, finished, cancelled):
        assert (output, serving, coordinator) == ("run-output", "serving-key", COORDINATOR)

        def wait_for_job(_job_id, _timeout, _poll_interval):
            started.set()
            if outcome == "success" and finished.wait(timeout=2):
                return job_pb2.JobStatus(job_id=str(job_id), state=job_pb2.JOB_STATE_SUCCEEDED)
            if cancelled.wait(timeout=2):
                raise TimeoutError
            raise AssertionError("scoring was not cancelled")

        client = IrisClient(SimpleNamespace(wait_for_job=wait_for_job, terminate_job=cancelled_jobs.append))
        with suppress(InterruptedError):
            client.job(job_id).wait()
        completed.set()

    monkeypatch.setattr(rl_mini_scoring, "watch_checkpoints", watch)
    failure = pytest.raises(RuntimeError, match="training failed") if outcome == "failure" else nullcontext()
    with failure, rl_mini_scoring.score_checkpoints_during_run(("run-output",), "serving-key", COORDINATOR):
        assert started.wait(timeout=2)
        assert not completed.is_set()
        if outcome == "failure":
            raise RuntimeError("training failed")
    assert completed.is_set()
    assert cancelled_jobs == ([] if outcome == "success" else [job_id])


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
    assert scores["short"]["value"] == 1
    assert ("long" in scores) == bool(second_scored)
    assert pooled == expected


def test_checkpoint_scoring_recovers_best_and_scores_the_terminal_export(tmp_path, monkeypatch):
    export_root = str(tmp_path / "exports")
    marker = tmp_path / LATEST_CHECKPOINT_FILE
    marker.write_text("9")
    score_dir = tmp_path / "checkpoint-scores/a123"
    score_dir.mkdir(parents=True)
    best = score_dir.parent / "best.json"
    older = dict(step=4, attempt_id="a123", pooled_score=0.3, export_path="fixture/older")
    (score_dir / "4.json").write_text(json.dumps(older))
    config = {
        "run": {"id": "training", "attempt_id": "a123", "coordinator_iris_job_id": COORDINATOR},
        "artifacts": {"checkpoint_root": str(tmp_path), "export_root": export_root},
        "iris": {"cluster": "cw-us-east-08a"},
        "inputs": {"model": {}},
        "skyrl": {"trainer": {"max_steps": 30}},
    }
    attempt = AttemptRecord(run_id="training", attempt_id="a123", config=config, resumed_step=8)
    foreign = {**config, "run": {**config["run"], "coordinator_iris_job_id": "/other/run"}}
    current = attempt.model_copy(update=dict(config=foreign, result=LaunchResult(state=LaunchState.FAILED)))

    attempted, scored = [], []
    updates = iter((8, 10, 20, 25, 30, None))

    def new_checkpoint(_seconds):
        nonlocal current
        step = next(updates)
        if step == 8:
            assert not best.exists()
            current = attempt
        else:
            assert best.exists()
        if step is not None:
            marker.write_text(str(step))
            return
        assert json.loads((score_dir / "25.json").read_text())["pooled_score"] == 0.4
        model = ExportedPolicy(
            policy_export_uri=policy_export_path(export_root, 25),
            global_step=25,
            tokenizer_uri="org/training-tokenizer",
            tokenizer_revision="terminal-pin",
            checkpoint_root=str(tmp_path),
            terminal_manifest_uri=str(tmp_path / "terminal.json"),
        )
        current = attempt.model_copy(update=dict(result=LaunchResult(state=LaunchState.SUCCEEDED, model=model)))

    stop = Event()

    def export(command, *, cancelled: Event, stream_stderr: bool):
        assert cancelled is stop and stream_stderr
        step = int(command[command.index("--checkpoint-step") + 1])
        destination = command[command.index("--export_path") + 1]
        assert destination == str(score_dir / "exports")
        attempted.append(step)
        assert json.loads(Path(command[command.index("--launch-config") + 1]).read_text()) == config
        return CompletedProcess(command, 2 if step == 10 else 0, policy_export_path(destination, step))

    def score(launches):
        scored.extend(launches)
        job = launches[0]
        return {}, 0.5 if job.model.tokenizer_revision == "terminal-pin" else {20: 0.8, 25: 0.4}[job.rl_attempt.step]

    monkeypatch.setattr(rl_mini_scoring, "run_skyrl_cpu", export)
    monkeypatch.setattr(rl_mini_scoring, "run", lambda step: [materialized_config(step, str(tmp_path))])
    monkeypatch.setattr(rl_mini_scoring, "mini_lite_scores", score)
    monkeypatch.setattr(rl_mini_scoring, "read_stored_skyrl_attempt", lambda _: current)
    finished = SimpleNamespace(is_set=lambda: False, wait=new_checkpoint)
    rl_mini_scoring.watch_checkpoints(str(tmp_path), _SERVING["mochi"], COORDINATOR, finished, stop)

    assert attempted == [10, 20, 25]
    assert [job.rl_attempt.step for job in scored] == [20, 20, 25, 25, 25, 25]
    assert scored[-2].evals == scored[-4].evals
    assert scored[-1].model.location == policy_export_path(export_root, 25)
    assert scored[-1].model.tokenizer_revision == "terminal-pin"
    result = json.loads((score_dir / "25.json").read_text())
    assert result["pooled_score"] == 0.5
    assert result["export_path"] == policy_export_path(export_root, 25)
    assert json.loads(best.read_text()) == {
        "step": 20,
        "attempt_id": "a123",
        "pooled_score": 0.8,
        "export_path": str(score_dir / "exports/global_step_20/policy"),
    }
