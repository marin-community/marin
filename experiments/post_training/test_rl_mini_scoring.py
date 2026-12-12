# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from contextlib import nullcontext
from pathlib import Path
from subprocess import CompletedProcess
from threading import Event
from types import SimpleNamespace

import pytest
from evalrecords.records import JudgeIdentity, RunStatus, TaskCoverage
from finestore.rl.run_records import AttemptRecord, ExportedPolicy, LaunchResult, LaunchState
from iris.client.client import IrisClient, IrisContext, iris_ctx_scope
from iris.cluster.types import JobName
from iris.rpc import job_pb2
from marin.execution.lazy import materialized_config
from marin.rl.skyrl import SkyRLRun

from experiments.post_training import rl_mini_scoring
from experiments.post_training.rl_mini import MINI_SERVING
from vendor.skyrl.marinskyrl.checkpoint_paths import LATEST_CHECKPOINT_FILE, checkpoint_scores_path, policy_export_path

COORDINATOR = "/fixture/coordinator"


@pytest.mark.parametrize("outcome", ["success", "failure", "expired"])
def test_scoring_context_waits_or_cancels_the_evaluation(monkeypatch, outcome):
    started, completed = Event(), Event()
    terminated = Event()
    cancelled_jobs = []
    job_id = JobName.from_string(f"{COORDINATOR}/eval")
    if outcome == "expired":
        monkeypatch.setattr(rl_mini_scoring, "_DRAIN_SECONDS", 0)

    def list_jobs(*, query, limit):
        assert query.job_id_prefix == f"{COORDINATOR}/"
        return [] if terminated.is_set() else [job_pb2.JobStatus(job_id=str(job_id), state=job_pb2.JOB_STATE_RUNNING)]

    def terminate(job):
        cancelled_jobs.append(job)
        terminated.set()

    def watch(_output, _serving, _coordinator, finished, cancelled):
        started.set()
        if outcome == "success":
            assert finished.wait(timeout=2) and not cancelled.wait(timeout=0.5)
        else:
            assert terminated.wait(timeout=2)
        completed.set()

    monkeypatch.setattr(rl_mini_scoring, "watch_checkpoints", watch)
    monkeypatch.setattr(rl_mini_scoring, "read_stored_skyrl_attempt", lambda _: None)
    client = IrisClient(SimpleNamespace(list_jobs=list_jobs, terminate_job=terminate))
    failure = pytest.raises(RuntimeError, match="training failed") if outcome == "failure" else nullcontext()
    context = IrisContext(JobName.from_string(COORDINATOR), client=client)
    with (
        iris_ctx_scope(context),
        failure,
        rl_mini_scoring.score_checkpoints_during_run(("run-output",), "serving-key", COORDINATOR),
    ):
        assert started.wait(timeout=2)
        assert not completed.is_set()
        if outcome == "failure":
            raise RuntimeError("training failed")
    assert completed.is_set()
    assert cancelled_jobs == ([] if outcome == "success" else [job_id])


@pytest.mark.parametrize(("second_scored", "expected"), [(3, 0.5), (2, None), (0, None)])
def test_final_mini_lite_score_uses_complete_lite_results(tmp_path, monkeypatch, second_scored, expected):
    monkeypatch.setattr(rl_mini_scoring, "MINI_LITE_EVALUATIONS", ("short", "long"))
    records, benchmarks = {}, {}
    for name, value, scored, declared in (
        ("short", 1.0, 1, 1),
        ("long", 0.0, second_scored, 3),
        ("full-only", 1.0, 1, 1),
    ):
        settings = SimpleNamespace(source_rows=("fixture:0",), judge=None)
        evaluation = SimpleNamespace(name=name, curated=SimpleNamespace(settings=settings))
        records[name] = SimpleNamespace(
            status=RunStatus.SUCCEEDED,
            evaluation=evaluation,
            results_path=name,
            provenance=SimpleNamespace(git_sha="a123"),
        )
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
    export_root = str(tmp_path / "exports")
    score_root = checkpoint_scores_path(export_root)
    judge_settings = records["short"].evaluation.curated.settings
    judge_settings.judge = JudgeIdentity(
        deployment="openrouter", models={"fixture": "fixture"}, extra_body={"provider": {"only": ["together"]}}
    )

    def score(step, *, temperature=0.6):
        policy = Path(policy_export_path(export_root, step))
        policy.mkdir(parents=True)
        (policy / "generation_config.json").write_text(json.dumps({"temperature": temperature, "top_p": 0.95}))
        artifact = SkyRLRun.model_construct(attempt_id="a123", global_step=step, hf_model_uri=str(policy))
        rl_mini_scoring.record_terminal_score(
            export_root, artifact, [SimpleNamespace(records_prefix="", run_ids=tuple(records))], 12.0
        )
        return json.loads((score_root / "a123" / f"{step}.json").read_text())

    final = score(25)
    scores = final["scores"]
    assert scores["short"]["value"] == 1
    assert scores["short"]["record_path"] == "short"
    assert final["sampling_defaults"] == {"temperature": 0.6, "top_p": 0.95}
    assert set(scores) == ({"short", "long"} if second_scored else {"short"})
    assert final["pooled_score"] == expected
    best = score_root / "best.json"
    assert best.exists() == (expected is not None)
    if expected is not None:
        benchmarks["short"]["short"].metrics["accuracy"] = 0.5
        assert score(26)["settings_key"] == final["settings_key"]
        assert json.loads(best.read_text())["step"] == 25
        judge_settings.judge = judge_settings.judge.model_copy(
            update={"extra_body": {"provider": {"only": ["fireworks"]}}}
        )
        different_judge = score(27)
        assert different_judge["settings_key"] != final["settings_key"]
        assert json.loads(best.read_text())["step"] == 27
        records["short"].provenance.git_sha = "b456"
        different_commit = score(28)
        assert different_commit["settings_key"] != different_judge["settings_key"]
        selected = json.loads(best.read_text())
        assert selected["settings_key"] == different_commit["settings_key"]
        assert selected["score_path"] == str(score_root / "a123" / "28.json")
        different_sampling = score(29, temperature=0.7)
        assert different_sampling["settings_key"] != different_commit["settings_key"]
        assert json.loads(best.read_text())["step"] == 29


def test_checkpoint_scoring_recovers_best_and_stops_at_the_terminal_export(tmp_path, monkeypatch):
    export_root = str(tmp_path / "exports")
    marker = tmp_path / LATEST_CHECKPOINT_FILE
    marker.write_text("9")
    score_dir = Path(str(checkpoint_scores_path(export_root) / "a123"))
    score_dir.mkdir(parents=True)
    best = score_dir.parent / "best.json"
    older = dict(step=4, attempt_id="a123", pooled_score=0.3, export_path="fixture/older", settings_key="fixture")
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

    def export(command, *, stream_stderr: bool):
        assert stream_stderr
        step = int(command[command.index("--checkpoint-step") + 1])
        destination = command[command.index("--export_path") + 1]
        assert destination == str(score_dir / "exports")
        attempted.append(step)
        assert json.loads(Path(command[command.index("--launch-config") + 1]).read_text()) == config
        path = policy_export_path(export_root if step == 20 else destination, step)
        return CompletedProcess(command, 2 if step == 10 else 0, path)

    def score(launches, _export_path):
        scored.extend(launches)
        job = launches[0]
        return dict(scores={}, pooled_score={20: 0.8, 25: 0.4}[job.rl_attempt.step], settings_key="fixture")

    monkeypatch.setattr(rl_mini_scoring, "run_skyrl_cpu", export)
    monkeypatch.setattr(rl_mini_scoring, "run", lambda step: [materialized_config(step, str(tmp_path))])
    monkeypatch.setattr(rl_mini_scoring, "mini_lite_scores", score)
    monkeypatch.setattr(rl_mini_scoring, "read_stored_skyrl_attempt", lambda _: current)
    finished = SimpleNamespace(is_set=lambda: False, wait=new_checkpoint)
    rl_mini_scoring.watch_checkpoints(str(tmp_path), MINI_SERVING["mochi"], COORDINATOR, finished, stop)

    assert attempted == [10, 20, 25]
    assert [job.rl_attempt.step for job in scored] == [20, 20, 25, 25]
    result = json.loads((score_dir / "25.json").read_text())
    assert result["pooled_score"] == 0.4
    assert result["export_path"] == policy_export_path(str(score_dir / "exports"), 25)
    assert json.loads(best.read_text()) == {
        "step": 20,
        "attempt_id": "a123",
        "pooled_score": 0.8,
        "export_path": policy_export_path(export_root, 20),
        "settings_key": "fixture",
        "score_path": str(score_dir / "20.json"),
    }
