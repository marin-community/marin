# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from contextlib import nullcontext
from pathlib import Path
from subprocess import CompletedProcess
from threading import Event
from time import monotonic
from types import SimpleNamespace

import pytest
from evalrecords.records import RunStatus, TaskCoverage
from finestore.rl.run_records import AttemptRecord, ExportedPolicy, LaunchResult, LaunchState
from iris.client.client import IrisClient, IrisContext, iris_ctx_scope
from iris.cluster.types import JobName
from iris.rpc import job_pb2
from marin.execution.lazy import ArtifactStep, materialized_config
from marin.execution.step_status import StatusFile
from rigging.filesystem.step_status import STATUS_FAILED, STATUS_SUCCESS
from taskcompendium.evaluation.spec import Metrics, SummaryKind

from experiments.evaluation.pipeline import EVALUATION_SUBMISSION_FILE, EvaluationResult
from experiments.post_training import rl_mini_scoring
from experiments.post_training.rl_mini import MINI_LITE_EVALUATIONS, MINI_SERVING
from experiments.post_training.rl_tests.fixtures import write_artifact_record
from vendor.skyrl.marinskyrl.checkpoint_paths import LATEST_CHECKPOINT_FILE, checkpoint_scores_path, policy_export_path

COORDINATOR = "/fixture/coordinator"


@pytest.mark.parametrize("outcome", ["success", "failure", "expired"])
def test_scoring_context_waits_or_cancels_the_evaluation(monkeypatch, outcome):
    started, completed = Event(), Event()
    terminated = Event()
    cancelled_jobs = []
    job_id = JobName.from_string(f"{COORDINATOR}/eval")
    if outcome == "expired":
        monkeypatch.setattr(rl_mini_scoring, "CHECKPOINT_MINI_TIMEOUT_SECONDS", 0)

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


def _publish_result(step, run_ids, *, submitted_only=False, eval_names=None):
    path = step.path()
    result = EvaluationResult(
        path=path, group_id="fixture", records_prefix="", run_ids=run_ids, results_paths=(), eval_names=eval_names or {}
    )
    if submitted_only:
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / EVALUATION_SUBMISSION_FILE).write_text(result.model_dump_json())
        return
    write_artifact_record(
        Path(path),
        step.name,
        step.version,
        EvaluationResult,
        fingerprint=step.fingerprint(),
        result=result.result_payload(),
    )
    StatusFile(path, "fixture").write_status(STATUS_SUCCESS)


@pytest.mark.parametrize(
    ("second_scored", "infra_errors", "failure", "expected"),
    [
        (5, 0, None, 0.5),
        (4, 1, "machine", 0.5),
        (4, 1, "grader", None),
        (4, 1, "timeout", None),
        (3, 2, "machine", None),
    ],
)
def test_final_mini_lite_score_ranks_covered_results(
    tmp_path, monkeypatch, second_scored, infra_errors, failure, expected
):
    monkeypatch.setattr(rl_mini_scoring, "MINI_LITE_EVALUATIONS", ("short", "long"))
    records, benchmarks = {}, {}
    for name, value, scored, declared in (
        ("short", 1.0, 1, 1),
        ("long", 0.0, second_scored, 5),
        ("full-only", 1.0, 1, 1),
        ("ungraded-full-only", 0.0, 0, 1),
    ):
        settings = SimpleNamespace(source_rows=("fixture:0",), judge=None)
        evaluation = SimpleNamespace(name=name, source_digest="selection-a", curated=SimpleNamespace(settings=settings))
        records[name] = SimpleNamespace(
            status=RunStatus.FAILED if scored < declared else RunStatus.SUCCEEDED,
            evaluation=evaluation,
            results_path=name,
            provenance=SimpleNamespace(git_sha="a123"),
        )
        benchmarks[name] = {
            name: SimpleNamespace(
                protocol=SimpleNamespace(
                    primary_metric="accuracy",
                    trials=SimpleNamespace(count=declared),
                    metrics=(Metrics.ACCURACY,),
                    summary=SummaryKind.MEAN,
                ),
                metrics={"accuracy": value, "length_stop_fraction": 0.25} if scored else {},
                coverage=TaskCoverage(
                    n_scored=scored, n_attempted=declared, errors={"infra_error": infra_errors if name == "long" else 0}
                ),
                primary_trials={(name, str(row), 0): (value, 1) for row in range(scored)},
            ),
        }
    monkeypatch.setattr(rl_mini_scoring, "record_path", lambda _prefix, name: name)

    def read_record(path):
        if path not in records:
            raise FileNotFoundError(path)
        return records[path]

    monkeypatch.setattr(rl_mini_scoring, "read_record", read_record)
    monkeypatch.setattr(
        rl_mini_scoring,
        "ReadView",
        lambda path: SimpleNamespace(
            path=path,
            read_blob=lambda _: b"{}",
            read_blobs=lambda names: {name: json.dumps(evidence) for name in names},
        ),
    )
    evidence = {
        "machine": {"failure": {"operation": "start"}},
        "grader": {"grade": {"failure": "missing_reward"}},
        "timeout": {"failure": {"operation": "model", "exception_type": "TimeoutError"}},
        None: {},
    }[failure]
    monkeypatch.setattr(
        rl_mini_scoring,
        "terminal_attempts",
        lambda _reader: {index: {"outcome": "infra_error", "result_blob": str(index)} for index in range(infra_errors)},
    )
    monkeypatch.setattr(rl_mini_scoring, "benchmark_scores", lambda reader, **_: benchmarks[reader.path])
    export_root = str(tmp_path / "exports")
    score_root = checkpoint_scores_path(str(tmp_path))
    evaluation = ArtifactStep.adopt("eval", "fixture-dev", str(tmp_path / "eval"), kind=EvaluationResult, read_only=True)
    interrupted = second_scored < 5
    _publish_result(
        evaluation,
        (*records, "pending-run"),
        submitted_only=interrupted,
        eval_names={"pending-run": "pending-benchmark"},
    )

    def score(step, *, rank=True, final_error=None):
        policy = Path(policy_export_path(export_root, step))
        policy.mkdir(parents=True, exist_ok=True)
        (policy / "generation_config.json").write_text('{"temperature": 0.6, "top_p": 0.95}')
        root = score_root if rank else score_root / "final"
        path = root / "a123" / f"{step}.json"
        rl_mini_scoring.record_mini_receipt(
            root,
            dict(attempt_id="a123", step=step, export_path=str(policy)),
            (evaluation,),
            monotonic(),
            final_error=final_error,
        )
        receipt = json.loads(path.read_text())
        if rank and receipt["pooled_score"] is not None:
            rl_mini_scoring._write_best(root, rl_mini_scoring._read_scores(root), receipt["settings_key"])
        return receipt

    final = score(25)
    scores = final["scores"]
    assert scores["short"]["value"] == 1
    assert scores["short"]["length_stop_fraction"] == 0.25
    assert final["sampling_defaults"] == {"temperature": 0.6, "top_p": 0.95}
    assert scores.pop("pending-benchmark") == {"run_id": "pending-run", "record_path": "pending-run"}
    assert set(scores) == {"short", "long", "full-only", "ungraded-full-only"}
    assert scores["full-only"]["value"] == 1
    assert "value" not in scores["ungraded-full-only"]
    assert {name: (row["run_id"], row["record_path"]) for name, row in scores.items()} == {
        name: (name, name) for name in scores
    }
    assert scores["long"]["n_infra_errors"] == infra_errors
    assert scores["long"]["n_excused_outages"] == (infra_errors if failure == "machine" else 0)
    assert final["pooled_score"] == expected
    assert final["status"] == ("complete" if expected is not None else "incomplete")
    best = score_root / "best.json"
    assert best.exists() == (expected is not None)
    if not interrupted:
        records["short"].evaluation.source_digest = "selection-b"
        checkpoint = score(26)
        assert checkpoint["settings_key"] != final["settings_key"]
        ranked = json.loads(best.read_text())
        assert ranked["score_path"] == str(score_root / "a123" / "26.json")
        StatusFile(evaluation.path(), "fixture").write_status(STATUS_FAILED)
        _publish_result(evaluation, tuple(records), submitted_only=True)
        final = score(27, rank=False, final_error="RuntimeError")
        assert final["pooled_score"] == 0.5 and final["status"] == "incomplete"
        assert final["error"] == "RuntimeError"
        assert final["scores"]["ungraded-full-only"]["record_path"] == "ungraded-full-only"
        assert json.loads(best.read_text()) == ranked
        assert not (score_root / "final" / "best.json").exists()


def test_best_checkpoint_compares_only_shared_trials(tmp_path, monkeypatch):
    monkeypatch.setattr(rl_mini_scoring, "MINI_LITE_EVALUATIONS", ("benchmark",))
    root = checkpoint_scores_path(str(tmp_path))
    for step, raw_mean, values in ((5, 0.4, (1, 1, 0, 0, 0)), (10, 0.5, (1, 1, 0, 0))):
        rl_mini_scoring._record_step(
            root,
            dict(
                step=step,
                attempt_id="a123",
                pooled_score=raw_mean,
                export_path=f"fixture/{step}",
                settings_key="fixture",
                scores={"benchmark": {"trial_scores": {str(row): [value, 1] for row, value in enumerate(values)}}},
            ),
        )

    rl_mini_scoring._write_best(root, rl_mini_scoring._read_scores(root))
    best = json.loads((root / "best.json").read_text())
    assert (best["step"], best["pooled_score"], best["common_trials"]) == (5, 0.5, {"benchmark": 4})


def test_best_checkpoint_uses_the_benchmark_best_of_trial_summary(monkeypatch):
    monkeypatch.setattr(rl_mini_scoring, "MINI_LITE_EVALUATIONS", ("benchmark",))
    receipts = []
    for step, value, trials in ((5, 1.0, (0.0, 1.0)), (10, 0.75, (0.75, 0.75))):
        benchmark = {
            "trial_reduction": ["weighted_mean", 2],
            "trial_scores": {
                json.dumps(["dataset", "row", index]): [reward, 1.0] for index, reward in enumerate(trials)
            },
            "value": value,
        }
        receipts.append(
            dict(
                step=step,
                attempt_id="fixture",
                settings_key="fixture",
                export_path=f"fixture/{step}",
                pooled_score=value,
                scores={"benchmark": benchmark},
            )
        )

    best = rl_mini_scoring._best_score(receipts, "fixture")
    assert best is not None
    assert (best["step"], best["pooled_score"], best["common_trials"]) == (
        5,
        receipts[0]["pooled_score"],
        {"benchmark": 2},
    )


def test_checkpoint_scoring_recovers_best_and_stops_at_the_terminal_export(tmp_path, monkeypatch):
    monkeypatch.setattr(rl_mini_scoring, "MINI_LITE_EVALUATIONS", ("fixture",))
    export_root = str(tmp_path / "stock" / "exports")
    run_output = tmp_path / "training-run"
    checkpoints = tmp_path / "native-checkpoints"
    checkpoints.mkdir()
    marker = checkpoints / LATEST_CHECKPOINT_FILE
    marker.write_text("9")
    score_dir = run_output / "checkpoint-scores" / "a123"
    score_dir.mkdir(parents=True)
    best = score_dir.parent / "best.json"
    older = dict(
        step=4,
        attempt_id="a123",
        pooled_score=0.3,
        export_path="fixture/older",
        settings_key="fixture",
        scores={"fixture": {"trial_scores": {"row": [0.3, 1]}}},
    )
    (score_dir / "4.json").write_text(json.dumps(older))
    config = {
        "run": {"id": "training", "attempt_id": "a123", "coordinator_iris_job_id": COORDINATOR},
        "artifacts": {"checkpoint_root": str(checkpoints), "export_root": export_root},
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
            checkpoint_root=str(checkpoints),
            terminal_manifest_uri=str(run_output / "terminal.json"),
        )
        current = attempt.model_copy(update=dict(result=LaunchResult(state=LaunchState.SUCCEEDED, model=model)))

    stop = Event()

    def export(command, *, stream_stderr: bool):
        assert stream_stderr
        step = int(command[command.index("--checkpoint-step") + 1])
        assert json.loads((score_dir / f"{step}.json").read_text())["status"] == "incomplete"
        destination = command[command.index("--export_path") + 1]
        assert destination == str(score_dir / "exports")
        attempted.append(step)
        assert json.loads(Path(command[command.index("--launch-config") + 1]).read_text()) == config
        path = policy_export_path(export_root if step == 20 else destination, step)
        return CompletedProcess(command, 2 if step == 10 else 0, path)

    def evaluate(*steps, max_concurrent):
        assert max_concurrent == 2
        for step in steps:
            job = materialized_config(step, str(tmp_path))
            scored.append(job.rl_attempt.step)
            _publish_result(step, (str(job.rl_attempt.step),))

    def score(launches, _export_path):
        pooled = {"20": 0.8, "25": 0.4}[launches[0].run_ids[0]] if launches else None
        scores = {"fixture": {"trial_scores": {"row": [pooled, 1]}}} if pooled is not None else {}
        return dict(
            scores=scores, pooled_score=pooled, settings_key="fixture", status="complete" if launches else "incomplete"
        )

    monkeypatch.setattr(rl_mini_scoring, "run_skyrl_cpu", export)
    monkeypatch.setattr(rl_mini_scoring, "run", evaluate)
    monkeypatch.setattr(rl_mini_scoring, "mini_lite_scores", score)
    monkeypatch.setattr(rl_mini_scoring, "read_stored_skyrl_attempt", lambda _: current)
    finished = SimpleNamespace(is_set=lambda: False, wait=new_checkpoint)
    rl_mini_scoring.watch_checkpoints(str(run_output), MINI_SERVING["mochi"], COORDINATOR, finished, stop)

    assert attempted == [10, 20, 25]
    assert scored == [20, 20, 25, 25]
    assert json.loads((score_dir / "10.json").read_text())["error"] == "CalledProcessError"
    result = json.loads((score_dir / "25.json").read_text())
    assert result["pooled_score"] == 0.4
    assert result["export_path"] == policy_export_path(str(score_dir / "exports"), 25)
    assert json.loads(best.read_text()) == {
        "step": 20,
        "attempt_id": "a123",
        "pooled_score": 0.8,
        "common_trials": {"fixture": 1},
        "export_path": policy_export_path(export_root, 20),
        "settings_key": "fixture",
        "score_path": str(score_dir / "20.json"),
    }


def test_delayed_mini_lite_logs_on_its_own_axis(monkeypatch):
    metrics, axes = {}, {}
    run = SimpleNamespace(
        log=metrics.update, define_metric=lambda name, *, step_metric: axes.update({name: step_metric})
    )

    def init(*, settings, resume, **kwargs):
        assert kwargs["id"] == "training-attempt" and resume == "must"
        assert settings.mode == "shared" and not settings.x_primary and not settings.x_update_finish_state
        return nullcontext(run)

    monkeypatch.setattr(rl_mini_scoring.wandb, "init", init)
    monkeypatch.setattr(rl_mini_scoring, "require_secret", lambda _: "fixture-key")
    values = {"gpqa-diamond": 0.4, "tb2": 1.0}
    scores = {name: dict(metric="accuracy", value=values.get(name, 0.2), n_scored=12) for name in MINI_LITE_EVALUATIONS}
    receipt = dict(step=30, status="complete", scores=scores, pooled_score=0.2625)
    rl_mini_scoring._log_mini_lite("team", "project", "training-attempt", rl_mini_scoring._mini_lite_metrics(receipt))
    assert metrics[axes["eval/mini_lite/*"]] == 30 and "trainer/global_step" not in metrics
    assert metrics["eval/mini_lite/avg_score"] == 0.2625
    assert metrics["eval/mini_lite/chat_average"] == pytest.approx(0.22)
    assert metrics["eval/mini_lite/agent_average"] == pytest.approx(1 / 3)
    assert metrics["eval/mini_lite/tb2/accuracy"] == 1.0
    assert metrics["eval/mini_lite/n_scored"] == 192
