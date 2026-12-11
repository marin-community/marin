# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace

import pytest
from finestore.rl.run_records import AttemptRecord, ExportedPolicy, LaunchResult, LaunchState, write_attempt
from iris.resources.state import JobState
from marin.execution.lazy import ArtifactStep, materialized_config
from marin.rl.skyrl import SkyRLRun
from marin.rl.skyrl_records import RESOLVED_LAUNCH_FILENAME

from experiments.post_training import rl_mini_scoring
from experiments.post_training.rl_mini import MiniEvaluationScore
from vendor.skyrl.marinskyrl.checkpoint_paths import LATEST_CHECKPOINT_FILE, policy_export_path


@pytest.mark.parametrize("training", ["completed", "failed", "reused"])
def test_scoring_job_drains_owned_attempts(tmp_path, monkeypatch, training):
    class RunningWatcher:
        job_id = "/fixture/coordinator/watcher"
        cancelled = False
        waited = False

        def wait(self, *, timeout, raise_on_failure):
            assert timeout == float("inf")
            self.waited = True
            return SimpleNamespace(state=JobState.SUCCEEDED)

        def cancel(self):
            self.cancelled = True

    watcher = RunningWatcher()
    submissions = []

    def submit(**job):
        submissions.append(job)
        return watcher

    monkeypatch.setattr(rl_mini_scoring, "iris_ctx", lambda: SimpleNamespace(client=SimpleNamespace(submit=submit)))
    config = {"run": {"coordinator_iris_job_id": "/fixture/coordinator" if training == "completed" else "/fixture/old"}}
    outcome = LaunchResult(state=LaunchState.SUCCEEDED)
    monkeypatch.setattr(
        rl_mini_scoring,
        "read_stored_skyrl_attempt",
        lambda _: SimpleNamespace(native=SimpleNamespace(config=config), result=outcome),
    )
    policy = ArtifactStep.adopt("checkpoints/mochi/run", "2026.12.11", str(tmp_path), kind=SkyRLRun)

    def train():
        with rl_mini_scoring.score_checkpoints_during_run((policy,), str(tmp_path), "mochi", "/fixture/coordinator"):
            (submission,) = submissions
            assert submission["resources"].device is None
            assert not watcher.cancelled
            if training == "failed":
                raise RuntimeError("training failure")

    if training == "failed":
        with pytest.raises(RuntimeError, match="training failure"):
            train()
    else:
        train()
    assert watcher.cancelled is (training != "completed")
    assert watcher.waited is (training == "completed")


def test_checkpoint_scoring_resumes_progress_and_continue_after_failed_export(tmp_path, monkeypatch):
    output = tmp_path / "run"
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    export_root = str(output / "exports")
    marker = checkpoints / LATEST_CHECKPOINT_FILE
    marker.write_text("4")
    state = output / "mini-milestones/a123"
    state.mkdir(parents=True)
    (state / "4.json").write_text('{"step": 4, "status": "succeeded"}')
    config = {
        "run": {"id": "training", "attempt_id": "a123", "coordinator_iris_job_id": "/fixture/coordinator"},
        "artifacts": {"checkpoint_root": str(checkpoints), "export_root": export_root},
        "iris": {"job_name": "fixture", "cluster": "cw-us-east-08a"},
        "inputs": {"model": {"tokenizer_uri": "org/training-tokenizer", "tokenizer_revision": "train-pin"}},
        "skyrl": {"trainer": {"max_steps": 30}},
    }
    (output / RESOLVED_LAUNCH_FILENAME).write_text(json.dumps({"config": config}))
    attempt = AttemptRecord(run_id="training", attempt_id="a123", config=config)
    write_attempt(export_root, attempt)

    attempted = []
    elapsed = iter((10, 20, 25, None))

    def new_checkpoint(_seconds):
        if (step := next(elapsed)) is None:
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
        else:
            marker.write_text(str(step))

    def export(command, **_kwargs):
        stage = int(command[command.index("--milestone-step") + 1])
        attempted.append(stage)
        assert json.loads(Path(command[command.index("--launch-config") + 1]).read_text()) == config
        return CompletedProcess(command, 2 if stage == 10 else 0)

    scored = []

    def evaluate(steps):
        configs = tuple(materialized_config(step, str(tmp_path)) for step in steps)
        scored.extend(configs)
        job = configs[0]
        if job.rl_attempt.step == 20:
            pooled = 0.8
        elif job.model.tokenizer_revision == "terminal-pin":
            pooled = 0.5
        else:
            pooled = None
        scored_trials = 3 if pooled is not None else 2
        return {"gpqa-diamond": MiniEvaluationScore("test", "accuracy", 0.8, scored_trials, 3, 3)}, pooled

    monkeypatch.setattr(rl_mini_scoring, "sleep", new_checkpoint)
    monkeypatch.setattr(rl_mini_scoring, "run_skyrl_cpu", export)
    monkeypatch.setattr(rl_mini_scoring, "run_mini_lite", evaluate)
    rl_mini_scoring.watch_checkpoints(str(output), "mochi", "/fixture/coordinator")

    assert attempted == [10, 20, 25]
    assert [job.rl_attempt.step for job in scored] == [20, 20, 25, 25, 25, 25]
    for index, job in enumerate(scored):
        step = job.rl_attempt.step
        expected_root = export_root if index >= 4 else str(state / "exports")
        assert job.model.location == policy_export_path(expected_root, step)
        assert job.model.tokenizer_revision == ("terminal-pin" if index >= 4 else "train-pin")
        assert job.federated_cluster == "cw-us-east-08a"
        assert job.rl_attempt.model_dump() == {"run_id": "training", "attempt_id": "a123", "step": step}
    assert {p.name: json.loads(p.read_text())["status"] for p in state.glob("*.json")} == {
        "4.json": "succeeded",
        "10.json": "failed",
        "20.json": "succeeded",
        "25.json": "succeeded",
    }
    result = json.loads((state / "25.json").read_text())
    assert result["export_path"] == policy_export_path(export_root, 25)
    assert result["scores"]["gpqa-diamond"]["n_scored"] == 3
    assert result["pooled_score"] == 0.5
    assert json.loads((state.parent / "best.json").read_text()) == {
        "step": 20,
        "attempt_id": "a123",
        "pooled_score": 0.8,
        "export_path": str(state / "exports/global_step_20/policy"),
    }
