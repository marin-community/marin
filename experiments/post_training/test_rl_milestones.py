# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace

from finestore.rl.run_records import AttemptRecord, write_attempt
from marin.execution.lazy import ArtifactStep, materialized_config
from marin.rl.skyrl import SkyRLRun
from marin.rl.skyrl_records import RESOLVED_LAUNCH_FILENAME, TERMINAL_RECEIPT_FILENAME

from experiments.post_training import rl_milestones
from vendor.skyrl.marinskyrl.checkpoint_paths import LATEST_CHECKPOINT_FILE, policy_export_path


def test_milestone_child_is_cancelled_before_terminal_scoring_if_still_running(tmp_path, monkeypatch):
    class RunningWatcher:
        job_id = "/fixture/coordinator/watcher"
        cancelled = False

        def wait(self, *, timeout):
            assert 0 < timeout < float("inf")
            raise TimeoutError

        def cancel(self):
            self.cancelled = True

    watcher = RunningWatcher()
    submissions = []

    def submit(**job):
        submissions.append(job)
        return watcher

    monkeypatch.setattr(rl_milestones, "iris_ctx", lambda: SimpleNamespace(client=SimpleNamespace(submit=submit)))
    training = ArtifactStep.adopt("checkpoints/mochi/run", "2026.12.11", str(tmp_path), kind=SkyRLRun)
    with rl_milestones.score_milestones((training,), str(tmp_path), "mochi", "/fixture/coordinator"):
        (submission,) = submissions
        assert submission["resources"].device is None
        assert not watcher.cancelled
    assert watcher.cancelled


def test_milestones_resume_progress_and_continue_after_failed_export(tmp_path, monkeypatch):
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
    write_attempt(export_root, AttemptRecord(run_id="training", attempt_id="a123", config=config))

    attempted = []
    elapsed = iter((10, 20, None))

    def new_checkpoint(_seconds):
        if (step := next(elapsed)) is None:
            (output / TERMINAL_RECEIPT_FILENAME).write_text("{}")
        else:
            marker.write_text(str(step))

    def export(command, **_kwargs):
        stage = int(command[command.index("--milestone-step") + 1])
        attempted.append(stage)
        assert json.loads(Path(command[command.index("--launch-config") + 1]).read_text()) == config
        return CompletedProcess(command, 2 if stage == 10 else 0)

    scored = []

    def evaluate(*steps):
        scored.extend(materialized_config(step, str(tmp_path)) for step in steps)
        marker.write_text("30")

    monkeypatch.setattr(rl_milestones, "sleep", new_checkpoint)
    monkeypatch.setattr(rl_milestones, "run_skyrl_cpu", export)
    monkeypatch.setattr(rl_milestones, "run", evaluate)
    rl_milestones.watch_milestones(str(output), "mochi", "/fixture/coordinator")

    assert attempted == [10, 20]
    assert len(scored) == 2
    for job in scored:
        assert job.model.location == policy_export_path(str(state / "exports"), 20)
        assert job.model.tokenizer_revision == "train-pin"
        assert job.federated_cluster == "cw-us-east-08a"
        assert job.rl_attempt.model_dump() == {"run_id": "training", "attempt_id": "a123", "step": 20}
    assert {p.name: json.loads(p.read_text())["status"] for p in state.glob("*.json")} == {
        "4.json": "succeeded",
        "10.json": "failed",
        "20.json": "succeeded",
    }
