# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score retained RL checkpoints at the rate the mini completes."""

import argparse
import json
import logging
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, replace
from time import monotonic, sleep

from evalrecords.records import RLAttemptRef
from finestore.rl.run_records import AttemptRecord, ExportedPolicy, LaunchState
from iris.client.client import Job, iris_ctx
from iris.cluster.types import Entrypoint, ResourceSpec
from iris.resources.state import JobState
from iris.rpc import job_pb2
from marin.execution.fingerprint import fingerprint_hash
from marin.execution.lazy import ArtifactStep
from marin.rl.skyrl import ArtifactHfModel, SkyRLRun, run_skyrl_cpu, skyrl_cpu_command
from marin.rl.skyrl_records import read_stored_skyrl_attempt
from rigging.filesystem.conditional_object import ConditionalWriteError, conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.rl_mini import MINI_VERSION, mini_steps, run_mini_lite
from vendor.skyrl.marinskyrl.checkpoint_paths import LATEST_CHECKPOINT_FILE, milestone_path, policy_export_path

_POLL_SECONDS = 60
_TERMINAL_STATES = (LaunchState.SUCCEEDED, LaunchState.FAILED)
logger = logging.getLogger(__name__)


def _cancel(job: Job) -> None:
    try:
        job.cancel()
    except Exception:
        logger.exception("Could not cancel checkpoint evaluator %s", job.job_id)


@contextmanager
def score_checkpoints_during_run(
    runs: Sequence[ArtifactStep[SkyRLRun]], prefix: str, model_family: str, coordinator: str
) -> Iterator[None]:
    """Run one checkpoint evaluator beside each training artifact."""
    jobs: list[tuple[str, Job]] = []
    try:
        for step in runs:
            output = step.path(prefix)
            key = fingerprint_hash(output)[:12]
            jobs.append(
                (
                    output,
                    iris_ctx().client.submit(
                        name=f"mini-scoring-{key}",
                        entrypoint=Entrypoint.from_command("python", "-m", __name__, output, model_family, coordinator),
                        resources=ResourceSpec(cpu=4, memory="16GB", disk="64GB"),
                        priority_band=job_pb2.PRIORITY_BAND_BATCH,
                        container_profile=job_pb2.CONTAINER_PROFILE_PRIVILEGED,
                    ),
                )
            )
        yield
        for output, job in jobs:
            attempt = read_stored_skyrl_attempt(output)
            if (
                attempt is None
                or attempt.native.config["run"].get("coordinator_iris_job_id") != coordinator
                or attempt.result is None
                or attempt.result.state not in _TERMINAL_STATES
            ):
                _cancel(job)
                continue
            result = job.wait(timeout=float("inf"), raise_on_failure=False)
            if result.state is not JobState.SUCCEEDED:
                logger.warning("Checkpoint evaluator %s ended in %s", job.job_id, result.state.name)
                _repair_best(milestone_path(attempt.native.config["artifacts"]["export_root"], attempt.attempt_id))
    except BaseException:
        for _, job in jobs:
            _cancel(job)
        raise


def _publish_best(path: StoragePath, candidate: dict) -> None:
    if candidate.get("pooled_score") is None:
        return
    choice = {name: candidate[name] for name in ("step", "attempt_id", "export_path", "pooled_score")}
    pointer = conditional_object(str(path))
    while True:
        current = pointer.read()
        if current is not None:
            best = json.loads(current.data)
            if (best["pooled_score"], -best["step"]) >= (choice["pooled_score"], -choice["step"]):
                return
        try:
            pointer.write(json.dumps(choice).encode(), expected_version=current.version if current else None)
        except ConditionalWriteError:
            continue
        return


def _repair_best(state: StoragePath) -> None:
    for receipt in (state.parent / "*" / "[0-9]*.json").glob():
        _publish_best(state.parent / "best.json", json.loads(receipt.read_text()))


def _write_round(path: StoragePath, candidate: dict) -> dict:
    receipt = conditional_object(str(path))
    while True:
        current = receipt.read()
        if current is not None:
            previous = json.loads(current.data)
            if previous.get("pooled_score") is not None or candidate.get("pooled_score") is None:
                return previous
        try:
            receipt.write(json.dumps(candidate).encode(), expected_version=current.version if current else None)
        except ConditionalWriteError:
            continue
        return candidate


def _export_checkpoint(attempt: AttemptRecord, state: StoragePath, step: int) -> None:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8") as training:
        json.dump(attempt.native.config, training)
        training.flush()
        command = skyrl_cpu_command(
            "python",
            "-m",
            "cloud.iris.export_hf_checkpoint",
            "--launch-config",
            training.name,
            "--milestone-step",
            str(step),
        )
        run_skyrl_cpu(command, stream_stderr=True).check_returncode()


def _score_checkpoint(
    attempt: AttemptRecord, state: StoragePath, model_family: str, step: int, terminal_export: ExportedPolicy | None
) -> dict:
    started = monotonic()
    config = attempt.native.config
    if terminal_export is None:
        _export_checkpoint(attempt, state, step)
        model = config["inputs"]["model"]
        export_path = policy_export_path(str(state / "exports"), step)
        tokenizer_uri, tokenizer_revision = model.get("tokenizer_uri"), model.get("tokenizer_revision")
    else:
        export_path = terminal_export.policy_export_uri
        tokenizer_uri, tokenizer_revision = terminal_export.tokenizer_uri, terminal_export.tokenizer_revision
    policy = ArtifactStep.adopt(
        f"mini-milestones/{attempt.attempt_id}/{step}",
        MINI_VERSION,
        export_path,
        read_only=True,
    )
    source = ArtifactHfModel(
        policy,
        tokenizer_uri=tokenizer_uri,
        tokenizer_revision=tokenizer_revision,
        relative_path="",
    )
    reference = RLAttemptRef(run_id=attempt.run_id, attempt_id=attempt.attempt_id, step=step)
    steps = mini_steps(source, model_family, "lite", rl_attempt=reference, federated_cluster=config["iris"]["cluster"])
    scores, pooled = run_mini_lite(tuple(replace(step, output_path_prefix=str(state)) for step in steps))
    return {
        "step": step,
        "attempt_id": attempt.attempt_id,
        "status": "succeeded" if pooled is not None else "incomplete",
        "export_path": export_path,
        "pooled_score": pooled,
        "scores": {name: asdict(score) for name, score in scores.items()},
        "seconds": monotonic() - started,
    }


def watch_checkpoints(output: str, model_family: str, coordinator: str) -> None:
    """Score newer committed checkpoints until the native attempt ends."""
    state = None
    latest_attempted = 0
    while True:
        attempt = read_stored_skyrl_attempt(output)
        if attempt is None or attempt.native.config["run"].get("coordinator_iris_job_id") != coordinator:
            sleep(_POLL_SECONDS)
            continue
        outcome = attempt.result
        terminal = outcome is not None and outcome.state in _TERMINAL_STATES
        terminal_export = outcome.model if outcome is not None and outcome.state is LaunchState.SUCCEEDED else None
        if state is None or state.name != attempt.attempt_id:
            state = milestone_path(attempt.native.config["artifacts"]["export_root"], attempt.attempt_id)
            state.mkdirs()
            _repair_best(state)
            latest_attempted = max(
                (int(path.name.removesuffix(".json")) for path in (state / "[0-9]*.json").glob()), default=0
            )
        if terminal and terminal_export is None:
            return
        config = attempt.native.config
        if terminal_export is not None:
            latest = terminal_export.global_step
            receipt_path = state / f"{latest}.json"
            if receipt_path.exists() and json.loads(receipt_path.read_text()).get("pooled_score") is not None:
                return
        else:
            marker = StoragePath(config["artifacts"]["checkpoint_root"]) / LATEST_CHECKPOINT_FILE
            try:
                latest = int(marker.read_text())
            except FileNotFoundError:
                latest = 0
            if latest == config["skyrl"]["trainer"].get("max_steps"):
                latest = 0
        if not terminal and latest <= max(latest_attempted, attempt.resumed_step or 0):
            sleep(_POLL_SECONDS)
            continue
        try:
            result = _score_checkpoint(attempt, state, model_family, latest, terminal_export)
        except Exception:
            logger.exception("Checkpoint evaluation failed at step %s", latest)
            result = {"step": latest, "attempt_id": attempt.attempt_id, "status": "failed"}
        result = _write_round(state / f"{latest}.json", result)
        _publish_best(state.parent / "best.json", result)
        if terminal:
            return
        latest_attempted = latest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("model_family")
    parser.add_argument("coordinator")
    args = parser.parse_args()
    configure_coreweave_s3()
    watch_checkpoints(args.output, args.model_family, args.coordinator)


if __name__ == "__main__":
    main()
