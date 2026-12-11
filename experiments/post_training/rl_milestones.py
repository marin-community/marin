# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score retained RL checkpoints at the rate the mini completes."""

import argparse
import json
import logging
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from time import sleep

from evalrecords.records import RLAttemptRef
from finestore.rl.run_records import AttemptRecord, LaunchState
from iris.client.client import Job, iris_ctx
from iris.cluster.types import Entrypoint, ResourceSpec
from iris.rpc import job_pb2
from marin.execution.fingerprint import fingerprint_hash
from marin.execution.lazy import ArtifactStep, run
from marin.rl.skyrl import ArtifactHfModel, SkyRLRun, run_skyrl_cpu, skyrl_cpu_command
from marin.rl.skyrl_records import TERMINAL_RECEIPT_FILENAME, read_stored_skyrl_attempt
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.rl_mini import MINI_VERSION, mini_steps
from vendor.skyrl.marinskyrl.checkpoint_paths import LATEST_CHECKPOINT_FILE, policy_export_path

_POLL_SECONDS = 60
_STATE_DIRECTORY = "mini-milestones"
_TERMINAL_STATES = (LaunchState.SUCCEEDED, LaunchState.FAILED)
logger = logging.getLogger(__name__)


@contextmanager
def score_milestones(
    runs: Sequence[ArtifactStep[SkyRLRun]], prefix: str, model_family: str, coordinator: str
) -> Iterator[None]:
    """Run one milestone evaluator beside each training artifact."""
    jobs: list[Job] = []
    try:
        for step in runs:
            output = step.path(prefix)
            key = fingerprint_hash(output)[:12]
            jobs.append(
                iris_ctx().client.submit(
                    name=f"mini-milestones-{key}",
                    entrypoint=Entrypoint.from_command("python", "-m", __name__, output, model_family, coordinator),
                    resources=ResourceSpec(cpu=4, memory="16GB", disk="64GB"),
                    priority_band=job_pb2.PRIORITY_BAND_BATCH,
                    container_profile=job_pb2.CONTAINER_PROFILE_PRIVILEGED,
                )
            )
        yield
    except BaseException:
        for job in jobs:
            try:
                job.cancel()
            except Exception:
                logger.exception("Could not cancel milestone evaluator %s", job.job_id)
        raise
    for job in jobs:
        try:
            job.wait(timeout=float("inf"))
        except Exception:
            logger.exception("Milestone evaluator %s failed", job.job_id)


def _score_checkpoint(attempt: AttemptRecord, state: StoragePath, model_family: str, step: int) -> None:
    config = attempt.native.config
    export_root = str(state / "exports")
    # Give conversion jobs their own artifacts even when training ends at the same step.
    config = {
        **config,
        "artifacts": {**config["artifacts"], "attempts_root": str(state / "export-attempts")},
        "iris": {**config["iris"], "job_name": f"{config['iris']['job_name']}-mini"},
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8") as training:
        json.dump(config, training)
        training.flush()
        command = skyrl_cpu_command(
            "python",
            "-m",
            "cloud.iris.export_hf_checkpoint",
            "--launch-config",
            training.name,
            "--milestone-step",
            str(step),
            "--export_path",
            export_root,
        )
        run_skyrl_cpu(command, stream_stderr=True).check_returncode()
    model = config["inputs"]["model"]
    policy = ArtifactStep.adopt(
        f"mini-milestones/{attempt.attempt_id}/{step}",
        MINI_VERSION,
        policy_export_path(export_root, step),
        read_only=True,
    )
    source = ArtifactHfModel(
        policy,
        tokenizer_uri=model.get("tokenizer_uri"),
        tokenizer_revision=model.get("tokenizer_revision"),
        relative_path="",
    )
    reference = RLAttemptRef(run_id=attempt.run_id, attempt_id=attempt.attempt_id, step=step)
    steps = mini_steps(source, model_family, "lite", rl_attempt=reference, federated_cluster=config["iris"]["cluster"])
    run(*(replace(step, output_path_prefix=str(state)) for step in steps))


def watch_milestones(output: str, model_family: str, coordinator: str) -> None:
    """Score newer committed checkpoints until the native attempt ends."""
    output_path = StoragePath(output)
    state = None
    latest_attempted = 0
    while True:
        if (output_path / TERMINAL_RECEIPT_FILENAME).exists():
            return
        attempt = read_stored_skyrl_attempt(output)
        if attempt is None or attempt.native.config["run"].get("coordinator_iris_job_id") != coordinator:
            sleep(_POLL_SECONDS)
            continue
        if attempt.result is not None and attempt.result.state in _TERMINAL_STATES:
            return
        if state is None or state.name != attempt.attempt_id:
            state = output_path / _STATE_DIRECTORY / attempt.attempt_id
            state.mkdirs()
            latest_attempted = max(
                (int(path.name.removesuffix(".json")) for path in (state / "[0-9]*.json").glob()), default=0
            )
        config = attempt.native.config
        try:
            latest = int((StoragePath(config["artifacts"]["checkpoint_root"]) / LATEST_CHECKPOINT_FILE).read_text())
        except FileNotFoundError:
            latest = 0
        if latest <= max(latest_attempted, attempt.resumed_step or 0) or latest == config["skyrl"]["trainer"].get(
            "max_steps"
        ):
            sleep(_POLL_SECONDS)
            continue
        status = "succeeded"
        try:
            _score_checkpoint(attempt, state, model_family, latest)
        except Exception:
            logger.exception("Milestone evaluation failed at step %s", latest)
            status = "failed"
        (state / f"{latest}.json").write_text(json.dumps({"step": latest, "status": status}))
        latest_attempted = latest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("model_family")
    parser.add_argument("coordinator")
    args = parser.parse_args()
    configure_coreweave_s3()
    watch_milestones(args.output, args.model_family, args.coordinator)


if __name__ == "__main__":
    main()
