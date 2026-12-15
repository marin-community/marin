# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Capture long Mochi rollout groups under the verified step-400407 policy."""

import ray
from marinskyrl.runtime_options import RayTeardownOwner
from omegaconf import DictConfig
from rigging.filesystem.storage_path import StoragePath
from skyrl_train.entrypoints.main_base import run_ray_driver

from experiments.post_training.mochi_assets import MOCHI_EXPORT_ID
from experiments.post_training.mochi_levanter.replay_capture import capture_long_replay
from experiments.post_training.mochi_levanter.sync_driver import LEARNER_PYTHON, run_attempt
from experiments.post_training.mochi_levanter.validation import validate_capture


@ray.remote(num_cpus=1, max_retries=0, max_calls=1)
def capture(cfg: DictConfig, *, ray_teardown_owner: RayTeardownOwner) -> None:
    root = StoragePath(cfg.trainer.export_path) / cfg.runtime.attempt_id
    validate_capture(cfg)
    sampling = cfg.generator.sampling_params

    async def archive(client, policy_step: int) -> dict:
        return await capture_long_replay(
            client,
            learner_python=LEARNER_PYTHON,
            archive_path=str(root / "replay.npz"),
            policy_step=policy_step,
            export_id=MOCHI_EXPORT_ID,
            top_k=int(sampling.logprobs),
        )

    run_attempt(cfg, output=root / "capture.json", capture=archive)


def run(cfg: DictConfig) -> None:
    run_ray_driver(cfg, capture, failure_message="Levanter long rollout capture failed")
