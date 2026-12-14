# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the native weight-publication check inside the SkyRL Ray lifecycle."""

import json
from pathlib import Path

import ray
from marinskyrl.runtime_options import RayTeardownOwner
from omegaconf import DictConfig
from rigging.filesystem.storage_path import StoragePath
from skyrl_train.entrypoints.main_base import run_ray_driver

from experiments.post_training.mochi_levanter.sync_benchmark import Capture, run_sync_benchmark

LEARNER_PYTHON = str(Path(__file__).resolve().parents[3] / ".levanter/bin/python")


def run_attempt(cfg: DictConfig, *, output: StoragePath, capture: Capture | None = None) -> None:
    """Write an attempt receipt only after the native ranks have shut down cleanly."""
    results = run_sync_benchmark(
        cfg, learner_python=LEARNER_PYTHON, measurements=output.parent / "measurements.json", capture=capture
    )
    output.write_text(json.dumps(results, allow_nan=False))


@ray.remote(num_cpus=1, max_retries=0, max_calls=1)
def measure(cfg: DictConfig, *, ray_teardown_owner: RayTeardownOwner) -> None:
    output = StoragePath(cfg.trainer.export_path) / cfg.runtime.attempt_id / "publication.json"
    run_attempt(cfg, output=output)


def run(cfg: DictConfig) -> None:
    run_ray_driver(cfg, measure, failure_message="Levanter weight publication failed")
