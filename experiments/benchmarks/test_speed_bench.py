# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import click
import pytest
from rigging.filesystem.storage_path import StoragePath

from experiments.benchmarks import speed_bench
from experiments.benchmarks.speed_bench import (
    SETTINGS_FILE,
    Sampling,
    baseline_settings,
    resolved_target,
    reuse_baseline,
)
from experiments.evaluation.models import models

SAMPLING = Sampling(concurrency=32, max_output_tokens=16384, temperature=1.0)


def _settings(model_name, model, checkpoint):
    return baseline_settings(
        model_name, model, checkpoint, accelerator="GB200x4", sampling=SAMPLING, inference_build={"backend": "vllm"}
    )


def _earlier_run(tmp_path, settings) -> StoragePath:
    run = tmp_path / "earlier"
    run.mkdir()
    (run / SETTINGS_FILE).write_text(json.dumps(settings))
    return StoragePath(str(run))


def test_a_baseline_is_refused_after_the_hub_branch_moves_to_a_new_revision(tmp_path, monkeypatch):
    heads = iter(["a" * 40, "b" * 40])
    monkeypatch.setattr(speed_bench, "prepare_model", lambda model: replace(model, revision=next(heads)))
    entry = models()["qwen3-8b"]
    assert entry.revision is None
    earlier = _earlier_run(tmp_path, _settings("qwen3-8b", *resolved_target(entry)))

    with pytest.raises(click.BadParameter, match="baseline_model"):
        reuse_baseline(earlier, _settings("qwen3-8b", *resolved_target(entry)), tmp_path / "scratch")


def test_a_baseline_is_refused_after_its_object_store_checkpoint_is_rewritten(tmp_path, monkeypatch):
    monkeypatch.setattr(speed_bench, "prepare_model", lambda model: model)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"step 1")
    entry = replace(models()["qwen3-8b"], location=f"file://{checkpoint}")
    earlier = _earlier_run(tmp_path, _settings("qwen3-8b", *resolved_target(entry)))

    (checkpoint / "model.safetensors").write_bytes(b"step 2, longer")

    with pytest.raises(click.BadParameter, match="checkpoint_digest"):
        reuse_baseline(earlier, _settings("qwen3-8b", *resolved_target(entry)), tmp_path / "scratch")
