# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The #8977 long-context extension presets keep their protocol when only the mixture varies."""

import dataclasses

import pytest
from marin.execution.lazy import ArtifactStep

from experiments.post_training.snowball_sft import (
    LCE_BATCH_SIZE,
    LCE_MIX_262K_16NODE,
    LCE_NODES,
    LCE_RESOURCES,
    LCE_SEQ_LEN,
    LCE_STEPS,
    SNOWBALL_LCE_SMOKE,
    snowball_lce_spec,
)
from experiments.sft.launcher import PreparedData, SFTSpec

_TOKENIZER = "s3://marin-us-east-02a/marin/grug_sft/tokenizer/2026.09.18"
_MIX_A = PreparedData(ArtifactStep.adopt("documents/mix-a", "2026.12.22", "s3://bucket/mix-a"), "data.json", _TOKENIZER)
_MIX_B = PreparedData(ArtifactStep.adopt("documents/mix-b", "2026.12.22", "s3://bucket/mix-b"), "data.json", _TOKENIZER)


def _spec(data: PreparedData) -> SFTSpec:
    # The smoke preset's start model stands in for the step-156,000 export, which is unpublished.
    return snowball_lce_spec(
        SNOWBALL_LCE_SMOKE.recipe.model, data, name=f"checkpoints/snowball/{data.step.name}", version="2026.12.22.1"
    )


def test_arms_differ_only_in_data():
    control, treatment = _spec(_MIX_A), _spec(_MIX_B)
    differing = {
        field.name
        for field in dataclasses.fields(SFTSpec)
        if getattr(control, field.name) != getattr(treatment, field.name)
    }
    assert differing == {"name", "prepared_data"}
    assert control.prepared_data.step is not treatment.prepared_data.step
    # The mixture's own tokenizer drives the model's, so a shared tokenizer keeps the models identical.
    assert control.model == treatment.model


def test_262k_geometry_uses_the_packed_snowball_placement():
    spec = LCE_MIX_262K_16NODE.recipe
    devices = LCE_RESOURCES.device.count * LCE_RESOURCES.replicas
    assert devices == LCE_NODES * 8
    ici, dcn = spec.mesh.axis_shapes(devices, LCE_RESOURCES.replicas)
    assert ici["context"] == 8
    assert dcn["data"] == LCE_NODES
    # Every device holds one 32K position slice of two sequences.
    assert spec.seq_len // ici["context"] == 32_768
    batch_shards = dcn["data"] * ici["expert"]
    assert spec.batch_size % (batch_shards * spec.per_device_parallelism) == 0
    assert spec.num_train_steps * spec.batch_size * spec.seq_len == 67_108_864_000


def test_schedule_joins_the_65k_cooldown_and_decays_to_the_floor():
    optimizer = LCE_MIX_262K_16NODE.recipe.optimizer
    assert LCE_STEPS * LCE_BATCH_SIZE * LCE_SEQ_LEN == 67_108_864_000
    assert optimizer.learning_rate == pytest.approx(0.000264)
    assert optimizer.learning_rate * optimizer.min_lr_ratio == pytest.approx(5.28e-5)
    assert optimizer.adam_lr * (13 / 3) == pytest.approx(optimizer.learning_rate)
    assert optimizer.lr_schedule == "linear"
    assert optimizer.warmup == 0.0
    # The May Recipe's epsilon for the resumed run, and no gradient clipping.
    assert optimizer.epsilon == pytest.approx(3.8339433005718795e-15)
    assert optimizer.max_grad_norm is None
