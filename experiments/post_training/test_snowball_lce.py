# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The #8977 long-context extension presets keep their protocol when only the mixture varies."""

import dataclasses

import pytest
from levanter.models.snowball import SnowballConfig
from marin.execution.lazy import ArtifactStep

from experiments.post_training.snowball_sft import (
    LCE_MIX_262K_16NODE,
    LCE_RESOURCES,
    SNOWBALL_LCE_SMOKE,
    SNOWBALL_SFT,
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


def test_lr_schedule_decays_linearly_from_the_cooldown_learning_rate_to_the_floor():
    spec = LCE_MIX_262K_16NODE.recipe
    schedule = spec.optimizer.lr_scheduler(spec.num_train_steps)
    start, floor = schedule(0), schedule(spec.num_train_steps)
    assert start == pytest.approx(0.000264)
    assert floor == pytest.approx(start * spec.optimizer.min_lr_ratio)
    assert floor == pytest.approx(5.28e-5)
    # Linear over the whole extension: the halfway point sits halfway between, with no warmup ramp.
    assert schedule(spec.num_train_steps // 2) == pytest.approx((start + floor) / 2)
    assert [schedule(step) for step in range(0, spec.num_train_steps, 100)] == sorted(
        [schedule(step) for step in range(0, spec.num_train_steps, 100)], reverse=True
    )


def test_extension_is_1000_updates_of_67_1b_tokens():
    spec = LCE_MIX_262K_16NODE.recipe
    assert (spec.num_train_steps, spec.seq_len, spec.batch_size) == (1_000, 262_144, 256)
    tokens = spec.num_train_steps * spec.batch_size * spec.seq_len
    assert tokens / 1e9 == pytest.approx(67.108864)


def test_h100_placement_keeps_the_packed_snowball_sequence_per_device():
    spec = LCE_MIX_262K_16NODE.recipe
    devices = LCE_RESOURCES.device.count * LCE_RESOURCES.replicas
    ici, dcn = spec.mesh.axis_shapes(devices, LCE_RESOURCES.replicas)
    assert devices == 128
    assert ici["context"] == 8
    assert dcn["data"] == 16
    assert spec.seq_len // ici["context"] == 32_768
    # The microbatch the mesh implies must divide the update's batch exactly.
    batch_shards = dcn["data"] * ici["expert"]
    assert spec.batch_size % (batch_shards * spec.per_device_parallelism) == 0


def test_only_the_extension_overrides_the_checkpoint_architecture():
    # A 65K export carries the attention scale and context window it was trained at.
    checkpoint = SnowballConfig(qk_mult=1.5703274004183786, max_seq_len=65_536)
    extension = LCE_MIX_262K_16NODE.recipe
    reloaded = extension.snowball_arch_override.apply(checkpoint)
    assert (reloaded.qk_mult, reloaded.max_seq_len) == (1.75, 262_144)
    assert (reloaded.hidden_dim, reloaded.num_layers) == (checkpoint.hidden_dim, checkpoint.num_layers)

    # Every other Snowball preset keeps the architecture its checkpoint was exported with.
    extensions = [preset for preset in SNOWBALL_SFT if preset.name.startswith("snowball-lce")]
    supervised = [preset for preset in SNOWBALL_SFT if not preset.name.startswith("snowball-lce")]
    assert {preset.name for preset in extensions} == {"snowball-lce-mix-262k-16node", "snowball-lce-smoke-262k-16node"}
    assert supervised
    assert all(preset.recipe.snowball_arch_override == extension.snowball_arch_override for preset in extensions)
    assert all(preset.recipe.snowball_arch_override is None for preset in supervised)
