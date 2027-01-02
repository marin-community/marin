# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import draccus
import pytest
from marin.execution.lazy import artifact_identity

from experiments.post_training.drafting import dspark_sft, mochi
from experiments.post_training.drafting.dspark_recipe import MOCHI_STEP_400407


def _mochi_recipe(tmp_path, **overrides) -> str:
    recipe = {
        "teacher": {
            "family": "mochi",
            "source": MOCHI_STEP_400407.source,
            "tokenizer_source": MOCHI_STEP_400407.tokenizer_source,
            "artifact_version": MOCHI_STEP_400407.artifact_version,
        },
        "data": "s3://bucket/mix/2026.11.24",
        "max_steps": 3,
        "teacher_replicas": 8,
        "trainer_ranks": 1,
        "draft_layers": 1,
        "draft_intermediate_size": 4096,
        **overrides,
    }
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe))
    return str(path)


def test_recipe_taps_default_to_the_family_and_accept_an_override(tmp_path):
    default, _ = dspark_sft._resolve_recipe(_mochi_recipe(tmp_path), None, str(tmp_path))
    assert default.training_recipe().extraction_taps == (2, 24, 45, 48)

    five, _ = dspark_sft._resolve_recipe(_mochi_recipe(tmp_path, feature_taps=[2, 12, 24, 36, 45]), None, str(tmp_path))
    # The final layer stays the distillation target after the chosen feature taps.
    assert five.training_recipe().extraction_taps == (2, 12, 24, 36, 45, 48)


def test_an_empty_tap_list_is_rejected_rather_than_replaced_by_the_defaults(tmp_path):
    recipe, _ = dspark_sft._resolve_recipe(_mochi_recipe(tmp_path, feature_taps=[]), None, str(tmp_path))

    with pytest.raises(ValueError):
        recipe.training_recipe()


def test_a_json_recipe_on_the_50m_mix_reuses_the_preset_prefill_and_trains_its_own_checkpoint(tmp_path):
    prefix = str(tmp_path)
    preset, preset_mix = dspark_sft._resolve_recipe(None, "mochi-agentic-50m", prefix)
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(draccus.encode(replace(preset, max_steps=1_000))))
    custom, custom_mix = dspark_sft._resolve_recipe(str(path), None, prefix)
    teacher = dspark_sft._teacher_artifact(preset.teacher)

    def bound(config, mix):
        prepared, draft = dspark_sft.artifacts(config, teacher=teacher, mix=mix)
        recipe = mochi.cached_recipe(config.training_recipe(), config.mochi_sample)
        key = mochi.activation_cache_key(artifact_identity(teacher), prepared, recipe, config.mochi_sample)
        return artifact_identity(prepared), key, draft

    preset_prepared, preset_key, preset_draft = bound(preset, preset_mix)
    custom_prepared, custom_key, custom_draft = bound(custom, custom_mix)

    assert (custom_prepared, custom_key) == (preset_prepared, preset_key)
    assert custom_draft.version == preset_draft.version
    assert custom_draft.fingerprint() != preset_draft.fingerprint()
