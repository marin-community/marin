# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.post_training.drafting import dspark_sft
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


def test_recipe_rejects_a_tap_at_or_past_the_final_layer(tmp_path):
    recipe, _ = dspark_sft._resolve_recipe(_mochi_recipe(tmp_path, feature_taps=[2, 24, 48]), None, str(tmp_path))
    with pytest.raises(ValueError, match="final pre-norm"):
        recipe.training_recipe()
