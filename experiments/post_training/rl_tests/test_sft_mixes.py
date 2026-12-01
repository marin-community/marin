# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from dataclasses import replace

import draccus
import pytest
from levanter.data.text.datasets import DatasetComponent, LmDataConfig
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, materialized_config

from experiments.post_training.mochi_sft import MOCHI_SFT_OUTPUT_PREFIX, V10_1_262K_176NODE
from experiments.post_training.sft_mixes import V10_1
from experiments.post_training.snowball_sft import V10_1_262K_32NODE

MOCHI_START_STEP = 393491


@pytest.mark.parametrize("model", ["mochi", "snowball"])
def test_sealed_mix_presets_train_their_update_budget_on_the_pinned_manifest(
    model, tmp_path, monkeypatch, mochi_sft_presets
):
    data = LmDataConfig(
        tokenizer=V10_1.tokenizer,
        components={"v10": DatasetComponent(cache_dir="/regional/v10", flat_cache=True)},
        train_weights={"v10": 1.0},
        auto_build_caches=False,
    )
    contents = json.dumps(draccus.encode(data)).encode()
    (tmp_path / V10_1.file).write_bytes(contents)
    source = ArtifactStep.adopt(V10_1.step.name, V10_1.step.version, str(tmp_path), kind=Artifact, read_only=True)
    mix = replace(V10_1, step=source, sha256=hashlib.sha256(contents).hexdigest())
    preset = V10_1_262K_176NODE if model == "mochi" else V10_1_262K_32NODE
    exported = replace(preset, recipe=replace(preset.recipe, prepared_data=mix)).model()
    [training] = [step for step in (exported.step, *exported.step.deps) if source in step.deps]
    config = materialized_config(training, str(tmp_path / "outputs"))

    if model == "mochi":
        # The restored checkpoint sets the mixture clock; the decay covers the final 10% of 524 updates.
        assert config.stop_step == config.trainer.trainer.num_train_steps == MOCHI_START_STEP + 524
        assert config.data.mixture_start_step == MOCHI_START_STEP
        assert config.optimizer.decay == 52
        assert exported.step.output_path_prefix == MOCHI_SFT_OUTPUT_PREFIX
        train_config = config
    else:
        train_config = config.train_config
        assert train_config.trainer.num_train_steps == 360
    assert train_config.data.components == data.components
