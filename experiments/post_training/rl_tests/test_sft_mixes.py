# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import draccus
from levanter.data.text.datasets import LmDataConfig
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, materialized_config

from experiments.post_training.mochi_sft import V10_1_262K_176NODE
from experiments.post_training.sft_mixes import V10_1

MOCHI_START_STEP = 393491


def test_mochi_prepared_mix_trains_its_update_budget_from_the_restored_step(tmp_path, mochi_sft_presets):
    # A manifest defines no epoch: the update budget must set the schedule horizon, and the mixture
    # clock must start at the restored checkpoint step rather than 0.
    (tmp_path / V10_1.file).write_text(json.dumps(draccus.encode(LmDataConfig(tokenizer=V10_1.tokenizer))))
    source = ArtifactStep.adopt(V10_1.step.name, V10_1.step.version, str(tmp_path), kind=Artifact, read_only=True)
    preset = V10_1_262K_176NODE
    exported = replace(preset, recipe=replace(preset.recipe, prepared_data=replace(V10_1, step=source))).model()
    [training] = [step for step in (exported.step, *exported.step.deps) if source in step.deps]
    config = materialized_config(training, str(tmp_path / "outputs"))

    assert config.stop_step == config.trainer.trainer.num_train_steps == MOCHI_START_STEP + 524
    assert config.data.mixture_start_step == MOCHI_START_STEP
