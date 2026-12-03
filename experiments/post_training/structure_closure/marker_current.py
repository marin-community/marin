# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Smoke marker-credit RL on the same maintained runtime as the FTPO arm."""

import os
from dataclasses import replace

from skyrlrecipe import RecipePatch

from experiments.post_training import rl
from experiments.post_training.rl_presets import Recipe
from experiments.post_training.structure_closure.configuration import closure_config, closure_layout
from experiments.post_training.structure_closure.launch import CLOSURE, CLOSURE_FTPO

document = closure_config().to_skyrl()
document["config_groups"]["algorithm_recipe"] = "grpo"
algorithm = document["trainer"]["algorithm"]
algorithm.pop("ftpo")
algorithm.update(policy_loss_type="regular", advantage_estimator="reward", advantage_batch_normalize=True)
document["trainer"]["epochs"] = 2
document["generator"]["sampling_params"]["logprobs"] = 0
document["generator"]["trajectory_reward_shaping"] = {
    "enabled": True,
    "overlong": {"penalty_scale": 0.0},
    "loop": {"advantage_penalty_per_token": 0.0, "max_advantage_penalty": 0.0},
    "non_termination": {"penalty": 0.0},
    "reasoning_span": {"target": "marker", "penalty": 0.10},
}
document["trajectory_runner"]["max_concurrent_tasks"] = 64

MARKER_SMOKE = replace(
    CLOSURE_FTPO,
    name="closure-marker-smoke",
    revision="2026.12.03.3",
    recipe=Recipe(layout=closure_layout(), fixed_reply_tokens=None, config=RecipePatch.from_document(document)),
    tasks="mochi-structure-closure-marker-smoke@2026.12.03.1",
    held_out_tasks=None,
    evaluations=(),
    additional_callbacks=(),
    export="none",
    seed=42,
    budget="192 GB200 INTERACTIVE; two full-batch marker plumbing updates; provisional p=0.10",
)
MARKER = replace(CLOSURE, presets=(MARKER_SMOKE,))


if __name__ == "__main__":
    os.environ.setdefault("MARIN_PREFIX", "s3://marin-us-east-08a/marin")
    os.environ.setdefault("MARIN_TEMP_PREFIX", "s3://marin-us-east-08a/tmp/ttl=3d")
    raise SystemExit(rl.main(MARKER, forward_env=("MARIN_PREFIX", "MARIN_TEMP_PREFIX")))
