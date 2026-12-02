# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Protect captured-route scoring and evaluation repeat coverage."""

import json

from skyrl_train.evaluation_profiles import evaluation_profile_due
from skyrlrecipe.declared import EvaluationProfile

from experiments.post_training.structure_closure.launch import CLOSURE_FTPO


def test_frozen_reference_replays_the_policy_routes():
    # The measured reference drift was caused by scoring without captured-route replay.
    recipe = CLOSURE_FTPO.recipe.config.to_skyrl()
    assert recipe["trainer"]["policy"]["megatron_config"]["moe_router_replay"]
    assert recipe["trainer"]["ref"]["megatron_config"]["moe_router_replay"]


def test_repeat_profiles_cover_initial_and_intermediate_policies():
    workload = CLOSURE_FTPO.recipe.layout.workload
    callbacks = workload.callbacks(CLOSURE_FTPO, CLOSURE_FTPO.evaluations[0], {}, 14784, None)
    profiles = {
        name: EvaluationProfile.model_validate_json(json.dumps(profile))
        for callback in callbacks
        for name, profile in callback.to_skyrl().get("additional_evaluations", {}).items()
    }
    assert set(profiles) == {"closure_seed43", "closure_seed44"}
    for step in (0, 1, 2):
        assert all(evaluation_profile_due(profile, step=step, last_step=step == 2) for profile in profiles.values())
