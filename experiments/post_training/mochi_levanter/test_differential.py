# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from experiments.post_training.mochi_levanter.differential import (
    _SKYRL_PYTHON,
    hero_steps,
    megatron_trace,
    run_differential,
)
from experiments.post_training.mochi_levanter.differential_batch import GROUPS, OPTIMIZER, frozen_batch


def test_centered_policy_excludes_masked_tools_from_all_optimizer_groups():
    batch = frozen_batch()
    masked = batch.mask == 0
    behavior = batch.behavior.copy()
    advantages = batch.advantages.copy()
    behavior[masked] = np.nan
    advantages[masked] = np.nan
    clean = hero_steps(batch, centered=True)
    poisoned = hero_steps(batch._replace(advantages=advantages, behavior=behavior), centered=True)
    # Include router Adam, gate/up/down bank MuonH and output AdamH.
    for name in GROUPS:
        np.testing.assert_array_equal(clean[f"1.grad.{name}"], poisoned[f"1.grad.{name}"])
        np.testing.assert_array_equal(clean[f"3.delta.{name}"], poisoned[f"3.delta.{name}"])
    np.testing.assert_array_equal(clean["final"], poisoned["final"])
    movement = clean["final"][..., 0] - clean["1.scores"][..., 0]
    assert np.mean((movement * batch.advantages)[~masked]) > 0


@pytest.mark.parametrize(
    "trace",
    [
        pytest.param(partial(hero_steps, centered=False), id="levanter"),
        pytest.param(
            megatron_trace,
            id="megatron",
            marks=pytest.mark.skipif(not _SKYRL_PYTHON.is_file(), reason="Requires the vendored SkyRL CPU environment"),
        ),
    ],
)
def test_ppo_ignores_observation_credit_but_trains_the_next_action(trace):
    batch = frozen_batch()
    masked = batch.mask == 0
    advantages = batch.advantages.copy()
    behavior = batch.behavior.copy()
    advantages[masked] = 100
    behavior[masked] = behavior[masked, ::-1]
    clean = trace(batch)
    changed = trace(batch._replace(advantages=advantages, behavior=behavior))
    for key, value in clean.items():
        np.testing.assert_array_equal(value, changed[key], err_msg=key)

    # Move credit on the first action after each internal observation span.
    after = np.zeros_like(masked)
    after[:, 1:] = masked[:, :-1] & ~masked[:, 1:]
    advantages[after] *= -1
    flipped = trace(batch._replace(advantages=advantages, behavior=behavior))
    for name in GROUPS:
        assert not np.array_equal(flipped[f"1.grad.{name}"], clean[f"1.grad.{name}"])
        assert not np.array_equal(flipped[f"3.delta.{name}"], clean[f"3.delta.{name}"])


@pytest.mark.skipif(not _SKYRL_PYTHON.is_file(), reason="Requires the vendored SkyRL CPU environment")
@pytest.mark.parametrize(
    "settings",
    [
        OPTIMIZER,
        replace(
            OPTIMIZER,
            beta1=0.8,
            beta2=0.97,
            momentum=0.92,
            nesterov=False,
            backend_steps=3,
            epsilon=1e-5,
            muon_epsilon=1e-4,
            offload_momentum=False,
            expert_normalization="per_expert",
        ),
    ],
    ids=["mochi", "nondefault"],
)
def test_megatron_and_hero_take_aligned_ppo_steps(settings):
    for step in run_differential(settings=settings):
        assert step["max_abs_loss"] < 1e-5
        assert step["max_abs_routed"] < 2e-5
        assert step["max_abs_scores"] < 2e-5
        for side in ("levanter", "megatron"):
            assert step[side]["positive_advantage_logprob_change"] > 0
            assert step[side]["negative_advantage_logprob_change"] < 0
            assert step[side]["gradient_dot_delta"] < 0
        # FP32 PPO gradients should agree tightly. BF16 Newton-Schulz and
        # tiny hyperball displacements allow small directional differences.
        for name in GROUPS:
            assert step["grad"][name]["relative_l2"] < 1e-4
            for kind in ("delta", "matched"):
                update = step[kind][name]
                assert update["cosine"] > 0.99
                assert update["sign_agreement"] > 0.95
                np.testing.assert_allclose(update["levanter_norm"], update["megatron_norm"], rtol=0.01)
        np.testing.assert_allclose(
            step["levanter"]["advantage_weighted_logprob_change"],
            step["megatron"]["advantage_weighted_logprob_change"],
            rtol=0.01,
        )
