# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from marin.execution.fingerprint import canonical_json

from experiments.grug.moe_hero_ep.optimizer import BankOptimizer, GrugMoeMuonHConfig

BANKS = ("w_gate", "w_up", "w_down")
LEARNING_RATE = 2e-5
SHAPES = {
    "stacked_blocks": {
        "stacked": {
            "mlp": {
                # Scanned routed banks: [layers, experts, d_in, d_out].
                "expert_mlp": {name: (2, 2, 3, 4) for name in BANKS},
                "router": (2, 4, 2),
                "router_bias": (2, 2),
                "shared": {"w_up": (2, 4, 3)},
            },
            # 4-D but not a routed bank: keeps the trunk rate.
            "attn": {"w_q": (2, 3, 4), "attn_gate": (2, 4, 2), "other_bank": (2, 2, 3, 4)},
            "attn_gated_norm": {"w_up": (2, 3, 4)},
            "rms_attn": {"weight": (2, 4)},
        }
    },
    # Pipeline-layout bank: 3-D, so the multiplier does not apply.
    "pipeline": {"expert_mlp": {"w_gate": (2, 3, 4)}},
    "matrix": (3, 4),
    "output_proj": (4, 8),
    "token_embed": (8, 4),
}


def _params_and_grads():
    params = jax.tree.map(
        lambda shape: jnp.linspace(-0.015, 0.017, math.prod(shape), dtype=jnp.float32).reshape(shape),
        SHAPES,
        is_leaf=lambda node: isinstance(node, tuple),
    )
    grads = jax.tree.map(lambda param: jnp.sin(100 * param + 0.3), params)
    return params, grads


def _update(learning_rate, normalization, **overrides):
    params, grads = _params_and_grads()
    optimizer = GrugMoeMuonHConfig(
        learning_rate=learning_rate,
        adam_lr=2e-5,
        warmup=0,
        use_syrk=False,
        expert_normalization=normalization,
        **overrides,
    ).build(100)
    state = optimizer.init(params)
    updates, next_state = optimizer.update(grads, state, params)
    return updates, state, next_state


def _is_routed_bank(path, leaf) -> bool:
    keys = [entry.key for entry in path]
    return leaf.ndim == 4 and keys[-2] == "expert_mlp" and keys[-1] in BANKS


@pytest.mark.parametrize("normalization", ["all_experts", "per_expert"])
@pytest.mark.parametrize("multiplier", [10.0, 100.0, 300.0])
def test_bank_lr_multiplier_only_changes_scanned_routed_banks(multiplier, normalization):
    baseline, baseline_state, baseline_next = _update(LEARNING_RATE, normalization)
    changed, changed_state, changed_next = _update(LEARNING_RATE, normalization, expert_bank_lr_multiplier=multiplier)
    # Every leaf at the full multiplied rate: the banks must match it.
    reference, _, _ = _update(LEARNING_RATE * multiplier, normalization)

    # Same optimizer-state pytree and identical momentum: the multiplier only scales the step.
    assert jax.tree.structure(changed_state) == jax.tree.structure(baseline_state)
    for actual, expected in zip(jax.tree.leaves(changed_next), jax.tree.leaves(baseline_next), strict=True):
        np.testing.assert_array_equal(actual, expected)

    reference_leaves = jax.tree.leaves(reference)
    baseline_leaves = jax.tree.leaves(baseline)
    flat_changed = jax.tree_util.tree_flatten_with_path(changed)[0]
    routed = 0
    for (path, actual), expected_base, expected_ref in zip(flat_changed, baseline_leaves, reference_leaves, strict=True):
        if _is_routed_bank(path, actual):
            routed += 1
            np.testing.assert_allclose(actual, expected_ref, rtol=0, atol=1e-8)
            assert np.any(actual != expected_base)
        else:
            # 2-D/3-D MuonH leaves, the non-bank 4-D leaf, the pipeline bank, AdamH and Adam leaves.
            np.testing.assert_array_equal(actual, expected_base)
    assert routed == len(BANKS)


def test_unit_multiplier_matches_default_config():
    default, _, _ = _update(LEARNING_RATE, "all_experts")
    unit, _, _ = _update(LEARNING_RATE, "all_experts", expert_bank_lr_multiplier=1.0)
    for actual, expected in zip(jax.tree.leaves(unit), jax.tree.leaves(default), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_unit_multiplier_keeps_the_recipe_fingerprint():
    default = canonical_json(GrugMoeMuonHConfig())
    assert canonical_json(GrugMoeMuonHConfig(expert_bank_lr_multiplier=1.0)) == default
    assert "expert_bank_lr_multiplier" not in default
    assert canonical_json(GrugMoeMuonHConfig(expert_bank_lr_multiplier=10.0)) != default


def test_bank_lr_multiplier_rejects_banks_on_adam():
    with pytest.raises(ValueError, match="routes them to Adam"):
        GrugMoeMuonHConfig(bank_optimizer=BankOptimizer.ADAM, expert_bank_lr_multiplier=10.0)
    # The 1x default stays valid with banks on Adam.
    GrugMoeMuonHConfig(bank_optimizer=BankOptimizer.ADAM)


@pytest.mark.parametrize("multiplier", [0.0, -1.0, math.inf, math.nan])
def test_bank_lr_multiplier_must_be_positive_and_finite(multiplier):
    with pytest.raises(ValueError, match="positive and finite"):
        GrugMoeMuonHConfig(expert_bank_lr_multiplier=multiplier)
