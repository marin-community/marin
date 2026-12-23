# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from marin.execution.fingerprint import canonical_json

from experiments.grug.moe_hero_ep.optimizer import BankOptimizer, GrugMoeMuonHConfig, scale_with_grug_muonh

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
    # Pipeline-layout routed bank: 3-D, and the multiplier applies too.
    "pipeline": {"expert_mlp": {"w_gate": (2, 3, 4)}},
    "matrix": (3, 4),
    "output_proj": (4, 8),
    "token_embed": (8, 4),
}


def test_muonh_step_keeps_stacked_unit_norms_over_many_steps():
    # Issue #12669: the hyperball step restores each unit's norm and nothing stores the radius, so the
    # error of every step stays in the parameter.
    steps = 200
    # The step reshards to the parameter's named sharding, which needs a mesh under jit.
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("data",), axis_types=(AxisType.Explicit,))
    values = np.random.default_rng(12669).normal(size=(4, 256, 32)).astype(np.float32)
    with jax.set_mesh(mesh):
        units = jax.device_put(jnp.asarray(values), NamedSharding(mesh, P(None, None, None)))
        params = {"stacked_blocks": {"stacked": {"attn_gated_norm": {"w_down": units}}}}
        transform = scale_with_grug_muonh(use_syrk=False)

        @jax.jit
        def train(params, state, key):
            def step(carry, step_key):
                params, state = carry
                grads = jax.tree.map(lambda param: jax.random.normal(step_key, param.shape, param.dtype), params)
                updates, state = transform.update(grads, state, params)
                return (optax.apply_updates(params, updates), state), None

            return jax.lax.scan(step, (params, state), jax.random.split(key, steps))[0]

        final, _ = train(params, transform.init(params), jax.random.key(0))

    trained = np.asarray(final["stacked_blocks"]["stacked"]["attn_gated_norm"]["w_down"], dtype=np.float64)
    initial_sq = np.sum(values.astype(np.float64) ** 2, axis=(1, 2))
    # Each step moves a unit by 2% of its norm (the default learning rate), so the units end far from their start.
    distance = np.linalg.norm(trained - values, axis=(1, 2)) / np.sqrt(initial_sq)
    assert np.min(distance) > 0.5
    norm_change = 0.5 * np.log(np.sum(trained**2, axis=(1, 2)) / initial_sq)
    # Float32 rounding moves an 8,192-element unit's norm by about 7e-10 per step here, about 1e-8 over
    # these steps. A rescale by a float32 ratio of two norms is off by about 5e-8 per step.
    assert np.max(np.abs(norm_change)) < 1e-7


@pytest.mark.parametrize("learning_rate", [0.99, 0.9999])
def test_muonh_step_keeps_unit_norm_when_step_nearly_cancels_parameter(learning_rate):
    # With the gradient along the parameter, a learning rate near 1 leaves a small residual, which the
    # projection must scale back to the parameter's norm rather than amplify.
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("data",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh):
        weight = jax.device_put(jnp.asarray([[1.0, 0.0], [0.0, 0.0]]), NamedSharding(mesh, P(None, None)))
        params = {"blocks": {"attn": {"w_q": weight}}}
        transform = scale_with_grug_muonh(learning_rate=learning_rate, use_syrk=False)

        @jax.jit
        def step(params, state):
            updates, _ = transform.update(params, state, params)
            return optax.apply_updates(params, updates)

        stepped = step(params, transform.init(params))

    np.testing.assert_allclose(np.linalg.norm(np.asarray(stepped["blocks"]["attn"]["w_q"])), 1.0, rtol=1e-5)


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
    return keys[-2:-1] == ["expert_mlp"] and keys[-1] in BANKS


@pytest.mark.parametrize("normalization", ["all_experts", "per_expert"])
@pytest.mark.parametrize("multiplier", [10.0, 100.0, 300.0])
def test_bank_lr_multiplier_only_changes_routed_banks(multiplier, normalization):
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
            # 2-D/3-D MuonH leaves, the non-bank 4-D leaf, AdamH and Adam leaves.
            np.testing.assert_array_equal(actual, expected_base)
    # Three scanned 4-D banks plus the 3-D pipeline bank.
    assert routed == len(BANKS) + 1


def test_unit_multiplier_keeps_the_recipe_fingerprint():
    default = canonical_json(GrugMoeMuonHConfig())
    assert "expert_bank_lr_multiplier" not in default
    assert canonical_json(GrugMoeMuonHConfig(expert_bank_lr_multiplier=10.0)) != default


def test_bank_lr_multiplier_rejects_banks_on_adam():
    with pytest.raises(ValueError, match="routes them to Adam"):
        GrugMoeMuonHConfig(bank_optimizer=BankOptimizer.ADAM, expert_bank_lr_multiplier=10.0)
    # The 1x default stays valid with banks on Adam.
    GrugMoeMuonHConfig(bank_optimizer=BankOptimizer.ADAM)
