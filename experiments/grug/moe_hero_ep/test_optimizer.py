# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from experiments.grug.moe_hero_ep.optimizer import scale_with_grug_muonh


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
