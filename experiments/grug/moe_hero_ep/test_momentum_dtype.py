# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from experiments.grug.moe_hero_ep.optimizer import GrugMoeMuonHConfig, MomentumDtype


def _optimizer(**overrides):
    return GrugMoeMuonHConfig(learning_rate=0.1, warmup=0, lr_schedule="constant", use_syrk=False, **overrides).build(10)


def _upcast(tree):
    return jax.tree.map(lambda x: x.astype(jnp.float32) if x.dtype == jnp.bfloat16 else x, tree)


def test_bf16_momentum_steps_like_fp32_from_the_stored_momentum():
    """bf16 storage only rounds what is stored: each step equals the fp32 step taken from the stored buffer."""
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("expert",), axis_types=(AxisType.Explicit,))
    rng = np.random.default_rng(0)
    with jax.set_mesh(mesh):
        bank = jax.device_put(
            jnp.asarray(rng.normal(size=(2, 3, 8, 4)), jnp.float32), NamedSharding(mesh, P(None, "expert", None, None))
        )
        params = {"block": {"expert_mlp": {"w_up": bank}, "attn": jnp.asarray(rng.normal(size=(8, 4)), jnp.float32)}}
        bf16_optimizer = _optimizer(momentum_dtype=MomentumDtype.BFLOAT16)
        fp32_optimizer = _optimizer()
        bf16_step = jax.jit(bf16_optimizer.update)
        fp32_step = jax.jit(fp32_optimizer.update)

        state = bf16_optimizer.init(params)
        initial_dtypes = jax.tree.map(lambda x: x.dtype, state)
        assert jnp.dtype(jnp.bfloat16) in jax.tree.leaves(initial_dtypes)
        for _ in range(3):
            grads = jax.tree.map(lambda p: jnp.asarray(rng.normal(size=p.shape), jnp.float32), params)
            updates, next_state = bf16_step(grads, state, params)
            expected_updates, expected_state = fp32_step(grads, _upcast(state), params)
            jax.tree.map(np.testing.assert_array_equal, updates, expected_updates)
            rounded = jax.tree.map(lambda x, ref: x.astype(ref.dtype), expected_state, next_state)
            jax.tree.map(np.testing.assert_array_equal, next_state, rounded)
            state = next_state
        assert jax.tree.map(lambda x: x.dtype, state) == initial_dtypes
