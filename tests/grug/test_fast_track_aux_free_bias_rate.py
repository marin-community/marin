# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Aux-loss-free balancing (``aux_free_bias_rate``): the sign-step bias update, and the train step that carries it."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax
from jax.sharding import AxisType, Mesh
from levanter.data.text.examples import GrugLmExample
from levanter.grug.attention import AttentionMask

from experiments.grug.fast_track.aux_free_balancing import aux_free_bias_update
from experiments.grug.fast_track.model import GrugModelConfig
from experiments.grug.fast_track.train import _make_train_step, initial_state

_SEQ = 32
_BATCH = 4
_RATE = 0.02


def test_update_steps_each_bias_toward_balance():
    counts = jnp.array([[6.0, 2.0, 4.0, 4.0]])  # mean 4: overloaded, underloaded, balanced, balanced
    bias = aux_free_bias_update(jnp.zeros((1, 4)), counts, 0.1)
    np.testing.assert_allclose(bias, [[-0.1, 0.1, 0.0, 0.0]], atol=1e-7)

    counts = jnp.array([[5.0, 1.0, 5.0, 5.0]])  # mean 4: three overloaded, one underloaded
    raw = np.asarray(bias) + 0.1 * np.array([[-1.0, 1.0, -1.0, -1.0]])
    np.testing.assert_allclose(
        aux_free_bias_update(bias, counts, 0.1), raw - raw.mean(axis=-1, keepdims=True), atol=1e-7
    )


def _config(**overrides) -> GrugModelConfig:
    kwargs = dict(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_shared_experts=1,
        num_experts=8,
        num_experts_per_token=2,
        latent_dim=16,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        local_kv_heads=1,
        global_kv_heads=1,
        head_dim=16,
        max_seq_len=_SEQ,
        sliding_window=_SEQ,
        global_every=2,
        capacity_factor=8.0,
        pooled_transport_capacity_factor=8.0,
        initializer_std=0.5,
    )
    kwargs.update(overrides)
    return GrugModelConfig(**kwargs)


def test_train_steps_carry_the_bias_and_balance_the_load():
    """With the weights frozen, the train step feeds each step's routing counts through the sign update, the next
    step selects on the sigmoid scores plus that bias, and a skewed router's load moves toward balance."""
    cfg = _config(aux_free_bias_rate=_RATE)
    mesh = Mesh(
        np.array(jax.devices()[:1], dtype=object).reshape((1, 1, 1, 1)),
        ("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )
    tx = optax.set_to_zero()
    mp = jmp.get_policy("params=float32,compute=float32,output=float32")
    step = eqx.filter_jit(_make_train_step(tx, mp, z_loss_weight=1e-4, aux_free_bias_rate=_RATE))
    tokens = jax.random.randint(jax.random.key(1), (_BATCH, _SEQ), 0, cfg.vocab_size)
    with jax.set_mesh(mesh):
        batch = GrugLmExample(
            tokens=tokens,
            loss_weight=jnp.ones(tokens.shape, jnp.float32),
            attn_mask=AttentionMask(is_causal=True),
        )
        state = initial_state(cfg, optimizer=tx, mp=mp, key=jax.random.key(0))
        max_vio = []
        for _ in range(60):
            bias_before = -np.asarray(state.pending_qb_betas)
            state, metrics, _ = step(state, batch)
            counts = metrics["train/router/routing_counts_per_layer"]
            expected = aux_free_bias_update(jnp.asarray(bias_before), counts, _RATE)
            np.testing.assert_allclose(-np.asarray(state.pending_qb_betas), expected, atol=1e-6)
            max_vio.append(float(metrics["train/router/aux_free/max_vio_max"]))

    assert max_vio[0] > 0.3, max_vio
    assert max(max_vio[-5:]) < 0.5 * max_vio[0], max_vio
