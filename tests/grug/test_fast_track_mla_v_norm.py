# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``mla_v_norm``: each MLA value head reaches the attention kernel at unit RMS, and the flag-on model
trains."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from experiments.belay.model_probe import SEQ, tiny_config, tiny_mesh
from experiments.grug.fast_track.model import Transformer


def test_mla_values_are_unit_rms_and_train():
    config = dataclasses.replace(tiny_config(), mla_v_norm=True)
    with jax.set_mesh(tiny_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        attn = jax.tree_util.tree_map(lambda x: x[0] if eqx.is_array(x) else x, model.stacked_blocks.stacked.attn)
        x = jax.random.normal(jax.random.key(2), (2, SEQ, config.hidden_dim), jnp.float32)
        _, _, v = attn._mla_qkv(x, None, None, None)
        rms = np.sqrt(np.mean(np.square(np.asarray(v, np.float32)), axis=-1))
        np.testing.assert_allclose(rms, 1.0, atol=1e-3)

        tokens = jax.random.randint(jax.random.key(1), (2, SEQ), 0, config.vocab_size)
        weight = jnp.ones(tokens.shape, jnp.float32)
        loss, grads = eqx.filter_jit(eqx.filter_value_and_grad(lambda m: m.next_token_loss(tokens, weight)))(model)
    assert np.isfinite(float(loss))
    leaves = [np.asarray(g) for g in jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))]
    assert all(np.all(np.isfinite(g)) for g in leaves)
    assert np.abs(np.asarray(grads.stacked_blocks.stacked.attn.w_uv)).max() > 0
