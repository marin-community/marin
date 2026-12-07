# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``kda_extra_heads``: the KDA layers gain heads of the same width while the softmax/MLA layers keep
theirs, the analytic FLOPs count the added heads, and the flag-on model trains."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from experiments.belay.model_probe import SEQ, tiny_config, tiny_mesh
from experiments.grug.fast_track.model import Transformer, forward_flops_per_token


def test_kda_layers_gain_heads_and_train():
    base = tiny_config()
    config = dataclasses.replace(base, kda_extra_heads=1)
    head_dim = base.inferred_head_dim
    with jax.set_mesh(tiny_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        reference = Transformer.init(base, key=jax.random.key(0))
        kda = model.kda_blocks.stacked.attn
        assert kda.a_log.shape[-1] == base.num_heads + 1
        assert kda.w_q.shape[-1] == (base.num_heads + 1) * head_dim
        assert kda.w_o.shape[-2] == (base.num_heads + 1) * head_dim
        assert model.stacked_blocks.stacked.attn.w_q.shape == reference.stacked_blocks.stacked.attn.w_q.shape
        assert forward_flops_per_token(model) > forward_flops_per_token(reference)

        tokens = jax.random.randint(jax.random.key(1), (2, SEQ), 0, config.vocab_size)
        weight = jnp.ones(tokens.shape, jnp.float32)
        loss, grads = eqx.filter_jit(eqx.filter_value_and_grad(lambda m: m.next_token_loss(tokens, weight)))(model)
    assert np.isfinite(float(loss))
    leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))]
    assert all(np.all(np.isfinite(x)) for x in leaves)
    kda_grad = np.asarray(grads.kda_blocks.stacked.attn.w_q)
    assert np.abs(kda_grad[..., base.num_heads * head_dim :]).max() > 0
