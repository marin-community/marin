# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``mla_attn_sink``: scaling a head's output by ``sigmoid(lse - s)`` equals a softmax with an extra
zero-value sink logit ``s``; the sink weight is on the MLA layers only, shares ``attn_gate``'s optimizer group with its
decay, and the flag-on model trains."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from levanter.grug.attention import AttentionMask

from experiments.belay.model_probe import SEQ, tiny_config, tiny_mesh
from experiments.grug.fast_track.attention_sink import attention_with_lse
from experiments.grug.fast_track.model import Transformer
from experiments.grug.fast_track.optimizer import GrugMoeMuonHConfig, _adam_decay_coefficients

_B, _S, _H, _D = 2, 6, 3, 4


def test_sink_scale_matches_softmax_with_sink_logit():
    kq, kk, kv, ks = jax.random.split(jax.random.key(0), 4)
    q = jax.random.normal(kq, (_B, _S, _H, _D), jnp.float32)
    k = jax.random.normal(kk, (_B, _S, _H, _D), jnp.float32)
    v = jax.random.normal(kv, (_B, _S, _H, _D), jnp.float32)
    sink = jax.random.normal(ks, (_B, _S, _H), jnp.float32)
    out, lse = attention_with_lse(q, k, v, AttentionMask.causal(), implementation=None, rel_bias=None)
    scaled = np.asarray(out * jax.nn.sigmoid(jnp.swapaxes(lse, 1, 2) - sink)[..., None])

    scores = np.einsum("bqhd,bkhd->bhqk", np.asarray(q), np.asarray(k)) / np.sqrt(_D)
    scores = np.where(np.tril(np.ones((_S, _S), bool)), scores, -np.inf)
    with_sink = np.concatenate([scores, np.transpose(np.asarray(sink), (0, 2, 1))[..., None]], axis=-1)
    probs = np.exp(with_sink - with_sink.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    expected = np.einsum("bhqk,bkhd->bqhd", probs[..., :-1], np.asarray(v))
    np.testing.assert_allclose(scaled, expected, rtol=1e-5, atol=1e-5)


def test_flag_on_model_trains_with_gate_group_sink():
    config = dataclasses.replace(tiny_config(), mla_attn_sink=True)
    with jax.set_mesh(tiny_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        sink = model.stacked_blocks.stacked.attn.attn_sink
        assert sink is not None and not np.any(np.asarray(sink))
        tokens = jax.random.randint(jax.random.key(1), (2, SEQ), 0, config.vocab_size)
        weight = jnp.ones(tokens.shape, jnp.float32)
        loss, grads = eqx.filter_jit(eqx.filter_value_and_grad(lambda m: m.next_token_loss(tokens, weight)))(model)
    assert np.isfinite(float(loss))
    leaves = [np.asarray(g) for g in jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))]
    assert all(np.all(np.isfinite(g)) for g in leaves)
    assert np.abs(np.asarray(grads.stacked_blocks.stacked.attn.attn_sink)).max() > 0

    params = eqx.filter(model, eqx.is_array)
    labels = GrugMoeMuonHConfig().create_mask(params).stacked_blocks.stacked.attn
    assert labels.attn_sink == labels.attn_gate == "adam"
    decay = _adam_decay_coefficients(params, gate_router_weight_decay=0.02).stacked_blocks.stacked.attn
    assert decay.attn_sink == decay.attn_gate == 0.02
