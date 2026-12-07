# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``attn_res_normalize_values``: an AttnRes gate mixes RMS-normalized sources with the unchanged softmax
weights, and the flag-on model trains."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from experiments.belay.model_probe import SEQ, tiny_config, tiny_mesh
from experiments.grug.fast_track.model import Transformer, _softmax_mix, rms_norm

EPS = 1e-6


def test_gate_mixes_normalized_sources():
    keys = jax.random.split(jax.random.key(0), 6)
    sources = [
        jax.random.normal(k, (2, 5, 8), jnp.float32) * scale for k, scale in zip(keys[:3], (0.1, 1.0, 7.0), strict=True)
    ]
    logits = [jax.random.normal(k, (2, 5), jnp.float32) for k in keys[3:]]
    raw_weights, _ = _softmax_mix(logits, sources, normalize_values=False, eps=EPS)
    weights, mixed = _softmax_mix(logits, sources, normalize_values=True, eps=EPS)
    expected = sum(w[..., None] * rms_norm(s, EPS) for w, s in zip(weights, sources, strict=True))
    np.testing.assert_allclose(np.asarray(weights), np.asarray(raw_weights))
    np.testing.assert_allclose(np.asarray(mixed), np.asarray(expected), rtol=1e-5, atol=1e-6)


def test_flag_on_model_trains():
    base = tiny_config()
    config = dataclasses.replace(base, attn_res_normalize_values=True)
    tokens = jax.random.randint(jax.random.key(1), (2, SEQ), 0, config.vocab_size)
    weight = jnp.ones(tokens.shape, jnp.float32)

    def loss_and_grads(cfg):
        model = Transformer.init(cfg, key=jax.random.key(0))
        return eqx.filter_jit(eqx.filter_value_and_grad(lambda m: m.next_token_loss(tokens, weight)))(model)

    with jax.set_mesh(tiny_mesh()):
        loss, grads = loss_and_grads(config)
        reference_loss, _ = loss_and_grads(base)
    assert np.isfinite(float(loss))
    assert float(loss) != float(reference_loss)
    leaves = [np.asarray(g) for g in jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))]
    assert all(np.all(np.isfinite(g)) for g in leaves)
