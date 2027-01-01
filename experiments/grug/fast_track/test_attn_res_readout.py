# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare the fused AttnRes readout to explicit per-token keys and values."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.grug.fast_track.model import _attn_res_source_logits, _softmax_mix


@pytest.mark.parametrize("scaled", [False, True])
def test_attn_res_readout(scaled):
    eps = 1e-5
    sources = jnp.array([[[[3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]], [[[0.0, 0.0, 0.1, 0.0], [2.0, 1.0, 1.0, 2.0]]]])
    query = jnp.array([1.0, -1.0, 0.5, 0.0])

    def fused(x, q):
        logits = [_attn_res_source_logits(src, q[None], eps)[0] for src in x]
        return _softmax_mix(logits, list(x), scaled_readout=scaled, eps=eps)

    def reference(x, q):
        keys = x / jnp.sqrt(jnp.mean(x**2, axis=-1, keepdims=True) + eps)
        scores = (keys @ q) / (q.size**0.5 if scaled else 1)
        weights = jax.nn.softmax(scores, axis=0)
        mix = jnp.sum(weights[..., None] * (keys if scaled else x), axis=0)
        return weights, mix, jnp.mean(jax.nn.logsumexp(scores, axis=0) ** 2)

    actual, back = jax.vjp(fused, sources, query)
    expected, ref_back = jax.vjp(reference, sources, query)
    cotangent = jax.tree.map(jnp.ones_like, expected)
    for a, b in zip((*actual, *back(cotangent)), (*expected, *ref_back(cotangent)), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
