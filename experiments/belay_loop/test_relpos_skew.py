# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Planner q0175 (infra j7925): the reference attention's dense Inkling bias is built by data movement, not by an
element-wise gather. On TPU the gather form (``take_along_axis`` with a [B,H,Q,K] index) lowered to a 2^28-element
gather and a sorted scatter-add in the backward pass: ~97% of device time, ~185 s per d512 step on v4 (r2504).
The gather-free form must equal it exactly, forward and backward, and lower with no gather or scatter.
(Same test as lib/levanter/tests/grug/test_attention.py, which arms' bundles do not carry.)"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from levanter.grug.attention._inkling_relpos import (
    _dense_rel_bias_gather,
    dense_rel_bias,
    inkling_rel_bias,
    rel_bias_band_width,
)


@pytest.mark.parametrize("seq_len,k_len,rel_extent", [(512, 512, 256), (1024, 1024, 512), (512, 640, 128), (256, 256, 384)])
def test_dense_rel_bias_skew_equals_the_gather_and_has_no_gather(seq_len, k_len, rel_extent):
    band = jax.random.normal(jax.random.PRNGKey(4), (2, 3, seq_len, rel_bias_band_width(rel_extent)))
    weights = jax.random.normal(jax.random.PRNGKey(5), (2, 3, seq_len, k_len))
    np.testing.assert_array_equal(
        np.asarray(dense_rel_bias(band, seq_len, k_len)), np.asarray(_dense_rel_bias_gather(band, seq_len, k_len))
    )
    g_fast = jax.grad(lambda x: jnp.sum(dense_rel_bias(x, seq_len, k_len) * weights))(band)
    g_ref = jax.grad(lambda x: jnp.sum(_dense_rel_bias_gather(x, seq_len, k_len) * weights))(band)
    np.testing.assert_array_equal(np.asarray(g_fast), np.asarray(g_ref))
    hlo = jax.jit(jax.grad(lambda x: jnp.sum(dense_rel_bias(x, seq_len, k_len) * weights))).lower(band).as_text()
    assert "gather" not in hlo and "scatter" not in hlo


def test_speedrun_shape_bias_from_states_matches_the_gather():
    """The d512 speedrun's shapes per head group (rel_extent 512, 4096 tokens), from relative states as in training."""
    r = jax.random.normal(jax.random.PRNGKey(6), (1, 2, 4096, 8))
    proj = jax.random.normal(jax.random.PRNGKey(7), (8, 512))
    band = inkling_rel_bias(r, proj)
    np.testing.assert_array_equal(
        np.asarray(dense_rel_bias(band, 4096, 4096)), np.asarray(_dense_rel_bias_gather(band, 4096, 4096))
    )


def test_ragged_shapes_fall_back_to_the_gather():
    band = jax.random.normal(jax.random.PRNGKey(8), (1, 1, 256, rel_bias_band_width(128)))
    np.testing.assert_array_equal(
        np.asarray(dense_rel_bias(band, 256, 200)), np.asarray(_dense_rel_bias_gather(band, 256, 200))
    )
