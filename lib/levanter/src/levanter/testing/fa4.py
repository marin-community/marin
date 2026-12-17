# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp


def dense_fa4_forward(q, k, v, lower, valid, *, sm_scale, kernel_config, q_offset):
    """Evaluate the FA4 kernel mask in local key coordinates on any device."""
    query = jnp.arange(q.shape[1]) + q_offset[0]
    key = jnp.arange(k.shape[1])
    visible = (key >= lower[..., None]) & (key <= query[:, None])
    result = jax.nn.dot_product_attention(q, k, v, mask=visible[:, None], scale=sm_scale, implementation="xla")
    return jnp.where(valid[..., None, None], result, 0)
