# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from levanter.grug.sharding import compact_grug_mesh
from levanter.layers.rms_norm import RmsNorm


def test_rms_norm_bfloat16_rounding_before_and_after_scaling():
    with jax.set_mesh(compact_grug_mesh()):
        x = jnp.tile(jnp.array([1, 2], dtype=jnp.bfloat16), 64)
        weight = jnp.linspace(0.25, 1.75, x.size)
        eps = 1e-5
        layer = RmsNorm.init(
            x.size, eps=eps, use_weight=True, use_bias=False, storage_spec=P(None), compute_spec=P(None)
        )
        layer = dataclasses.replace(layer, weight=weight)
        normalized = x.astype(jnp.float32) * jax.lax.rsqrt(jnp.float32(2.5 + eps))
        early = normalized.astype(x.dtype) * weight.astype(x.dtype)
        late = (normalized * weight).astype(x.dtype)

        np.testing.assert_array_equal(layer(x), early)
        np.testing.assert_array_equal(dataclasses.replace(layer, reference_weight_dtype=jnp.float32)(x), late)
        np.testing.assert_array_equal(dataclasses.replace(layer, implementation="batch_invariant_reference")(x), late)
