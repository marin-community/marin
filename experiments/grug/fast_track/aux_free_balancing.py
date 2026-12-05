# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Auxiliary-loss-free load balancing (DeepSeek-V3) for the MoE router bias.

The router selects each token's top-K experts on ``sigmoid(logit) + b`` and weights them from the unbiased logits.
After each step, with ``n_i`` the global routing counts of one layer and ``n̄`` their mean, every expert's bias moves
by a fixed amount toward balance:

    b_i <- b_i + rate * sign(n̄ - n_i),   b <- b - mean(b)

Centering leaves every top-K selection unchanged. The bias reaches the router with the same one-step lag as QB's.
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


def aux_free_bias_update(bias: Float[Array, "L E"], counts: Float[Array, "L E"], rate: float) -> Float[Array, "L E"]:
    """One sign step of the per-layer bias from this step's routing ``counts``."""
    counts = counts.astype(jnp.float32)
    mean = jnp.mean(counts, axis=-1, keepdims=True)
    bias = bias + rate * jnp.sign(mean - counts)
    return bias - jnp.mean(bias, axis=-1, keepdims=True)


def aux_free_load_metrics(counts: Float[Array, "L E"]) -> dict[str, jax.Array]:
    """MaxVio ``(max n - n̄) / n̄`` per layer, and its mean and max over layers."""
    counts = counts.astype(jnp.float32)
    mean = jnp.maximum(jnp.mean(counts, axis=-1), 1.0)
    max_vio = (jnp.max(counts, axis=-1) - mean) / mean
    out = {
        "train/router/aux_free/max_vio_mean": jnp.mean(max_vio),
        "train/router/aux_free/max_vio_max": jnp.max(max_vio),
    }
    for layer in range(counts.shape[0]):
        out[f"train/router/layer_{layer}/max_vio"] = max_vio[layer]
    return out
