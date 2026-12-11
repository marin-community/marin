# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Router top-k for Grug MoE, selected per token shard by the Triton top-k kernel on AMD Instinct GPUs."""

import functools
import logging

import jax
import jax.numpy as jnp
from haliax.jax_utils import is_amd_instinct
from jax import shard_map
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard
from jaxtyping import Array, Float, Int

from levanter.grug._moe import topk
from levanter.grug._moe.topk import top_k_indices

logger = logging.getLogger(__name__)


@functools.cache
def _warn_if_kernel_unavailable() -> None:
    if topk.jt is None:
        logger.warning(
            "jax_triton or triton is not installed, so the router top-k on AMD Instinct runs jax.lax.top_k, "
            "a full sort of every row, instead of the Triton top-k kernel. Install the levanter rocm extra."
        )


def routing_top_k(
    x: Float[Array, "T E"],
    k: int,
    *,
    mesh: jax.sharding.AbstractMesh,
    batch_axes: tuple[str, ...],
) -> tuple[Float[Array, "T k"], Int[Array, "T k"]]:
    """``jax.lax.top_k(x, k)`` over the expert axis of a token-sharded router matrix.

    On AMD Instinct each token shard selects its indices with ``top_k_indices``, whose Triton kernel matches
    ``jax.lax.top_k`` exactly and avoids the full row sort ``jax.lax.top_k`` lowers to there; without jax_triton it
    falls back to ``jax.lax.top_k`` and this logs a warning once. Values are gathered from ``x``, so gradients are
    those of ``jax.lax.top_k``. Other devices use ``jax.lax.top_k``.
    """
    if not is_amd_instinct():
        return jax.lax.top_k(x, k)
    _warn_if_kernel_unavailable()
    spec = P(batch_axes, None)

    def _local(x_local):
        indices = top_k_indices(x_local, k)
        return jnp.take_along_axis(x_local, indices, axis=-1), indices

    return shard_map(_local, mesh=mesh, in_specs=spec, out_specs=(spec, spec))(reshard(x, spec))
