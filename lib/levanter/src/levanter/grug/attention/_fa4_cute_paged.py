# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Ragged prefill over rank-local interleaved KV pages on Hopper."""

import jax
import jax.numpy as jnp

from levanter.cutlass_kernel_cache import gpu_compute_capability
from levanter.grug.attention._fa4_cute_backend import segmented_paged_attention_forward
from levanter.grug.attention._fa4_cute_config import flash4_cute_kernel_config


_HOPPER_ARCH = 90


def hopper_paged_prefill_available() -> bool:
    """Return whether the active backend supports Hopper paged prefill."""
    return jax.default_backend() == "gpu" and gpu_compute_capability() // 10 == _HOPPER_ARCH // 10


def gpu_paged_prefill(
    q: jax.Array,
    pages: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    query_offsets: jax.Array,
    num_seqs: jax.Array,
    *,
    sm_scale: float | jax.Array,
    sliding_window: int | None,
    soft_cap: float | None,
) -> jax.Array:
    """Return causal attention for packed 16-bit queries on Hopper. Padded rows produce zero."""
    if not hopper_paged_prefill_available():
        raise ValueError("gpu_prefill paged attention requires Hopper GPUs")
    if not isinstance(sm_scale, (int, float)) or soft_cap is not None:
        raise ValueError("gpu_prefill requires a constant scale and no logit cap")
    head_dim = q.shape[-1]
    config = flash4_cute_kernel_config(head_dim, arch=_HOPPER_ARCH)
    capacity = min(q.shape[0], page_indices.shape[1] * pages.shape[1])
    positions = jnp.arange(capacity)
    max_keys = page_indices.shape[1] * pages.shape[1]

    def attend(seq, output):
        start, end = query_offsets[seq], query_offsets[seq + 1]
        rows = start + positions
        length = kv_lens[seq]

        def attend_local(output):
            queries = q.at[rows].get(mode="fill", fill_value=0)
            offset = jnp.maximum(length - (end - start), 0)
            valid = rows < end
            lower = jnp.zeros_like(positions)
            if sliding_window is not None:
                lower = jnp.maximum(0, offset + positions + 1 - sliding_window)
            lower = jnp.where(valid, lower, max_keys)
            attended = segmented_paged_attention_forward(
                queries.reshape(1, capacity, q.shape[1] * q.shape[2], head_dim),
                pages,
                lower[None],
                valid[None],
                offset.reshape(1),
                page_indices[seq],
                length.reshape(1),
                softmax_scale=sm_scale,
                kernel_config=config,
            )
            destinations = jnp.where(valid, rows, q.shape[0])
            return output.at[destinations].set(attended.reshape(queries.shape), mode="drop")

        # A rank-local caller marks sequences owned by other ranks with length zero.
        return jax.lax.cond((length > 0) & (end > start), attend_local, lambda output: output, output)

    return jax.lax.fori_loop(0, num_seqs.reshape(()), attend, jnp.zeros_like(q))
