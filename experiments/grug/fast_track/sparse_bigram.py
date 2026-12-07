# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The hashed bigram table of ``GrugModelConfig.bigram_sparse_rows`` and its sparse row optimizer.

The table (bf16, replicated) is read as an extra AttnRes source. It is not trained by optax: the forward reads it
through ``stop_gradient`` plus a zeros probe added to the gathered rows, so the train step gets the loss gradient
w.r.t. each token's gathered row (``[B, S, D]``) and never a dense table gradient. The step buffers the rows'
ids and gradients for ``BIGRAM_UPDATE_EVERY`` steps, then sums each touched row's gradients and takes one Adam step
with ``beta1 = 0`` and one float32 second moment per row (lazy: only touched rows update their moment, with a
per-row bias correction from each row's own update count). Untouched rows are never read or written.
"""

import dataclasses
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard
from jax.tree_util import register_dataclass
from jaxtyping import Array, Float, Int

BIGRAM_TABLE_LR_MULT = 10.0
"""The table's LR multiple of the Adam LR schedule (X0009's ``BIGRAM_TABLE_LR_MULT``)."""
BIGRAM_UPDATE_EVERY = 4
"""The table takes one update per this many steps, from the summed row gradients of those steps."""
BIGRAM_UPDATE_STEP_MISMATCH = "train/aux/bigram_update_step_mismatch"
"""Train-step metric under ``GrugModelConfig.bigram_sparse_host_update``: 1 when the step the training loop ran (with
or without the table update) is not the one the state's step count calls for (``is_bigram_update_step``), else 0."""

# Pair-combine multiplier and murmur3 finalizer constants of the (previous, current) bigram hash (X0009's).
_BIGRAM_HASH_PAIR = 0x9E3779B1
_MURMUR_C1 = 0x85EBCA6B
_MURMUR_C2 = 0xC2B2AE35


def bigram_hash_ids(
    token_ids: Int[Array, "B S"], segment_ids: Int[Array, "B S"] | None, num_rows: int
) -> Int[Array, "B S"]:
    """Hash each (previous token, token) pair into ``num_rows`` rows. The previous token at position 0 or in an
    earlier document is the sentinel ``num_rows``."""
    prev = jnp.pad(token_ids[:, :-1], ((0, 0), (1, 0)), constant_values=num_rows)
    if segment_ids is not None:
        other_doc = jnp.pad(segment_ids[:, 1:] != segment_ids[:, :-1], ((0, 0), (1, 0)), constant_values=True)
        prev = jnp.where(other_doc, num_rows, prev)
    x = prev.astype(jnp.uint32) * jnp.uint32(_BIGRAM_HASH_PAIR) + token_ids.astype(jnp.uint32)
    x = (x ^ (x >> 16)) * jnp.uint32(_MURMUR_C1)
    x = (x ^ (x >> 13)) * jnp.uint32(_MURMUR_C2)
    x = x ^ (x >> 16)
    return (x % jnp.uint32(num_rows)).astype(jnp.int32)


@register_dataclass
@dataclasses.dataclass(frozen=True)
class SparseBigramState:
    """The table's optimizer state and the buffered row gradients of the steps since its last update."""

    second_moment: Float[Array, " R"]
    """Each row's float32 Adam second moment: the EMA of the mean squared summed row gradient."""
    count: Int[Array, " R"]
    """Each row's number of updates (its Adam bias-correction step)."""
    pending_ids: Int[Array, "K B S"]
    """The bigram row each token read, for each buffered step."""
    pending_grads: Float[Array, "K B S D"]
    """The loss gradient w.r.t. each token's gathered row, for each buffered step."""


@dataclasses.dataclass(frozen=True)
class SparseBigramUpdate:
    """The table's update rule: Adam (``beta1 = 0``) at ``learning_rate(step)``."""

    learning_rate: Callable[[jax.Array], jax.Array]
    beta2: float
    epsilon: float


def init_sparse_bigram_state(num_rows: int, batch_size: int, seq_len: int, dim: int, batch_axes) -> SparseBigramState:
    """Zero moments and counts (replicated) and a zero buffer of ``BIGRAM_UPDATE_EVERY`` batch-sharded steps."""
    return SparseBigramState(
        second_moment=reshard(jnp.zeros((num_rows,), jnp.float32), P(None)),
        count=reshard(jnp.zeros((num_rows,), jnp.int32), P(None)),
        pending_ids=reshard(jnp.zeros((BIGRAM_UPDATE_EVERY, batch_size, seq_len), jnp.int32), P(None, batch_axes, None)),
        pending_grads=reshard(
            jnp.zeros((BIGRAM_UPDATE_EVERY, batch_size, seq_len, dim), jnp.float32), P(None, batch_axes, None, None)
        ),
    )


def apply_row_adam(
    table: jax.Array,
    second_moment: jax.Array,
    count: jax.Array,
    ids: Int[Array, " N"],
    grads: Float[Array, "N D"],
    learning_rate: jax.Array,
    beta2: float,
    epsilon: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """One Adam step (``beta1 = 0``) on the rows in ``ids``, each with the sum of its ``grads``.

    ``ids`` and ``grads`` are replicated. Duplicate ids are summed by sorting and a segment sum; each unique row
    then updates its second moment ``v = beta2 v + (1 - beta2) mean(G^2)`` and moves by
    ``-lr G / (sqrt(v / (1 - beta2^c)) + eps)``, ``c`` its own update count. The unused segment slots point past the
    table and are dropped."""
    num_rows = table.shape[0]
    n = ids.shape[0]
    order = jnp.argsort(ids)
    sorted_ids = ids[order]
    starts = jnp.concatenate([jnp.ones((1,), jnp.bool_), sorted_ids[1:] != sorted_ids[:-1]])
    segment = jnp.cumsum(starts.astype(jnp.int32)) - 1
    summed = jax.ops.segment_sum(grads[order].astype(jnp.float32), segment, num_segments=n)
    rows = jnp.full((n,), num_rows, jnp.int32).at[segment].set(sorted_ids)
    row_count = count.at[rows].get(mode="fill", fill_value=0) + 1
    v = beta2 * second_moment.at[rows].get(mode="fill", fill_value=0.0) + (1.0 - beta2) * jnp.mean(
        jnp.square(summed), axis=-1
    )
    v_hat = v / (1.0 - jnp.power(jnp.float32(beta2), row_count.astype(jnp.float32)))
    step = -learning_rate * summed / (jnp.sqrt(v_hat)[:, None] + epsilon)
    table = table.at[rows].add(step.astype(table.dtype), mode="drop")
    second_moment = second_moment.at[rows].set(v, mode="drop")
    count = count.at[rows].set(row_count, mode="drop")
    return table, second_moment, count


def sparse_bigram_step(
    table: jax.Array,
    state: SparseBigramState,
    step: jax.Array,
    ids: Int[Array, "B S"],
    row_grads: Float[Array, "B S D"],
    update: SparseBigramUpdate,
    apply_update: bool | None = None,
) -> tuple[jax.Array, SparseBigramState]:
    """Buffer this step's ``ids`` and ``row_grads``; on every ``BIGRAM_UPDATE_EVERY``-th step, apply the buffer to the
    table (``apply_row_adam``, all ranks' tokens gathered so every replica applies the same update).

    ``apply_update`` says at trace time whether this is such a step (``is_bigram_update_step``), so the step holds no
    conditional around the cross-device gather; ``None`` decides inside the step from ``step``."""
    slot = step % BIGRAM_UPDATE_EVERY
    pending_ids = state.pending_ids.at[slot].set(ids.astype(jnp.int32))
    pending_grads = state.pending_grads.at[slot].set(row_grads.astype(jnp.float32))

    def apply(operands):
        table, second_moment, count = operands
        flat_ids = reshard(pending_ids, P(None, None, None)).reshape(-1)
        flat_grads = reshard(pending_grads, P(None, None, None, None)).reshape(-1, pending_grads.shape[-1])
        return apply_row_adam(
            table,
            second_moment,
            count,
            flat_ids,
            flat_grads,
            update.learning_rate(step),
            update.beta2,
            update.epsilon,
        )

    operands = (table, state.second_moment, state.count)
    if apply_update is None:
        operands = jax.lax.cond(slot == BIGRAM_UPDATE_EVERY - 1, apply, lambda operands: operands, operands)
    elif apply_update:
        operands = apply(operands)
    table, second_moment, count = operands
    return table, SparseBigramState(
        second_moment=second_moment, count=count, pending_ids=pending_ids, pending_grads=pending_grads
    )


def is_bigram_update_step(step: int) -> bool:
    """Whether the train step at ``step`` applies the buffer (``sparse_bigram_step``'s ``apply_update``)."""
    return step % BIGRAM_UPDATE_EVERY == BIGRAM_UPDATE_EVERY - 1
