# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sharded QB routing-bias estimation: each expert's threshold from a histogram of routing margins."""

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard

try:
    from jax.shard_map import shard_map
except ModuleNotFoundError:
    from jax.experimental.shard_map import shard_map


def bincount_upper_quantile(
    s_local: jax.Array,
    *,
    num_experts: int,
    n_bins: int,
    lo: jax.Array,
    hi: jax.Array,
    target_rank: float | jax.Array,
    batch_axes: tuple[str, ...],
    token_weight: jax.Array | None = None,
) -> jax.Array:
    """Per-expert (1-K/E) upper quantile of ``s_local`` via one fused bincount over ``[lo, hi]``.

    ``target_rank`` is the number of tokens at or above each expert's threshold: a scalar, or one per expert.
    ``token_weight`` (``[T_local]`` or ``[T_local, E]``, 0 or 1) leaves the zero-weight tokens (or token-expert
    pairs) out of the histogram.

    Runs inside a ``shard_map``: a single ``jnp.bincount`` over an expert-major flat index
    (``expert*n_bins + bin``, clip-to-edge) builds the local per-expert histogram, one integer ``psum``
    pools it globally, and beta is read from the top-cumulative counts, interpolated in the crossing bin.
    """
    bin_width = (hi - lo) / n_bins
    expert_ids = jnp.arange(num_experts, dtype=jnp.int32)[None, :]
    idx = jnp.clip(((s_local - lo) / bin_width).astype(jnp.int32), 0, n_bins - 1)
    flat = (expert_ids * n_bins + idx).reshape(-1)
    if token_weight is None:
        local_counts = jnp.bincount(flat, length=num_experts * n_bins).reshape(num_experts, n_bins)
        counts = jax.lax.psum(local_counts, axis_name=batch_axes).astype(jnp.float32)
    else:
        w = token_weight.astype(jnp.float32)
        weights = jnp.broadcast_to(w if w.ndim == 2 else w[:, None], s_local.shape).reshape(-1)
        local_counts = jnp.bincount(flat, weights=weights, length=num_experts * n_bins).reshape(num_experts, n_bins)
        counts = jax.lax.psum(local_counts, axis_name=batch_axes)
    cum_from_top = jnp.cumsum(counts[:, ::-1], axis=-1)[:, ::-1]  # #{margins in bins >= b}
    target_rank = jnp.broadcast_to(jnp.asarray(target_rank, jnp.float32), (num_experts,))
    bstar = jnp.clip(jnp.sum((cum_from_top >= target_rank[:, None]).astype(jnp.int32), axis=-1) - 1, 0, n_bins - 1)
    ct_b = jnp.take_along_axis(cum_from_top, bstar[:, None], axis=-1)[:, 0]
    h_b = jnp.take_along_axis(counts, bstar[:, None], axis=-1)[:, 0]
    lower_edge = lo + bstar.astype(jnp.float32) * bin_width
    return lower_edge + bin_width * (ct_b - target_rank) / jnp.maximum(h_b, 1.0)


def qb_beta_hist(
    s_ma: jax.Array,
    mesh: jax.sharding.AbstractMesh,
    *,
    target_share: float | jax.Array,
    num_experts: int,
    n_bins: int,
    batch_axes: tuple[str, ...],
    token_weight: jax.Array | None = None,
    expert_allowed: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Global (1-K/E)-quantile of the logit margins over the live ``[min, max]`` grid (this step's).

    A ``pmin``/``pmax`` sets the grid to the exact current range of the margins, then
    ``bincount_upper_quantile`` reads the per-expert threshold. Replaces the per-device ``top_k`` +
    ``pmean`` estimate with a smoother global quantile at the cost of the per-expert count reduction.
    ``target_share`` is the fraction of tokens each expert should take (``K/E``), or one per expert.
    ``token_weight`` (``[T]``, 0 or 1, sharded like ``s_ma``'s rows) leaves the zero-weight tokens out of the
    quantile; ``target_share`` then applies to the weighted token count. ``expert_allowed`` (``[T, E]`` bool) also
    leaves out each expert's margins on the tokens that may not select it, so an expert open to only some tokens
    still takes ``target_share`` of all tokens' selections, from the tokens it may serve.

    Returns ``(beta, margin_min, margin_max)``: the per-expert threshold plus the live margin range
    (the grid ``lo``/``hi``), surfaced for logging.
    """
    share = reshard(jnp.broadcast_to(jnp.asarray(target_share, jnp.float32), (num_experts,)), P())
    weighted = token_weight is not None or expert_allowed is not None
    weight = reshard(
        (token_weight if token_weight is not None else jnp.ones((s_ma.shape[0],), jnp.float32)).astype(jnp.float32),
        P(batch_axes),
    )
    allowed = reshard(
        (expert_allowed if expert_allowed is not None else jnp.ones((1, num_experts), bool)).astype(jnp.float32),
        P(batch_axes, None) if expert_allowed is not None else P(),
    )

    def _fn(
        s_local: jax.Array, share: jax.Array, w_local: jax.Array, a_local: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        # pmin/pmax have no autodiff rule and the range is a control quantity, so detach their inputs;
        # the bincount path drops tangents at the integer bin cast, so it needs none downstream either.
        lo = jax.lax.pmin(jax.lax.stop_gradient(jnp.min(s_local)), axis_name=batch_axes)
        hi = jax.lax.pmax(jax.lax.stop_gradient(jnp.max(s_local)), axis_name=batch_axes)
        hi_grid = jnp.maximum(hi, lo + 1e-6)  # guard a degenerate all-equal range
        # Tokens at/above beta per expert.
        total = jax.lax.psum(jnp.sum(w_local), axis_name=batch_axes) if weighted else float(s_ma.shape[0])
        beta = bincount_upper_quantile(
            s_local,
            num_experts=num_experts,
            n_bins=n_bins,
            lo=lo,
            hi=hi_grid,
            target_rank=total * share,
            batch_axes=batch_axes,
            token_weight=(w_local[:, None] * a_local) if weighted else None,
        )
        return beta, lo, hi  # surface the live margin range for logging

    a_spec = P(batch_axes, None) if expert_allowed is not None else P()
    return shard_map(
        _fn, mesh=mesh, in_specs=(P(batch_axes, None), P(), P(batch_axes), a_spec), out_specs=(P(), P(), P())
    )(s_ma, share, weight, allowed)


def weighted_expert_counts(
    selected: jax.Array,
    weight: jax.Array,
    mesh: jax.sharding.AbstractMesh,
    *,
    num_experts: int,
    batch_axes: tuple[str, ...],
) -> jax.Array:
    """``[E]`` selections per expert, each token's ``K`` selections weighted by its ``weight`` (``[T]``), summed
    over every shard."""

    def _fn(sel: jax.Array, w: jax.Array) -> jax.Array:
        weights = jnp.broadcast_to(w.astype(jnp.float32)[:, None], sel.shape).reshape(-1)
        local = jnp.bincount(sel.reshape(-1), weights=weights, length=num_experts)
        return jax.lax.psum(local, axis_name=batch_axes)

    return shard_map(_fn, mesh=mesh, in_specs=(P(batch_axes, None), P(batch_axes)), out_specs=P())(
        reshard(selected, P(batch_axes, None)), reshard(weight, P(batch_axes))
    )
