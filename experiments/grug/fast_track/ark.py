# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Attention Routing Kernels (Ark, arXiv 2612.06276), dense XLA reference.

A per-token router sends each key/value either to an exact softmax KV cache (``keep``) or to a decayed
linear-attention state; every query reads both memories under one shared normalizer (paper Eq. 5):

    o_t = [sum_kept exp(q.k_j / sqrt(d)) f_{j:t} v_j + sum_linear phi(q).phi(k_j) / sqrt(d) f_{j:t} v_j] / [same, v = 1]

with ``f_{j:t} = prod_{u=j+1..t} f_u`` a data-dependent per-head decay and ``phi = 1 + elu``. Both terms are
positive, so this is one softmax over the valid keys whose logit is ``q.k / sqrt(d) + log f_{j:t}`` for a kept key
and ``log(phi(q).phi(k) / sqrt(d)) + log f_{j:t}`` for a linear one. That form is exact and stable for any decay,
and it materializes every pair score per query block, so it costs O(S^2) like softmax attention (the paper's packed
kernels attend only the kept keys and carry the linear part as a recurrent state).

The router gets no gradient from the LM loss (``keep`` is a hard threshold). It is trained by an auxiliary loss on
detached inputs, ``approx_weight * KL(P_exp || P_mix) + budget_lambda * max(target_lin - lin_frac, 0)^2``, whose
gradient is injected into the backward (``inject_aux_grad``) so it needs no plumbing into the training loss. The
budget's ``lin_frac`` is per sequence; the paper pools it over every layer and KV group (``pooled_budget_loss``,
computed by the caller from each layer's per-sequence fractions), or it can be taken per layer.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

# Large finite negative for masked logits: keeps softmax gradients NaN-free on fully masked rows.
_MASKED_LOGIT = -1e30
# The router threshold tau = 0.5 of the paper: a key is kept when sigmoid(router_logit) > 0.5, i.e. logit > 0.
ROUTER_THRESHOLD_LOGIT = 0.0


class ArkAuxOptions(NamedTuple):
    """Static settings of the router's auxiliary loss."""

    target_lin: float
    """Target fraction of linear-routed entries, ``1 - kv_target`` (the paper's ``c*_lin``)."""
    approx_weight: float
    """Weight of the approximation KL (the repo's ``alignment_weight``)."""
    num_queries: int
    """Query positions sampled per sequence for the KL."""
    pool_budget: bool
    """The caller applies the budget pooled over layers (``pooled_budget_loss``), so the layer's own aux is the KL
    alone; otherwise the aux adds this layer's budget term."""


def feature_map(x: jax.Array) -> jax.Array:
    """``phi(x) = 1 + elu(x)``: positive, so linear-kernel scores are positive."""
    return 1.0 + jax.nn.elu(x)


def _einsum32(spec: str, a: jax.Array, b: jax.Array) -> jax.Array:
    return jnp.einsum(spec, a, b, preferred_element_type=jnp.float32)


def _pair_logits(
    q_exp: jax.Array,
    k_exp: jax.Array,
    q_lin: jax.Array,
    k_lin: jax.Array,
    cum_q: jax.Array,
    cum_k: jax.Array,
    keep_k: jax.Array,
    valid: jax.Array,
) -> jax.Array:
    """The unnormalized log-weights ``[B, H, Q, K]`` of every (query, key) pair; masked pairs get
    ``_MASKED_LOGIT``. ``q_* [B, H, Q, d]``, ``k_* [B, H, K, d]``, ``cum_* [B, H, *]`` the cumulative log decay,
    ``keep_k [B, H, K]``, ``valid [B, 1, Q, K]``."""
    scale = q_exp.shape[-1] ** -0.5
    # f_{j:t} = exp(cum_t - cum_j); zeroed off the valid (causal, same-document) pairs before any exp.
    decay = jnp.where(valid, cum_q[..., :, None] - cum_k[..., None, :], 0.0)
    exp_logit = _einsum32("bhqd,bhkd->bhqk", q_exp, k_exp) * scale
    lin_logit = jnp.log(_einsum32("bhqd,bhkd->bhqk", feature_map(q_lin), feature_map(k_lin)) * scale)
    logit = jnp.where(keep_k[:, :, None, :], exp_logit, lin_logit) + decay
    return jnp.where(valid, logit, _MASKED_LOGIT)


def _valid_pairs(pos_q: jax.Array, pos_k: jax.Array, seg_q: jax.Array, seg_k: jax.Array) -> jax.Array:
    """``[B, 1, Q, K]``: causal and in the same document. ``pos_*`` are ``[Q]``/``[K]`` or ``[B, Q]``."""
    pos_q = jnp.broadcast_to(pos_q, seg_q.shape)
    causal = pos_q[:, :, None] >= pos_k[None, None, :]
    return (causal & (seg_q[:, :, None] == seg_k[:, None, :]))[:, None]


def _ark_query_block(q_exp, k_exp, q_lin, k_lin, v, cum, keep, segment_ids, *, start: int, stop: int):
    """Outputs ``[B, H, stop - start, d]`` of queries ``start:stop`` over keys ``0:stop``, and each query's
    attention mass on kept keys ``[B, H, stop - start]``."""
    seg_q, seg_k = segment_ids[:, start:stop], segment_ids[:, :stop]
    valid = _valid_pairs(jnp.arange(start, stop), jnp.arange(stop), seg_q, seg_k)
    keep_k = keep[:, :, :stop]
    logit = _pair_logits(
        q_exp[:, :, start:stop],
        k_exp[:, :, :stop],
        q_lin[:, :, start:stop],
        k_lin[:, :, :stop],
        cum[:, :, start:stop],
        cum[:, :, :stop],
        keep_k,
        valid,
    )
    p = jax.nn.softmax(logit, axis=-1)
    out = _einsum32("bhqk,bhkd->bhqd", p.astype(v.dtype), v[:, :, :stop])
    kept_mass = jnp.sum(jax.lax.stop_gradient(p) * keep_k[:, :, None, :], axis=-1)
    return out.astype(v.dtype), kept_mass


def ark_attention(
    q_exp: jax.Array,
    k_exp: jax.Array,
    q_lin: jax.Array,
    k_lin: jax.Array,
    v: jax.Array,
    log_decay: jax.Array,
    keep: jax.Array,
    segment_ids: jax.Array,
    *,
    query_block: int,
) -> tuple[jax.Array, jax.Array]:
    """Ark mixing on the head-major layout: ``q_*, k_*, v [B, H, S, d]``, ``log_decay [B, H, S]`` (``log f_t <= 0``),
    ``keep [B, H, S]`` (bool, the softmax-cache entries), ``segment_ids [B, S]``.

    Each query block reads only keys up to its end and is rematerialized in the backward, so peak memory is
    one block's ``[B, H, query_block, S]`` scores. Returns the output ``[B, H, S, d]`` and the mean attention mass
    on kept keys (logging only)."""
    seq = q_exp.shape[2]
    if seq % query_block:
        raise ValueError(f"sequence length {seq} must be a multiple of query_block {query_block}")
    cum = jnp.cumsum(log_decay.astype(jnp.float32), axis=-1)
    outs, masses = [], []
    for start in range(0, seq, query_block):
        block = jax.checkpoint(functools.partial(_ark_query_block, start=start, stop=start + query_block))
        out, mass = block(q_exp, k_exp, q_lin, k_lin, v, cum, keep, segment_ids)
        outs.append(out)
        masses.append(mass)
    return jnp.concatenate(outs, axis=2), jnp.mean(jnp.concatenate(masses, axis=2))


def ark_router_aux(
    q_exp: jax.Array,
    k_exp: jax.Array,
    q_lin: jax.Array,
    k_lin: jax.Array,
    log_decay: jax.Array,
    router_logit: jax.Array,
    segment_ids: jax.Array,
    positions: jax.Array,
    budget_lambda: jax.Array,
    options: ArkAuxOptions,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """The router's auxiliary loss, its logging stats, and the per-sequence linear fraction ``[B]`` (hard value,
    straight-through gradient into the router). Every input but ``router_logit [B, H, S]`` is detached here, so
    the loss trains only the router.

    ``positions [B, Q]`` are the sampled query positions. For each, the KL is between the full softmax
    distribution ``P_exp`` (every valid key on the exponential kernel) and the routed mixture
    ``P_mix ∝ r_j P_exp_j + (1 - r_j) P_lin_j`` with ``r = sigmoid(router_logit)`` and ``P_lin`` every key on the
    linear kernel. The budget term (unless ``options.pool_budget``) is this layer's, per sequence,
    ``max(target_lin - lin_frac, 0)^2``, on the hard linear fraction with a straight-through gradient through
    ``sigmoid(-router_logit)``."""
    q_exp, k_exp, q_lin, k_lin, log_decay = jax.lax.stop_gradient((q_exp, k_exp, q_lin, k_lin, log_decay))
    seq = q_exp.shape[2]
    cum = jnp.cumsum(log_decay.astype(jnp.float32), axis=-1)

    def rows(x):  # [B, H, S, ...] -> the sampled query rows [B, H, Q, ...]
        idx = positions[:, None, :].reshape(positions.shape[0], 1, -1, *([1] * (x.ndim - 3)))
        return jnp.take_along_axis(x, idx, axis=2)

    seg_q = jnp.take_along_axis(segment_ids, positions, axis=1)
    valid = _valid_pairs(positions, jnp.arange(seq), seg_q, segment_ids)
    all_kept = jnp.ones(router_logit.shape, jnp.bool_)
    log_p_exp = jax.nn.log_softmax(
        _pair_logits(rows(q_exp), k_exp, rows(q_lin), k_lin, rows(cum), cum, all_kept, valid), axis=-1
    )
    log_p_lin = jax.nn.log_softmax(
        _pair_logits(rows(q_exp), k_exp, rows(q_lin), k_lin, rows(cum), cum, ~all_kept, valid), axis=-1
    )
    z = router_logit.astype(jnp.float32)[:, :, None, :]
    mix = jnp.logaddexp(jax.nn.log_sigmoid(z) + log_p_exp, jax.nn.log_sigmoid(-z) + log_p_lin)
    log_p_mix = jax.nn.log_softmax(jnp.where(valid, mix, _MASKED_LOGIT), axis=-1)
    p_exp = jnp.where(valid, jnp.exp(log_p_exp), 0.0)
    kl = jnp.sum(p_exp * (log_p_exp - log_p_mix), axis=-1)
    approx = jnp.mean(kl)

    soft_lin = jax.nn.sigmoid(-router_logit.astype(jnp.float32))
    hard_lin = (router_logit <= ROUTER_THRESHOLD_LOGIT).astype(jnp.float32)
    lin_ste = soft_lin + jax.lax.stop_gradient(hard_lin - soft_lin)
    lin_frac_per_seq = jnp.mean(lin_ste, axis=(1, 2))
    aux = options.approx_weight * approx
    stats = {}
    if not options.pool_budget:
        budget = pooled_budget_loss(lin_frac_per_seq[None], options.target_lin)
        aux = aux + jax.lax.stop_gradient(budget_lambda) * budget
        stats["budget_loss"] = jax.lax.stop_gradient(budget)

    stats |= {
        "approx_kl": jax.lax.stop_gradient(approx),
        "lin_frac": jnp.mean(hard_lin),
        "kv_frac_head": 1.0 - jnp.mean(hard_lin, axis=(0, 2)),
        "router_prob": jnp.mean(jax.nn.sigmoid(jax.lax.stop_gradient(router_logit).astype(jnp.float32))),
        "log_decay_head": jnp.mean(log_decay.astype(jnp.float32), axis=(0, 2)),
    }
    return aux, stats, lin_frac_per_seq


def pooled_budget_loss(lin_frac: jax.Array, target_lin: float) -> jax.Array:
    """The paper's budget term: ``lin_frac [L, B]`` (per layer and sequence, equal-sized layers) is pooled over the
    layers per sequence, then ``mean_b max(target_lin - pooled_b, 0)^2``."""
    pooled = jnp.mean(lin_frac, axis=0)
    return jnp.mean(jnp.square(jnp.maximum(target_lin - pooled, 0.0)))


@jax.custom_vjp
def inject_aux_grad(x: jax.Array, aux: jax.Array) -> jax.Array:
    """Identity on ``x``; in the backward, ``aux`` receives cotangent 1, so its gradient is added to the
    training gradient as if ``aux`` were a term of the loss."""
    del aux
    return x


def _inject_fwd(x, aux):
    return x, jnp.zeros_like(aux)


def _inject_bwd(zeros_like_aux, g):
    return g, jnp.ones_like(zeros_like_aux)


inject_aux_grad.defvjp(_inject_fwd, _inject_bwd)


def sample_query_positions(token_ids: jax.Array, num_queries: int) -> jax.Array:
    """``[B, num_queries]`` uniform positions per sequence, seeded from the tokens (the forward has no PRNG key),
    so each batch draws fresh positions."""
    batch, seq = token_ids.shape
    key = jax.random.fold_in(jax.random.key(0), jnp.sum(token_ids.astype(jnp.uint32)))
    return jax.random.randint(key, (batch, num_queries), 0, seq)


def ark_budget_update(
    lam: jax.Array,
    deficit_ema: jax.Array,
    lin_frac: jax.Array,
    first_step: jax.Array,
    *,
    target_lin: float,
    lr: float,
    lam_max: float,
    momentum: float,
) -> tuple[jax.Array, jax.Array]:
    """The paper's adaptive budget weight: an EMA of the signed deficit ``target_lin - lin_frac`` (initialized to the
    first deficit), then ``lam <- clip(lam + lr * ema, 0, lam_max)``. Under budget raises ``lam``."""
    deficit = target_lin - lin_frac
    ema = jnp.where(first_step, deficit, momentum * deficit_ema + (1.0 - momentum) * deficit)
    return jnp.clip(lam + lr * ema, 0.0, lam_max), ema
