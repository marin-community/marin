# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mochi token-mean PPO and the optional score-centering correction for truncated importance sampling."""

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import PartitionSpec as P
from levanter.grug.sharding import _current_mesh, _reshard_for_shard_map, keep_reduced
from levanter.sharding import partition_spec_of

_LOG_RATIO_BOUND = 20.0
_TAIL_FLOOR = 1e-6
_MASS_TOLERANCE = 1e-4
_PROJECTION_ROWS = 1024


@dataclass(frozen=True)
class PolicyConfig:
    temperature: float
    eps_clip_low: float = 0.2
    eps_clip_high: float = 0.2
    tis_cap: float = 2.0

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.temperature, self.eps_clip_low, self.eps_clip_high, self.tis_cap)):
            raise ValueError("Policy parameters must be finite")
        if self.temperature <= 0 or not 0 <= self.eps_clip_low < 1 or self.eps_clip_high < 0 or self.tis_cap <= 0:
            raise ValueError("Invalid PPO/TIS parameters")


class HeadScores(NamedTuple):
    """Log probabilities of the same candidates under the current, behavior and optional old policies."""

    current: jax.Array
    behavior: jax.Array
    old: jax.Array | None = None


def _bounded(value, low, high):
    # Match torch.clamp's unit derivative exactly at the bounds.
    return jnp.where(value < low, low, jnp.where(value > high, high, value))


def _tis_weights(old, behavior, config: PolicyConfig):
    return jnp.exp(jnp.minimum(old - behavior, math.log(config.tis_cap)))


def _centered_term(head: HeadScores, advantages, valid, config: PolicyConfig):
    """Collapse the omitted tail using its measured mass and the zero mean of the policy score."""
    fill = -math.log(head.current.shape[-1] + 1)
    current = jnp.where(valid[..., None], head.current, fill)
    old = lax.stop_gradient(current if head.old is None else jnp.where(valid[..., None], head.old, fill))
    behavior = lax.stop_gradient(jnp.where(valid[..., None], head.behavior, fill))
    p, o, q = (jnp.exp(scores) for scores in (current, old, behavior))

    def tail(mass):
        total = mass.sum(-1)
        # Invalid heads invalidate the update even under jit, where Python exceptions are unavailable.
        return jnp.where(total <= 1 + _MASS_TOLERANCE, jnp.maximum(1 - total, _TAIL_FLOOR), jnp.nan)

    pt, ot, qt = map(tail, (p, o, q))
    delta = current - old
    ratio = jnp.exp(_bounded(delta, -_LOG_RATIO_BOUND, _LOG_RATIO_BOUND))
    tis = _tis_weights(old, behavior, config)
    low, high = 1 - config.eps_clip_low, 1 + config.eps_clip_high
    active = jnp.where(advantages[..., None] >= 0, ratio <= high, ratio >= low)
    # Match the sampled clamp's unit derivative at both endpoints and zero outside.
    # The tail floor keeps the modeled tail log ratio within the bounds.
    active &= jnp.abs(delta) <= _LOG_RATIO_BOUND
    tail_active = jnp.where(advantages >= 0, pt / ot <= high, pt / ot >= low)
    tail_coeff = qt / pt * jnp.minimum(ot / qt, config.tis_cap) * (pt / ot) * tail_active
    coeff = lax.stop_gradient(q * tis * ratio * active - tail_coeff[..., None] * p)
    return advantages * (coeff * current).sum(-1)


def policy_token_losses(
    current: jax.Array,
    *,
    advantages: jax.Array,
    loss_mask: jax.Array,
    rollout_logprobs: jax.Array,
    old_logprobs: jax.Array | None,
    correction_weights: jax.Array | None,
    config: PolicyConfig,
    head: HeadScores | None = None,
) -> jax.Array:
    """Return one partition's per-token numerator terms. Divide their sum once by the global mask weight.

    A single forward can supply the detached old scores when one optimizer update sees the entire
    batch with frozen routes. With separate scoring, SkyRL supplies the old scores and TIS weights.
    When centering with a candidate head, supplied correction weights must use the same
    truncated old-to-behavior probability ratio and cap as the candidate scores.
    """
    valid = loss_mask > 0
    current = jnp.where(valid, current, 0)
    advantages = lax.stop_gradient(jnp.where(valid, advantages, 0))
    old = lax.stop_gradient(current if old_logprobs is None else jnp.where(valid, old_logprobs, 0))
    if correction_weights is None:
        behavior = jnp.where(valid, rollout_logprobs, 0)
        correction_weights = _tis_weights(old, behavior, config)
    weights = lax.stop_gradient(jnp.where(valid, correction_weights, 0))
    ratio = jnp.exp(_bounded(current - old, -_LOG_RATIO_BOUND, _LOG_RATIO_BOUND))
    clipped = _bounded(ratio, 1 - config.eps_clip_low, 1 + config.eps_clip_high)
    values = jnp.maximum(-advantages * ratio, -advantages * clipped) * weights
    if head is not None:
        if (old_logprobs is None) != (head.old is None):
            raise ValueError("Sampled and candidate old scores must come from the same forward pass")
        values += _centered_term(head, advantages, valid, config)
    return values * lax.stop_gradient(loss_mask)


def policy_loss_sum(
    current: jax.Array,
    *,
    advantages: jax.Array,
    loss_mask: jax.Array,
    rollout_logprobs: jax.Array,
    old_logprobs: jax.Array | None,
    correction_weights: jax.Array | None,
    config: PolicyConfig,
    head: HeadScores | None = None,
) -> jax.Array:
    """Sum one partition's numerator. Divide once by global mask weight across the whole optimizer batch."""
    return jnp.sum(
        policy_token_losses(
            current,
            advantages=advantages,
            loss_mask=loss_mask,
            rollout_logprobs=rollout_logprobs,
            old_logprobs=old_logprobs,
            correction_weights=correction_weights,
            config=config,
            head=head,
        )
    )


def selected_logprobs(
    hidden: jax.Array, projection: jax.Array, ids: jax.Array, *, loss_mask: jax.Array, temperature: float
) -> jax.Array:
    """Return scores for the sampled action and any requested candidates."""
    scores, _ = projection_statistics(
        hidden, projection, ids, loss_mask=loss_mask, temperature=temperature, report_entropy=False
    )
    return scores


def projection_statistics(
    hidden: jax.Array,
    projection: jax.Array,
    ids: jax.Array,
    *,
    loss_mask: jax.Array,
    temperature: float,
    report_entropy: bool,
) -> tuple[jax.Array, jax.Array | None]:
    """Return temperature-scaled log probabilities and optional detached entropy.

    IDs and scores have shape [batch, position, candidates]. Entropy has shape
    [batch, position] when requested. Only positions with positive loss mask
    have defined scores and entropy.
    """

    def local(x, w, indices, mask):
        rows = math.prod(x.shape[:-1])
        block = min(_PROJECTION_ROWS, rows)
        padding = -rows % block

        def blocked(array):
            flat = array.reshape((rows, -1))
            return jnp.pad(flat, ((0, padding), (0, 0))).reshape((-1, block, flat.shape[-1]))

        def project(activations, weights, candidates, *, entropy=False):
            logits = (activations @ weights).astype(jnp.float32) / temperature
            selected = jnp.take_along_axis(logits, candidates, axis=-1)
            if not entropy:
                return selected - jax.nn.logsumexp(logits, axis=-1, keepdims=True), None
            # Compute H = log Z - E[logit] with shifted logits, before the
            # forward releases this block. Backward only needs selected scores.
            maximum = jnp.max(logits, axis=-1, keepdims=True)
            shifted = logits - maximum
            unnormalized = jnp.exp(shifted)
            total = unnormalized.sum(axis=-1, keepdims=True)
            log_total = jnp.log(total)
            mean = (unnormalized * shifted).sum(axis=-1, keepdims=True) / total
            return selected - (maximum + log_total), (log_total - mean)[..., 0]

        # The head has already been gathered, so each shard can run a different
        # number of blocks. Dynamic loop bounds require an explicit transpose.
        @jax.custom_vjp
        def score(activations, weights, candidates, active, count):
            def forward(i, output):
                index = active[i]
                scores, entropies = output
                selected, entropy = project(activations[index], weights, candidates[index], entropy=report_entropy)
                if entropies is not None:
                    entropies = entropies.at[index].set(entropy)
                return scores.at[index].set(selected), entropies

            entropies = jnp.zeros(candidates.shape[:-1], jnp.float32) if report_entropy else None
            return lax.fori_loop(0, count, forward, (jnp.zeros(candidates.shape, jnp.float32), entropies))

        def score_forward(activations, weights, candidates, active, count):
            inputs = (activations, weights, candidates, active, count)
            return score(*inputs), inputs

        def score_backward(saved, grad):
            activations, weights, candidates, active, count = saved

            def backward(i, carry):
                dx, dw = carry
                index = active[count - 1 - i]
                _, pullback = jax.vjp(project, activations[index], weights, candidates[index])
                da, d_proj, _ = pullback((grad[0][index], None))
                return dx.at[index].set(da), dw + d_proj.astype(jnp.float32)

            # A BF16 sum over 64 blocks can lose entire blocks. Round only after
            # accumulating all projection gradients in reverse order.
            init = jnp.zeros_like(activations), jnp.zeros(weights.shape, jnp.float32)
            dx, dw = lax.fori_loop(0, count, backward, init)
            return dx, dw.astype(weights.dtype), None, None, None

        score.defvjp(score_forward, score_backward)
        selected = jnp.any(blocked(mask) > 0, axis=(1, 2))
        active = jnp.nonzero(selected, size=selected.size)[0]
        scores, entropy = score(blocked(x), w, blocked(indices), active, selected.sum())
        scores = scores.reshape((-1, indices.shape[-1]))[:rows].reshape(indices.shape)
        if entropy is not None:
            entropy = lax.stop_gradient(entropy.reshape(-1)[:rows].reshape(mask.shape))
        return scores, entropy

    mesh = _current_mesh()
    if mesh is None or mesh.empty:
        return local(hidden, projection, ids, loss_mask)
    spec = partition_spec_of(hidden)
    if spec is None or spec[-1] is not None:
        raise ValueError("The output projection requires token-sharded hidden states with replicated channels")
    token_spec = P(spec[0], spec[1], None)
    mask_spec = P(spec[0], spec[1])
    head_spec = keep_reduced(P(None, None), projection)
    return jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(token_spec, head_spec, token_spec, mask_spec),
        out_specs=(token_spec, mask_spec if report_entropy else None),
        check_vma=False,
    )(
        _reshard_for_shard_map(hidden, mesh, token_spec),
        _reshard_for_shard_map(projection, mesh, head_spec),
        _reshard_for_shard_map(ids, mesh, token_spec),
        _reshard_for_shard_map(loss_mask, mesh, mask_spec),
    )
