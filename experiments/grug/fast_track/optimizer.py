# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from levanter.optim.config import OptimizerConfig, _convert_frac_or_steps
from levanter.optim.util import CoefficientType
from levanter.utils.jax_utils import leaf_key_paths

from experiments.grug.fast_track.adamh import scale_by_adamh
from experiments.grug.fast_track.grugmuon_stacked import _grug_scale_with_muon, _target_named_sharding


def _named_scope_transform(name: str, tx: optax.GradientTransformation) -> optax.GradientTransformation:
    """``tx`` with its update traced under ``jax.named_scope(name)`` (attributes the group's kernels in profiles)."""

    def update_fn(updates, state, params=None):
        with jax.named_scope(name):
            return tx.update(updates, state, params)

    return optax.GradientTransformation(tx.init, update_fn)


ATTN_RES_QUERY_GROUP = "attn_res_query"
SCONV_GROUP = "sconv"
_SCONV_LEAF = re.compile(r"(?:^|\.)sconv_\w+\.weight$")


def clip_split_attn_res_norm(max_norm: float, attn_res_max_norm: float, labels_fn) -> optax.GradientTransformation:
    """Two global-norm clips: the ``attn_res_query`` leaves on their own norm, every other leaf on the rest.

    One global clip lets the AttnRes pseudo-query gradients (most of the global norm at d2048) set the clip
    scale of the whole model; splitting it keeps the other leaves' clip on their own norm."""

    def init_fn(params):
        del params
        return optax.EmptyState()

    def update_fn(updates, state, params=None):
        del params
        leaves, treedef = jax.tree.flatten(updates)
        labels = treedef.flatten_up_to(labels_fn(updates))
        is_query = [label == ATTN_RES_QUERY_GROUP for label in labels]

        def group_norm(query: bool) -> jax.Array:
            squares = [
                jnp.sum(jnp.square(u.astype(jnp.float32))) for u, q in zip(leaves, is_query, strict=True) if q == query
            ]
            return jnp.sqrt(sum(squares)) if squares else jnp.zeros((), jnp.float32)

        rest_scale = jnp.minimum(1.0, max_norm / (group_norm(False) + 1e-12))
        query_scale = jnp.minimum(1.0, attn_res_max_norm / (group_norm(True) + 1e-12))
        scaled = [
            (u * (query_scale if q else rest_scale)).astype(u.dtype) for u, q in zip(leaves, is_query, strict=True)
        ]
        return treedef.unflatten(scaled), state

    return optax.GradientTransformation(init_fn, update_fn)


class NormuonAxis(StrEnum):
    """Which rows ``scale_by_expert_normuon`` normalizes in each expert matrix."""

    LONG = "long"
    """The long-axis rows: the hidden coordinates."""
    NEURON = "neuron"
    """The short-axis rows: the expert's neurons (the intermediate axis, shorter than hidden in every rung)."""


def _normuon_stat_axis(shape: tuple[int, ...], axis: NormuonAxis) -> int:
    """The axis ``scale_by_expert_normuon`` averages over (one EMA per row along the other)."""
    long_rows_axis = -1 if shape[-2] >= shape[-1] else -2
    if axis == NormuonAxis.LONG:
        return long_rows_axis
    return -2 if long_rows_axis == -1 else -1


def scale_by_expert_normuon(beta2: float, eps: float, axis: NormuonAxis) -> optax.GradientTransformation:
    """NorMuon row normalization on the rank-4 leaves (the stacked routed experts ``[L, E, a, b]``; other matrices
    pass through). Per expert matrix, each row along ``axis`` keeps an EMA ``v`` of its mean-square update;
    the update is divided by ``sqrt(v)`` and rescaled to its incoming Frobenius norm. The rescale makes the zero
    init's bias uniform across rows, so it needs no bias correction."""

    def init_fn(params):
        def init(p):
            if p.ndim != 4:
                return jnp.zeros((), jnp.float32)
            stat_axis = _normuon_stat_axis(p.shape, axis)
            shape = list(p.shape)
            shape[stat_axis] = 1
            nu = jnp.zeros(shape, jnp.float32)
            sharding = _target_named_sharding(p)
            if sharding is None:
                return nu
            # The param's sharding with the averaged (size-1) axis replicated.
            spec = list(sharding.spec) + [None] * (p.ndim - len(sharding.spec))
            spec[stat_axis] = None
            return jax.sharding.reshard(nu, jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec(*spec)))

        return jax.tree.map(init, params)

    def update_fn(updates, state, params=None):
        del params

        def one(u, state_nu):
            nu = state_nu
            if u.ndim != 4:
                return u, nu
            x = u.astype(jnp.float32)
            nu = beta2 * nu + (1.0 - beta2) * jnp.mean(
                jnp.square(x), axis=_normuon_stat_axis(u.shape, axis), keepdims=True
            )
            normed = x / (jnp.sqrt(nu) + eps)
            ratio = jnp.sqrt(
                jnp.sum(jnp.square(x), axis=(-2, -1), keepdims=True)
                / (jnp.sum(jnp.square(normed), axis=(-2, -1), keepdims=True) + 1e-30)
            )
            sharding = _target_named_sharding(state_nu)
            if sharding is not None:
                nu = jax.sharding.reshard(nu, sharding)  # keep the state's layout step to step
            return (normed * ratio).astype(u.dtype), nu

        leaves, treedef = jax.tree.flatten(updates)
        outs = [one(u, nu) for u, nu in zip(leaves, treedef.flatten_up_to(state), strict=True)]
        return treedef.unflatten([o[0] for o in outs]), treedef.unflatten([o[1] for o in outs])

    return optax.GradientTransformation(init_fn, update_fn)


def _match_named_update_sharding() -> optax.GradientTransformation:
    """Restore named mesh sharding without touching single-device arrays."""

    def init_fn(params):
        del params
        return optax.EmptyState()

    def update_fn(updates, state, params=None):
        if params is None:
            return updates, state
        updates = _match_named_sharding_to_params(updates, params)
        return updates, state

    return optax.GradientTransformation(init_fn, update_fn)


def _match_named_sharding_to_params(updates, params):
    def match_sharding(update, param):
        if update is None:
            return None
        target_sharding = _target_named_sharding(param)
        if target_sharding is None:
            return update
        return jax.sharding.reshard(update, target_sharding)

    return jax.tree.map(match_sharding, updates, params, is_leaf=lambda x: x is None)


def _pin_sharding(x, ref):
    """Reshard ``x`` to ``ref``'s named sharding so a following norm reduces correctly.

    ``new_param`` is a computed intermediate; leaving it with an SPMD-inferred sharding lets the sharded
    ``norm(new_param)`` over-count and collapse the tensor (issue #8073). This reshard is a same-layout
    no-op at runtime.
    """
    sharding = _target_named_sharding(ref)
    return jax.sharding.reshard(x, sharding) if sharding is not None else x


def _scale_invariant_hyperball_updates(params, direction_updates, learning_rate):
    """MuonH hyperball step: move along the orthogonalized direction, then project back to the
    parameter's Frobenius sphere (scale-invariant update). Stacked leaves take one sphere per layer."""
    direction_updates = _match_named_sharding_to_params(direction_updates, params)

    def scale_invariant_update(param, update):
        if update is None:
            return None
        if not hasattr(param, "ndim"):
            return update
        if param.ndim == 2:
            # jnp.linalg.norm over a sharded matrix mis-lowers under SPMD and over-counts (issue #8073);
            # sum-of-squares in float32 plus a same-layout reshard of the intermediate reduces correctly.
            param_norm = jnp.sqrt(jnp.sum(jnp.square(param.astype(jnp.float32))))
            update_norm = jnp.sqrt(jnp.sum(jnp.square(update.astype(jnp.float32))))
            new_param = param - learning_rate * update * param_norm / jnp.maximum(update_norm, 1e-10)
            new_param = _pin_sharding(new_param, param)
            new_param_norm = jnp.sqrt(jnp.sum(jnp.square(new_param.astype(jnp.float32))))
            return new_param / jnp.maximum(new_param_norm, 1e-10) * param_norm - param

        axes = tuple(range(1, param.ndim))
        param_norm = jnp.sqrt(jnp.sum(jnp.square(param), axis=axes, keepdims=True))
        update_norm = jnp.sqrt(jnp.sum(jnp.square(update), axis=axes, keepdims=True))
        new_param = param - learning_rate * update * param_norm / jnp.maximum(update_norm, 1e-10)
        new_param = _pin_sharding(new_param, param)  # correct the sharded norm reduction (issue #8073)
        new_param_norm = jnp.sqrt(jnp.sum(jnp.square(new_param), axis=axes, keepdims=True))
        return new_param / jnp.maximum(new_param_norm, 1e-10) * param_norm - param

    return jax.tree.map(scale_invariant_update, params, direction_updates, is_leaf=lambda x: x is None)


# Power iterations per step for sigma_1 (warm-started from the previous step's vector), and at init (cold).


# KDA-layer leaves (``kda_blocks.stacked.attn.<leaf>``) and their update rules. The q/k/v/o and
# output-gate matrices and the random-init ``kda_dd_rope`` angle projections (w_rot_down/w_rot_up) take the
# MuonH catch-all, the ShortConv kernels and output-norm scale are ``.weight`` leaves (Adam), and the zero-init
# angle amplitude ``rot_scale`` is on the generic Adam list.
_KDA_ATTN_LEAF = re.compile(r"kda_blocks(?:_tail|_rest)?\.stacked\.attn\.(\w+)")
# Low-rank forget gate, per-head A_log, per-channel dt_bias and the zero-init push / erase-gate
# projections (MuonH cannot move a zero matrix): Adam (no weight decay).
_KDA_ADAM_LEAVES = frozenset({"w_a_down", "w_a_up", "a_log", "dt_bias", "push_decay", "w_push", "w_erase", "beta_scale"})
# Write-strength projection: MuonH at ``kda_beta_lr_mult`` x the MuonH LR.
_KDA_BETA_LEAF = "w_beta"
# Low-rank write-strength MLP (``kda_beta_rank``): LR group chosen by ``kda_beta_mlp_group``.
_KDA_BETA_MLP_LEAVES = frozenset({"w_beta_down", "w_beta_up"})


def _kda_leaf(path_lower: str) -> str | None:
    match = _KDA_ATTN_LEAF.fullmatch(path_lower)
    return None if match is None else match.group(1)


def _is_gate_or_router_weight(path_lower: str) -> bool:
    """True for exactly the ``attn_gate``, MoE ``router`` and SwitchHead gate weight leaves.

    Matches the leaf attribute name at the end of the path, so it selects ``...attn.attn_gate`` and
    ``...mlp.router`` but not the separate ``...mlp.router_bias`` leaf.
    """
    return path_lower.endswith(
        (
            ".attn_gate",
            ".attn_gate_up",
            ".router",
            ".router_down",
            ".router_up",
            ".switch_v_gate",
            ".switch_o_gate",
            ".mix_gate",
            ".kv_mix_gate",
            ".latent_up_gate",
            ".latent_width_gate",
            ".latent_mix_in_gate",
            ".latent_mix_out_gate",
        )
    )


def _is_router_weight(path_lower: str) -> bool:
    """True for the MoE router weight leaves (full-rank ``router`` or low-rank ``router_down`` / ``router_up``)."""
    return path_lower.endswith((".mlp.router", ".mlp.router_down", ".mlp.router_up"))


def _is_zero_centered_gain(path_lower: str) -> bool:
    """True for the ``gamma`` leaves of zero-centered RMSNorms (``zero_centered_gains``)."""
    return path_lower.endswith(".gamma")


def _adam_decay_coefficients(params, gate_router_weight_decay: float, gain_weight_decay: float):
    """Per-leaf decoupled weight decay of the ``adam`` group: ``gate_router_weight_decay`` on the
    ``attn_gate`` and ``router`` weight leaves, ``gain_weight_decay`` on the zero-centered norm gains
    (decaying ``gamma`` pulls the gain ``1 + gamma`` toward 1), 0 everywhere else."""
    paths = leaf_key_paths(params)

    def coefficient(_, path):
        path_lower = (".".join(path) if isinstance(path, (list, tuple)) else str(path)).lower()
        if _is_gate_or_router_weight(path_lower):
            return gate_router_weight_decay
        if _is_zero_centered_gain(path_lower):
            return gain_weight_decay
        return 0.0

    return jax.tree.map(coefficient, params, paths)


def _ademamix_beta3_schedule(beta1: float, beta3: float, total_steps: int):
    """AdEMAMix's beta3 warmup: linear in half-life from ``beta1``'s to ``beta3``'s over ``total_steps``."""
    log_b1, log_b3 = jnp.log(beta1), jnp.log(beta3)

    def schedule(step):
        frac = jnp.clip(step / total_steps, 0.0, 1.0)
        return jnp.exp(log_b1 * log_b3 / ((1 - frac) * log_b3 + frac * log_b1))

    return schedule


def _scale_by_adam_decoupled_decay(
    adam: optax.GradientTransformation, weight_decay: float, gain_weight_decay: float, total_steps: int
) -> optax.GradientTransformation:
    """``scale_by_adam`` plus decoupled weight decay on ``attn_gate`` and the ``router`` weight (and
    ``gain_weight_decay`` on the zero-centered norm gains), annealed linearly to 0 over ``total_steps``.
    The coefficient reads the Adam ``count`` and the state stays ``ScaleByAdamState``, so a checkpoint
    written without decay resumes at the right step with its moments intact.

    ``cautious_decay`` (arXiv 2510.12402, Algorithm 1): decay only the coordinates where the Adam update
    ``u`` and the parameter agree in sign, ``u + lambda I(u x >= 0) x``, i.e. where the update already
    shrinks the magnitude."""

    def init_fn(params):
        return adam.init(params)

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("_scale_by_adam_decoupled_decay requires params for decoupled decay")
        step = optax.tree_utils.tree_get(state, "count")
        updates, next_state = adam.update(updates, state, params)
        anneal = jnp.clip(1.0 - step / total_steps, 0.0, None)
        coefficients = _adam_decay_coefficients(params, weight_decay, gain_weight_decay)

        def decay(u, p, c):
            if not c:
                return u
            return u + anneal * c * p

        updates = jax.tree.map(decay, updates, params, coefficients)
        return updates, next_state

    return optax.GradientTransformation(init_fn, update_fn)


def _fixed_decoupled_decay(weight_decay: float) -> optax.GradientTransformation:
    """``u + weight_decay * p`` on every leaf, not annealed. Followed by ``scale(-lr)`` this is AdamW's decoupled
    decay, ``p <- p (1 - lr_t weight_decay) - lr_t u``."""

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("_fixed_decoupled_decay requires params")
        return jax.tree.map(lambda u, p: u + weight_decay * p, updates, params), state

    return optax.GradientTransformation(lambda params: optax.EmptyState(), update_fn)


def _matrix_decoupled_decay(weight_decay: float) -> optax.GradientTransformation:
    """``_fixed_decoupled_decay`` on the leaves of rank 2 or more only."""

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("_matrix_decoupled_decay requires params")
        return jax.tree.map(lambda u, p: u + weight_decay * p if p.ndim >= 2 else u, updates, params), state

    return optax.GradientTransformation(lambda params: optax.EmptyState(), update_fn)


def _row_norms(x: jax.Array) -> jax.Array:
    return jnp.sqrt(jnp.sum(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True))


def scale_by_row_sphere_adam(b1: float, b2: float, eps: float, learning_rate: jax.Array) -> optax.GradientTransformation:
    """Row-wise AdamH for an embedding table ``[rows, D]``: the plain Adam step ``p - lr u``, then each row
    rescaled back to its norm before the step, so every row keeps its init norm. Rows whose gradient is zero this
    step (tokens absent from the batch) are left untouched, so no row drifts; their moments still decay. Returns
    the full parameter delta (no ``scale(-lr)`` after it)."""
    adam = optax.scale_by_adam(b1, b2, eps)

    def update_fn(grads, state, params=None):
        if params is None:
            raise ValueError("scale_by_row_sphere_adam requires params")
        updates, state = adam.update(grads, state, params)

        def leaf(g, u, p):
            if p.ndim != 2:
                raise ValueError(f"row-wise AdamH needs a [rows, D] table, got shape {p.shape}")
            active = jnp.any(g != 0, axis=-1, keepdims=True)
            p32 = p.astype(jnp.float32)
            stepped = p32 - learning_rate * u.astype(jnp.float32)
            renormed = stepped * (_row_norms(p32) / jnp.maximum(_row_norms(stepped), 1e-10))
            return jnp.where(active, renormed - p32, 0.0).astype(p.dtype)

        return jax.tree.map(leaf, grads, updates, params), state

    return optax.GradientTransformation(adam.init, update_fn)


class EmbedOptimizer(StrEnum):
    """How ``token_embed`` is optimized (``GrugMoeMuonHConfig.embed_optimizer``)."""

    ADAM_GROUP = "adam_group"
    """In the shared ``adam`` group (AdEMAMix when on; no decay on ``token_embed``)."""
    ADEMAMIX = "ademamix"
    """Own ``embed`` group: the ``adam`` group's moments (AdEMAMix when on) plus fixed ``embed_weight_decay``."""
    ADAM = "adam"
    """Own ``embed`` group: plain Adam moments (no AdEMAMix) plus fixed ``embed_weight_decay``."""
    ROW_ADAMH = "row_adamh"
    """Own ``embed`` group: ``scale_by_row_sphere_adam`` at the Adam LR (no AdEMAMix, no decay)."""


_TOKEN_EMBED = re.compile(r"(?:^|\.)token_embed$")


def _power_decay_schedule(peak: float, floor: float, warmup_steps: int, total_steps: int, power: float):
    """Linear warmup to ``peak``, then ``floor + (peak - floor) * (1 - p**power)``, ``p`` = post-warmup progress."""

    def schedule(step):
        step = jnp.asarray(step, jnp.float32)
        warm = peak * step / max(warmup_steps, 1)
        progress = jnp.clip((step - warmup_steps) / max(total_steps - warmup_steps, 1), 0.0, 1.0)
        decayed = floor + (peak - floor) * (1.0 - progress**power)
        return jnp.where(step < warmup_steps, warm, decayed)

    return schedule


BIMAXWELL_FAST_RATE = 0.15
BIMAXWELL_SLOW_RATE = 0.02
BIMAXWELL_SLOW_WEIGHT = 0.5615
"""Bi-Maxwell's twin rails (ANVIL II): EMA rates of the fast and slow rail, and the slow rail's blend weight."""


class MuonMomentumState(NamedTuple):
    count: jax.Array
    buf: optax.Updates
    fast: optax.Updates | None
    slow: optax.Updates | None


def scale_by_muon_momentum(momentum: float, nesterov: bool, switch_step: int) -> optax.GradientTransformation:
    """MuonH momentum outside Newton-Schulz with Bi-Maxwell (modded-nanogpt #339) from ``switch_step`` on.

    Before ``switch_step`` it is (Nesterov) momentum: ``buf = m buf + g``, out ``m buf + g`` (``buf`` without
    ``nesterov``). From ``switch_step`` on, a fast and a slow EMA of the gradient (rates ``BIMAXWELL_FAST_RATE``
    and ``BIMAXWELL_SLOW_RATE``), both started from ``(1 - m) buf``, mix as ``M = (1 - w) fast + w slow``
    (``w = BIMAXWELL_SLOW_WEIGHT``, mean age about 30 steps) and the output is ``g + m (M - g)``. Newton-Schulz is
    scale-invariant per matrix, so the two regimes' different scales don't matter."""

    def init(params):
        zeros = lambda: jax.tree.map(jnp.zeros_like, params)  # noqa: E731
        return MuonMomentumState(jnp.zeros([], jnp.int32), zeros(), zeros(), zeros())

    def update(updates, state, params=None):
        count = state.count + 1

        def early(args):
            g_tree, buf_tree, fast_tree, slow_tree = args
            new_buf = jax.tree.map(lambda g, b: (momentum * b + g).astype(b.dtype), g_tree, buf_tree)
            if not nesterov:
                return new_buf, new_buf, fast_tree, slow_tree
            out = jax.tree.map(lambda g, b: momentum * b + g, g_tree, new_buf)
            return out, new_buf, fast_tree, slow_tree

        def late(args):
            g_tree, buf_tree, fast_tree, slow_tree = args
            # At the switch step, start both EMAs from the Nesterov buffer's EMA-scale value.
            first = count == switch_step + 1

            def leaf(g, buf, fast, slow):
                start = (1.0 - momentum) * buf
                fast = jnp.where(first, start, fast)
                slow = jnp.where(first, start, slow)
                fast = fast + BIMAXWELL_FAST_RATE * (g - fast)
                slow = slow + BIMAXWELL_SLOW_RATE * (g - slow)
                mix = (1.0 - BIMAXWELL_SLOW_WEIGHT) * fast + BIMAXWELL_SLOW_WEIGHT * slow
                return (g + momentum * (mix - g)).astype(g.dtype), fast.astype(buf.dtype), slow.astype(buf.dtype)

            res = jax.tree.map(leaf, g_tree, buf_tree, fast_tree, slow_tree)

            def pick(i):
                return jax.tree.map(lambda _, r: r[i], g_tree, res)

            return pick(0), buf_tree, pick(1), pick(2)

        out, buf, fast, slow = jax.lax.cond(
            count > switch_step, late, early, (updates, state.buf, state.fast, state.slow)
        )
        return out, MuonMomentumState(count, buf, fast, slow)

    return optax.GradientTransformation(init, update)


class MuonHState(NamedTuple):
    """MuonH state when the momentum runs outside Newton-Schulz (Bi-Maxwell)."""

    momentum: MuonMomentumState
    core: optax.OptState


def _control_matched_air_matrix_lr(
    learning_rate_schedule,
    num_train_steps: int,
    warmup_steps: int,
    late_anneal_start: int,
    warmup_to_peak: bool = False,
):
    """``muonc_anneal_air``'s matrix LR: the AIR path (Yu, Ma, Bin, He, arXiv 2610.40362) matched to the
    late-annealed control ``c(t) = lr_t`` before ``t0 = late_anneal_start`` and ``lr_t^2 / lr_t0`` from it.

    The warmup keeps ``c(t)``. Over the post-warmup steps ``k = 0..K``, ``K = N - 1 - warmup_steps``, it is
    ``eta(k) = c(N - 1) + (peak - c(N - 1)) f(k)`` with ``f(k) = (q(k) - q(K)) / (1 - q(K))``,
    ``q(k) = (1 + k / alpha)^(-1/2)`` and ``alpha = AIR_ALPHA_FRAC K``, so the last step lands on ``c(N - 1)``.
    ``peak`` is solved so the LR summed over every step (warmup included) is ``AIR_CUMULATIVE_MULT`` x that of
    ``c(t)``. ``warmup_to_peak`` scales the warmup by ``peak / c(warmup_steps)`` so it ramps into the AIR peak
    instead of jumping to it at ``warmup_steps`` (``peak`` re-solved for the same sum). Returns the schedule and
    ``peak``."""
    steps = np.arange(num_train_steps, dtype=np.float64)
    base = np.asarray(jax.vmap(learning_rate_schedule)(jnp.arange(num_train_steps)), np.float64)
    control = np.where(steps >= late_anneal_start, base * base / base[late_anneal_start], base)
    last = max(num_train_steps - 1 - warmup_steps, 1)
    alpha = AIR_ALPHA_FRAC * last
    q_end = (1.0 + last / alpha) ** -0.5

    def shape(k):
        return ((1.0 + k / alpha) ** -0.5 - q_end) / (1.0 - q_end)

    post_warmup = steps >= warmup_steps
    f = shape(steps[post_warmup] - warmup_steps)
    floor = float(control[-1])
    target = AIR_CUMULATIVE_MULT * float(np.sum(control))
    warmup_sum = float(np.sum(control[~post_warmup]))
    f_sum = float(np.sum(f))
    if warmup_to_peak:
        base_at_peak = float(base[warmup_steps])
        peak = (target - floor * (f.size - f_sum)) / (warmup_sum / base_at_peak + f_sum)
        warmup_scale = peak / base_at_peak
    else:
        peak = floor + (target - warmup_sum - floor * f.size) / f_sum
        warmup_scale = 1.0

    def schedule(step):
        lr = learning_rate_schedule(step) * warmup_scale
        step = jnp.asarray(step, jnp.float32)
        air = floor + (peak - floor) * shape(jnp.maximum(step - warmup_steps, 0.0))
        return jnp.where(step < warmup_steps, lr, air)

    return schedule, peak


def scale_with_grug_muonh(
    momentum: float,
    nesterov: bool,
    steps: int,
    muon_eps: float,
    learning_rate,
    coefficient_type: CoefficientType,
    pre_norm: str,
    bimaxwell_switch_step: int | None,
) -> optax.GradientTransformation:
    """MuonH transform for the stacked model: Newton-Schulz direction + Frobenius hyperball step.

    ``bimaxwell_switch_step`` (Bi-Maxwell from that step) moves the momentum to ``scale_by_muon_momentum`` ahead
    of Newton-Schulz (Nesterov momentum there equals the in-Muon one).
    """
    external_momentum = bimaxwell_switch_step is not None
    muon_transform = _grug_scale_with_muon(
        momentum=0.0 if external_momentum else momentum,
        nesterov=nesterov,
        steps=steps,
        muon_eps=muon_eps,
        coefficient_type=coefficient_type,
        head_dim=None,
        pre_norm=pre_norm,
        top_shrink=0.0,
        precond_beta2=None,
        truncate_frac=0.0,
        post_blend=0.0,
    )
    momentum_stage = scale_by_muon_momentum(momentum, nesterov, bimaxwell_switch_step) if external_momentum else None

    def init_fn(params):
        if momentum_stage is None:
            return muon_transform.init(params)
        return MuonHState(momentum_stage.init(params), muon_transform.init(params))

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("scale_with_grug_muonh requires params for norm-preserving updates")
        if momentum_stage is None:
            directions, core_state = muon_transform.update(updates, state, params)
            return _scale_invariant_hyperball_updates(params, directions, learning_rate), core_state
        mixed, momentum_state = momentum_stage.update(updates, state.momentum, params)
        directions, core_state = muon_transform.update(mixed, state.core, params)
        return _scale_invariant_hyperball_updates(params, directions, learning_rate), MuonHState(
            momentum_state, core_state
        )

    return optax.GradientTransformation(init_fn, update_fn)


def _slice_norm(x: jax.Array) -> jax.Array:
    """Float32 Frobenius norm of each hyperball sphere: the whole 2-D matrix, or each slice along a stack's leading
    axis."""
    axes = tuple(range(x.ndim)) if x.ndim == 2 else tuple(range(1, x.ndim))
    return jnp.sqrt(jnp.sum(jnp.square(x.astype(jnp.float32)), axis=axes, keepdims=True))


class AdamCState(NamedTuple):
    adam: optax.OptState
    init_radius: optax.Params


def scale_by_adamc(b1: float, b2: float, eps: float, learning_rate, decay_mult: float) -> optax.GradientTransformation:
    """AdamC for the output head: the AdamH direction as a step of norm ``lr r0`` plus AdamC decay, no sphere projection.

    Per slice (a 2-D matrix, or each slice along a stack's leading axis), ``W <- W - lr r0 U / |U| - decay_mult lr^2 W``,
    where ``U`` is the Adam direction and ``r0`` the slice's norm at init.
    """
    adam = optax.scale_by_adam(b1, b2, eps)

    def init_fn(params):
        return AdamCState(adam=adam.init(params), init_radius=jax.tree.map(_slice_norm, params))

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("scale_by_adamc requires params")
        directions, adam_state = adam.update(updates, state.adam, params)
        directions = _match_named_sharding_to_params(directions, params)

        def step(p, u, r0):
            u = u.astype(jnp.float32)
            unit = u / jnp.maximum(_slice_norm(u), 1e-10)
            return (-learning_rate * r0 * unit - decay_mult * jnp.square(learning_rate) * p.astype(jnp.float32)).astype(
                p.dtype
            )

        new_updates = jax.tree.map(step, params, directions, state.init_radius)
        return new_updates, AdamCState(adam_state, state.init_radius)

    return optax.GradientTransformation(init_fn, update_fn)


def _is_matrix_stack(x) -> bool:
    return hasattr(x, "ndim") and x.ndim >= 2


BIMAXWELL_START_FRAC = 1 / 3
"""Fraction of training after which Bi-Maxwell's two-timescale momentum replaces Nesterov momentum."""
"""Adam LR of the AttnRes pseudo-queries as a multiple of ``adam_lr``."""
KDA_BETA_LR_MULT = 2.0
"""MuonH LR multiple of the ``kda_beta`` group (the KDA write-strength projection)."""
ADAMC_ADAM_GROUP = "adamc_adam"
"""``muonc_anneal_adamc``: the group of the MoE router weights and ``token_embed``."""
LATE_ANNEAL_FRAC = 0.7937
"""``muonc_anneal_decay``: the late matrix anneal starts at step ``round(LATE_ANNEAL_FRAC * num_train_steps)``."""
MUONC_ANNEAL_ADAMW_DECAY = 0.05
"""``muonc_anneal_decay``: AdamW decoupled decay of the rank >= 2 leaves of every Adam group."""
AIR_ALPHA_FRAC = 0.25
"""``muonc_anneal_air``: the AIR decay's ``alpha`` as a fraction of the post-warmup steps."""
AIR_CUMULATIVE_MULT = 1.05
"""``muonc_anneal_air``: the AIR matrix LR summed over the run, as a multiple of the late-annealed control's."""
_ADAM_LEAVES = re.compile(
    r"(?:^|\.)(value_embed|ve_lambda|ve_gate|bigram_gate_[wb]|bigram_gate_[ab]_lr|qk_mult|attn_res_partial_scale)$"
)


@OptimizerConfig.register_subclass("grug_fast_track_muonh_v1")
@dataclass(frozen=True)
class GrugMoeMuonHConfig(OptimizerConfig):
    """MuonH optimizer for the EP MoE model. Three LR groups (muonh / adamh / adam):

    - ``muonh``: matrix leaves (attn, MoE MLP, shared) and GatedNorms -- Newton-Schulz
      orthogonalization + Frobenius hyperball scale-invariant step.
    - ``adamh``: ``output_proj`` / ``lm_head``.
    - ``adam``: ``token_embed`` / ``router`` / ``router_bias`` / ``attn_gate`` / 1-D norm gains
      and the tiny SConv kernels.

    The KMA variant adds the Inkling rel-pos weights and the KDA gate / decay parameters to ``adam``,
    and two groups: ``attn_res_query`` (AttnRes pseudo-queries, Adam at ``attn_res_query_lr_scale`` x
    ``adam_lr``) and ``kda_beta`` (the KDA write-strength projection, MuonH at ``kda_beta_lr_mult`` x
    the MuonH LR).
    """

    adam_lr: float = 6e-4
    momentum: float = 0.95
    nesterov: bool = True
    backend_steps: int = 5
    beta1: float = 0.9
    beta2: float = 0.95
    epsilon: float = 1e-8
    muon_epsilon: float = 1e-8
    max_grad_norm: float | None = None
    attn_res_query_beta1: float | None = None
    """Adam beta1 of the ``attn_res_query`` group. None: ``beta1``."""
    attn_res_query_beta2: float | None = None
    """Adam beta2 of the ``attn_res_query`` group. None: ``beta2``."""
    attn_res_query_decay: bool = True
    """With ``muonc_anneal_decay``: the ``attn_res_query`` group takes the Adam groups' rank >= 2 decoupled decay
    (``MUONC_ANNEAL_ADAMW_DECAY``, which reaches the stacked per-layer queries). False: no decay on the queries."""
    sconv_beta1: float | None = None
    """With ``sconv_beta1`` or ``sconv_beta2``: the short-convolution kernels (``sconv_*.weight``) leave the ``adam``
    group for an ``sconv`` group, the same Adam (LR and decay) with these betas. None: ``beta1``."""
    sconv_beta2: float | None = None
    """Adam beta2 of the ``sconv`` group. None: ``beta2``."""
    normuon_experts: bool = False
    """With ``muonc_anneal_decay``: NorMuon (arXiv 2510.05491) on the routed experts (``scale_by_expert_normuon``):
    after Newton-Schulz, each expert matrix's rows along ``normuon_axis`` are divided by an EMA of their mean square,
    then the matrix is rescaled to its Muon Frobenius norm, so only the direction changes."""
    normuon_axis: NormuonAxis = NormuonAxis.LONG
    """With ``normuon_experts``: normalize the hidden-coordinate rows (``long``) or the neurons (``neuron``; exact
    Newton-Schulz would already balance them, so this corrects only its inexactness)."""
    normuon_beta2: float = 0.95
    """With ``normuon_experts``: decay of the per-row second-moment EMA."""
    attn_res_max_grad_norm: float | None = None
    """With ``max_grad_norm``: clip the ``attn_res_query`` gradients on their own global norm at this value and
    every other gradient on the rest (``clip_split_attn_res_norm``). None: one clip over all gradients."""
    coefficient_type: CoefficientType = "quintic"
    gate_router_weight_decay: float = 0.02
    kda_beta_group: str = "kda_beta"
    embed2_lr_mult: float = 1.0
    """Adam LR multiplier of the second (e.g. bigram) embedding table alone."""
    embed2_beta2: float = 0.95
    """Second-moment decay of ``embed2_row_sparse_adam``."""
    muon_pre_norm: str = "none"
    """MuonH momentum normalization before Newton-Schulz: ``none``, ``out`` or ``in`` (MuonEq)."""
    muonh_decay_power: float | None = None
    """Decay shape of the MuonH LR after warmup: ``floor + (peak - floor) * (1 - p**power)`` over training
    progress ``p`` (modded-nanogpt MuonH records #345/#351). None keeps the shared schedule (linear = 1)."""
    muon_bimaxwell: bool = False
    adam_ademamix_alpha: float = 0.0
    """AdEMAMix (arXiv 2409.03152) on the plain-Adam groups: weight of a slow gradient EMA added to Adam's
    first moment, warmed up linearly over the run (0: off; the paper uses 5-8)."""
    adam_ademamix_beta3: float = 0.999
    """Decay of the AdEMAMix slow EMA, warmed up over ``adam_ademamix_warmup`` as in the paper."""
    router_lr_mult: float = 1.0
    """LR multiplier of the router weights alone (of ``adam_lr`` or, with ``router_group=muonh``, the MuonH LR)."""
    embed_optimizer: EmbedOptimizer = EmbedOptimizer.ADAM_GROUP
    """How ``token_embed`` (the input table alone) is optimized, at the Adam LR (``EmbedOptimizer``)."""
    embed_weight_decay: float = 0.0
    """Fixed (not annealed) decoupled decay of ``token_embed``, ``p <- p (1 - adam_lr_t wd) - adam_lr_t u``; needs
    ``embed_optimizer`` ``ademamix`` or ``adam``."""
    muonc_anneal_decay: float = 0.0
    """MuonC with ``lambda = muonc_anneal_decay`` and two anneals, ``s(t) = lr_t / lr_max`` of the MuonH schedule. The
    matrix LR is ``lr_m = lr_t`` until ``t0 = round(LATE_ANNEAL_FRAC N)``, then ``lr_t s(t) / s(t0)``. The ``muonh`` and
    ``kda_beta`` groups take ``W <- W - lr (O + lambda_t W)``, ``O`` the Muon direction (with its fan scale),
    ``lambda_t = lambda lr_m / lr_max`` and ``lr`` the group's multiple of ``lr_m``, with no sphere projection. The head
    takes AdamW at ``lr_max s(t)^2`` with decay ``MUONC_ANNEAL_ADAMW_DECAY``. Every Adam group keeps its LR and takes
    AdamW decay ``MUONC_ANNEAL_ADAMW_DECAY`` on its rank >= 2 leaves in place of the annealed
    ``gate_router_weight_decay``. 0: off."""
    muonc_anneal_adamc: float = 0.0
    """With ``muonc_anneal_decay``: AdamC in place of AdamW on the head and the router and embedding. The head takes
    ``scale_by_adamc`` at ``lr_h = lr_max s(t)^2`` with decay mult ``muonc_anneal_adamc``, so its decay is
    ``(lr_h^2 / lr_max) lambda_h`` with ``lambda_h = muonc_anneal_adamc * lr_max``. The MoE router weights and
    ``token_embed`` move to the ``adamc_adam`` group: Adam at ``adam_lr_t`` with decay
    ``(adam_lr_t^2 / adam_lr) adamc_adam_decay W``. 0: off."""
    adamc_adam_decay: float = 0.1
    attn_res_query_lr_scale: float = 0.1
    """Adam LR multiplier of the ``attn_res_query`` group (AttnRes pseudo-queries)."""
    """With ``muonc_anneal_adamc``: ``lambda`` of the ``adamc_adam`` group."""
    muonc_anneal_decay_lr_steps: float = 0.0
    """With ``muonc_anneal_decay``: the reference total ``lr_max N`` at which ``muonc_anneal_decay`` applies. The
    matrix ``lambda`` becomes ``muonc_anneal_decay * muonc_anneal_decay_lr_steps / (lr_max N)``, so the total matrix
    decay ``lambda lr_max N`` is the same at every rung. 0: off."""
    muonc_anneal_decay_floor_frac: float = 0.0
    """With ``muonc_anneal_decay``: the fraction ``f`` of the matrix decay held constant, ``lambda_t = lambda ((1 - f)
    lr_m / lr_max + f)`` in place of ``lambda lr_m / lr_max``. 0: off."""
    muonc_anneal_air_warmup_to_peak: bool = False
    """With ``muonc_anneal_air``: the matrix LR warmup ramps into the AIR peak instead of jumping to it at the end
    of warmup (``_control_matched_air_matrix_lr``'s ``warmup_to_peak``)."""
    muonc_anneal_air: bool = False
    """With ``muonc_anneal_decay``: the ``muonh`` and ``kda_beta`` matrix LR takes ``_control_matched_air_matrix_lr``
    in place of the late-annealed ``c(t)``: the warmup keeps ``c(t)``, then the AIR path ends at ``c(N - 1)`` and sums
    to ``AIR_CUMULATIVE_MULT`` x ``c(t)``. The matrix decay ``lambda_t`` follows the new ``lr_m``; the head and Adam
    LRs are unchanged."""

    def build(self, num_train_steps):
        learning_rate_schedule = self.lr_scheduler(num_train_steps)
        if self.muonh_decay_power is not None:
            learning_rate_schedule = _power_decay_schedule(
                self.learning_rate,
                self.learning_rate * self.min_lr_ratio,
                _convert_frac_or_steps(self.warmup, num_train_steps),
                num_train_steps,
                self.muonh_decay_power,
            )
        adam_lr_schedule = self.lr_scheduler(num_train_steps, override_lr=self.adam_lr)
        bimaxwell_switch = int(BIMAXWELL_START_FRAC * num_train_steps) if self.muon_bimaxwell else None

        def clipped(*components):
            return optax.chain(*components)

        hyperparams = {"learning_rate": learning_rate_schedule, "adam_lr": adam_lr_schedule}
        # Only when on, so the optimizer state of runs without it keeps its hyperparameters.
        if self.muonc_anneal_decay:
            warmup_steps = _convert_frac_or_steps(self.warmup, num_train_steps)
            late_anneal_start = round(LATE_ANNEAL_FRAC * num_train_steps)
            lr_at_late_anneal_start = learning_rate_schedule(late_anneal_start)

            def matrix_lr_schedule(step):
                lr = learning_rate_schedule(step)
                return jnp.where(step >= late_anneal_start, lr * lr / lr_at_late_anneal_start, lr)

            hyperparams["matrix_lr"] = matrix_lr_schedule
            if self.muonc_anneal_air:
                hyperparams["matrix_lr"], _ = _control_matched_air_matrix_lr(
                    learning_rate_schedule,
                    num_train_steps,
                    warmup_steps,
                    late_anneal_start,
                    warmup_to_peak=self.muonc_anneal_air_warmup_to_peak,
                )

        def muonh_at(lr):
            return clipped(
                scale_with_grug_muonh(
                    momentum=self.momentum,
                    nesterov=self.nesterov,
                    steps=self.backend_steps,
                    muon_eps=self.muon_epsilon,
                    learning_rate=lr,
                    coefficient_type=self.coefficient_type,
                    pre_norm=self.muon_pre_norm,
                    bimaxwell_switch_step=bimaxwell_switch,
                ),
                _match_named_update_sharding(),
            )

        def muonc_annealed_at(lr, decay):
            return optax.chain(
                _grug_scale_with_muon(
                    momentum=self.momentum,
                    nesterov=self.nesterov,
                    steps=self.backend_steps,
                    muon_eps=self.muon_epsilon,
                    coefficient_type=self.coefficient_type,
                    pre_norm=self.muon_pre_norm,
                ),
                *(
                    (scale_by_expert_normuon(self.normuon_beta2, self.epsilon, self.normuon_axis),)
                    if self.normuon_experts
                    else ()
                ),
                _fixed_decoupled_decay(decay),
                optax.scale(-lr),
                _match_named_update_sharding(),
            )

        def adam_moments(beta1, beta2):
            if not self.adam_ademamix_alpha:
                return optax.scale_by_adam(beta1, beta2, self.epsilon)
            # AdEMAMix: alpha and beta3 warm up linearly over the whole run, as in the paper.
            warmup = max(1, num_train_steps)
            alpha = optax.join_schedules(
                [
                    optax.linear_schedule(0.0, self.adam_ademamix_alpha, warmup),
                    optax.constant_schedule(self.adam_ademamix_alpha),
                    optax.linear_schedule(self.adam_ademamix_alpha, 0.0, 0),
                ],
                [warmup, max(warmup, num_train_steps)],
            )
            return optax.contrib.scale_by_ademamix(
                beta1, beta2, _ademamix_beta3_schedule(beta1, self.adam_ademamix_beta3, warmup), alpha, self.epsilon
            )

        def adam_at(
            lr,
            *,
            decay: bool = False,
            beta1: float | None = None,
            beta2: float | None = None,
            anneal_decay: bool = True,
        ):
            """Adam at ``lr`` (``beta1``/``beta2`` override ``self.beta1``/``self.beta2``); ``decay`` adds the
            annealed decoupled ``gate_router_weight_decay``. Under ``muonc_anneal_decay``, ``anneal_decay=False``
            drops the rank >= 2 ``MUONC_ANNEAL_ADAMW_DECAY``."""
            adam = adam_moments(self.beta1 if beta1 is None else beta1, self.beta2 if beta2 is None else beta2)
            if self.muonc_anneal_decay:
                if not anneal_decay:
                    return optax.chain(adam, optax.scale(-lr))
                return optax.chain(adam, _matrix_decoupled_decay(MUONC_ANNEAL_ADAMW_DECAY), optax.scale(-lr))
            if decay and self.gate_router_weight_decay > 0.0:
                adam = _scale_by_adam_decoupled_decay(adam, self.gate_router_weight_decay, 0.0, num_train_steps)
            return clipped(adam, optax.scale(-lr))

        def embed_at(lr):
            if self.embed_optimizer == EmbedOptimizer.ROW_ADAMH:
                return clipped(scale_by_row_sphere_adam(self.beta1, self.beta2, self.epsilon, lr))
            if self.embed_optimizer == EmbedOptimizer.ADAM:
                moments = optax.scale_by_adam(self.beta1, self.beta2, self.epsilon)
            else:
                moments = adam_moments(self.beta1, self.beta2)
            decay = (_fixed_decoupled_decay(self.embed_weight_decay),) if self.embed_weight_decay else ()
            return clipped(moments, *decay, optax.scale(-lr))

        def optimizer(learning_rate, adam_lr, matrix_lr=None):
            transforms = {
                "muonh": muonh_at(learning_rate),
                "adamh": clipped(scale_by_adamh(self.beta1, self.beta2, self.epsilon, learning_rate)),
                "adam": adam_at(adam_lr, decay=True),
                "attn_res_query": adam_at(
                    adam_lr * self.attn_res_query_lr_scale,
                    beta1=self.attn_res_query_beta1,
                    beta2=self.attn_res_query_beta2,
                    anneal_decay=self.attn_res_query_decay,
                ),
                "kda_beta": muonh_at(learning_rate * KDA_BETA_LR_MULT),
                "kda_beta_adam": adam_at(adam_lr, decay=True),
                "kda_decay": adam_at(adam_lr),
                SCONV_GROUP: adam_at(adam_lr, decay=True, beta1=self.sconv_beta1, beta2=self.sconv_beta2),
                # Learned output gains (moe_null_learned_gain, extra_mlp_gain) and the entropy head: no decay pull.
                "null_gain": adam_at(adam_lr),
                "embed2": adam_at(adam_lr * self.embed2_lr_mult),
                "router": adam_at(adam_lr * self.router_lr_mult, decay=True),
                "embed": embed_at(adam_lr),
            }
            if self.muonc_anneal_decay:
                matrix_decay = self.muonc_anneal_decay
                if self.muonc_anneal_decay_lr_steps:
                    matrix_decay *= self.muonc_anneal_decay_lr_steps / (self.learning_rate * num_train_steps)
                floor_frac = self.muonc_anneal_decay_floor_frac
                decay = matrix_decay * ((1 - floor_frac) * matrix_lr / self.learning_rate + floor_frac)
                head_lr = learning_rate * learning_rate / self.learning_rate
                transforms["muonh"] = muonc_annealed_at(matrix_lr, decay)
                transforms["kda_beta"] = muonc_annealed_at(matrix_lr * KDA_BETA_LR_MULT, decay)
                transforms["adamh"] = optax.chain(
                    optax.scale_by_adam(self.beta1, self.beta2, self.epsilon),
                    _fixed_decoupled_decay(MUONC_ANNEAL_ADAMW_DECAY),
                    optax.scale(-head_lr),
                )
                if self.muonc_anneal_adamc:
                    transforms["adamh"] = optax.chain(
                        scale_by_adamc(self.beta1, self.beta2, self.epsilon, head_lr, self.muonc_anneal_adamc),
                        _match_named_update_sharding(),
                    )
                    # Before scale(-adam_lr): p <- p - adam_lr u - (adam_lr^2 / self.adam_lr) lambda p.
                    transforms[ADAMC_ADAM_GROUP] = optax.chain(
                        adam_moments(self.beta1, self.beta2),
                        _fixed_decoupled_decay(self.adamc_adam_decay * adam_lr / self.adam_lr),
                        optax.scale(-adam_lr),
                    )
            grouped = optax.multi_transform(
                {name: _named_scope_transform(f"opt_{name}", tx) for name, tx in transforms.items()}, self.create_mask
            )
            if self.attn_res_max_grad_norm:
                clip = clip_split_attn_res_norm(self.max_grad_norm, self.attn_res_max_grad_norm, self.create_mask)
                return optax.chain(clip, grouped)
            # One clip on the global norm of every gradient, as the hero's trainer clips.
            if self.max_grad_norm:
                return optax.chain(optax.clip_by_global_norm(self.max_grad_norm), grouped)
            return grouped

        return optax.inject_hyperparams(optimizer)(**hyperparams)

    def __post_init__(self):
        if self.normuon_experts and not self.muonc_anneal_decay:
            raise ValueError("normuon_experts needs muonc_anneal_decay (the MuonC path)")
        if self.attn_res_max_grad_norm is not None and (not self.max_grad_norm or self.attn_res_max_grad_norm <= 0):
            raise ValueError("attn_res_max_grad_norm must be positive and needs max_grad_norm")
        if self.kda_beta_group not in ("kda_beta", "adam"):
            raise ValueError(f"kda_beta_group must be kda_beta or adam, got {self.kda_beta_group!r}")
        if self.embed_weight_decay and self.embed_optimizer not in (EmbedOptimizer.ADEMAMIX, EmbedOptimizer.ADAM):
            raise ValueError("embed_weight_decay needs embed_optimizer ademamix or adam")
        if self.muonc_anneal_decay < 0 or (
            self.muonc_anneal_decay and self.embed_optimizer != EmbedOptimizer.ADAM_GROUP
        ):
            raise ValueError("muonc_anneal_decay must be non-negative and needs embed_optimizer adam_group")
        if self.muonc_anneal_adamc < 0 or (
            self.muonc_anneal_adamc and (not self.muonc_anneal_decay or self.router_lr_mult != 1.0)
        ):
            raise ValueError("muonc_anneal_adamc must be non-negative and needs muonc_anneal_decay and router_lr_mult 1")
        if self.adamc_adam_decay < 0:
            raise ValueError("adamc_adam_decay must be non-negative")
        if self.muonc_anneal_decay_lr_steps < 0 or (self.muonc_anneal_decay_lr_steps and not self.muonc_anneal_decay):
            raise ValueError("muonc_anneal_decay_lr_steps must be non-negative and needs muonc_anneal_decay")
        if not 0 <= self.muonc_anneal_decay_floor_frac <= 1 or (
            self.muonc_anneal_decay_floor_frac and not self.muonc_anneal_decay
        ):
            raise ValueError("muonc_anneal_decay_floor_frac must be in [0, 1] and needs muonc_anneal_decay")
        if self.muonc_anneal_air and not self.muonc_anneal_decay:
            raise ValueError("muonc_anneal_air needs muonc_anneal_decay")
        if self.muonc_anneal_air_warmup_to_peak and not self.muonc_anneal_air:
            raise ValueError("muonc_anneal_air_warmup_to_peak needs muonc_anneal_air")

    def create_mask(self, params):
        paths = leaf_key_paths(params)

        def mask_fn(param, path):
            path_lower = (".".join(path) if isinstance(path, (list, tuple)) else str(path)).lower()
            kda_leaf = _kda_leaf(path_lower)
            if kda_leaf == _KDA_BETA_LEAF:
                return "kda_beta_adam" if self.kda_beta_group == "adam" else self.kda_beta_group
            if kda_leaf in _KDA_BETA_MLP_LEAVES:
                return "kda_beta"
            if kda_leaf in _KDA_ADAM_LEAVES:
                return "kda_decay"
            if re.search(
                r"null_gain|extra_mlp_gain|entropy_head|mid_conf|final_conf|skip_probe|skip_router", path_lower
            ):
                return "null_gain"
            # AttnRes pseudo-queries are per-layer vectors (2D once stacked, which would route to MuonH).
            if "attn_res_query" in path_lower:
                return ATTN_RES_QUERY_GROUP
            if _SCONV_LEAF.search(path_lower) and (self.sconv_beta1 is not None or self.sconv_beta2 is not None):
                return SCONV_GROUP
            # Inkling rel-pos weights; value embeddings and their mixing weights; small per-layer gates.
            if ".rel_pos." in path_lower or _ADAM_LEAVES.search(path_lower):
                return "adam"
            if re.search(r"token_embed(2|3)", path_lower) and self.embed2_lr_mult != 1.0:
                return "embed2"
            if self.muonc_anneal_adamc and (_TOKEN_EMBED.search(path_lower) or _is_router_weight(path_lower)):
                return ADAMC_ADAM_GROUP
            if _TOKEN_EMBED.search(path_lower) and self.embed_optimizer != EmbedOptimizer.ADAM_GROUP:
                return "embed"
            if "token_embed" in path_lower:
                return "adam"
            if _is_router_weight(path_lower):
                return "router" if self.router_lr_mult != 1.0 else "adam"
            if "router_bias" in path_lower or _is_gate_or_router_weight(path_lower):
                return "adam"
            if "output_proj" in path_lower or "lm_head" in path_lower:
                return "adamh"
            # GatedNorms route to muonh (NS + Frobenius hyperball), same as matrices.
            if "gated_norm" in path_lower:
                return "muonh"
            # Scanning prepends a layer axis, so norm gains / SConv kernels stay named ``.weight``
            # (route to Adam) while expert matrices become 4D and other matmuls 3D (route to MuonH).
            if path_lower.endswith(".weight"):
                return "adam"
            if hasattr(param, "ndim") and param.ndim in (2, 3, 4):
                return "muonh"
            return "adam"

        return jax.tree.map(mask_fn, params, paths)


__all__ = [
    "GrugMoeMuonHConfig",
    "scale_with_grug_muonh",
]
