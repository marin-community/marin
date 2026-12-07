# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import math
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import PartitionSpec
from levanter.optim.config import OptimizerConfig, _convert_frac_or_steps
from levanter.optim.util import CoefficientType
from levanter.utils.jax_utils import leaf_key_paths

from experiments.grug.fast_track.adamh import scale_by_adamh, scale_by_adamh_law
from experiments.grug.fast_track.elr_table import load_elr_table
from experiments.grug.fast_track.grugmuon_stacked import (
    _grug_scale_with_muon,
    _newton_schulz_coefficients,
    _target_named_sharding,
)


def _named_scope_transform(name: str, tx: optax.GradientTransformation) -> optax.GradientTransformation:
    """``tx`` with its update traced under ``jax.named_scope(name)`` (attributes the group's kernels in profiles)."""

    def update_fn(updates, state, params=None):
        with jax.named_scope(name):
            return tx.update(updates, state, params)

    return optax.GradientTransformation(tx.init, update_fn)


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


def orca_shaping(param):
    """ORCA's soft-orthogonality gradient (arXiv 2610.06116, eq. orca-orth-grad), scale-matched to the sphere and
    projected on its tangent space, in float32 (operator-optimizer directions).

    Per matrix (last two axes, p = the shorter side, r = its Frobenius norm): H = (p / r^2) W W^T W - W, the paper's
    (W W^T - I) W for W rescaled to mean squared singular value 1 (W -> W sqrt(p) / r), mapped back. It shrinks
    singular values above r / sqrt(p) and grows those below. W W^T W = W (W^T W), so the Gram is formed on the
    shorter side. The returned P(H) = H - W <W, H> / ||W||^2 removes the radial part over the hyperball's sphere
    (the whole 2D matrix, or every axis after the leading layer axis)."""
    w = param.astype(jnp.float32)
    spec = getattr(_target_named_sharding(param), "spec", None)
    if spec is not None:
        # The Grams contract the matrix axes: replicate those, keep any leading (layer / expert) sharding.
        lead = tuple(spec)[: w.ndim - 2] + (None,) * max(0, w.ndim - 2 - len(tuple(spec)))
        w = jax.sharding.reshard(w, PartitionSpec(*lead, None, None))
    rows, cols = w.shape[-2:]
    if rows <= cols:
        www = jnp.matmul(jnp.matmul(w, jnp.swapaxes(w, -1, -2)), w)
    else:
        www = jnp.matmul(w, jnp.matmul(jnp.swapaxes(w, -1, -2), w))
    r2 = jnp.sum(jnp.square(w), axis=(-2, -1), keepdims=True)
    h = (min(rows, cols) / jnp.maximum(r2, 1e-30)) * www - w
    axes = (0, 1) if w.ndim == 2 else tuple(range(1, w.ndim))
    radial = jnp.sum(w * h, axis=axes, keepdims=True) / jnp.maximum(jnp.sum(jnp.square(w), axis=axes, keepdims=True), 1e-30)
    tangent = h - radial * w
    if spec is not None:
        tangent = jax.sharding.reshard(tangent, spec)
    return tangent


def _scale_invariant_hyperball_updates(params, direction_updates, learning_rate, orca_gamma=None):
    """MuonH hyperball step: move along the orthogonalized direction, then project back to the
    parameter's Frobenius sphere (scale-invariant update). Stacked leaves take one sphere per layer.

    ``orca_gamma`` (a traced scalar, 0 after ORCA's release): the pre-retraction step also takes
    ``learning_rate * orca_gamma * orca_shaping(param)``, beside the task step ``learning_rate * r * U / |U|``."""
    direction_updates = _match_named_sharding_to_params(direction_updates, params)

    def shaped(param, step):
        if orca_gamma is None:
            return step
        return step + (learning_rate * orca_gamma * orca_shaping(param)).astype(step.dtype)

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
            new_param = param - shaped(param, learning_rate * update * param_norm / jnp.maximum(update_norm, 1e-10))
            new_param = _pin_sharding(new_param, param)
            new_param_norm = jnp.sqrt(jnp.sum(jnp.square(new_param.astype(jnp.float32))))
            return new_param / jnp.maximum(new_param_norm, 1e-10) * param_norm - param

        axes = tuple(range(1, param.ndim))
        param_norm = jnp.sqrt(jnp.sum(jnp.square(param), axis=axes, keepdims=True))
        update_norm = jnp.sqrt(jnp.sum(jnp.square(update), axis=axes, keepdims=True))
        new_param = param - shaped(param, learning_rate * update * param_norm / jnp.maximum(update_norm, 1e-10))
        new_param = _pin_sharding(new_param, param)  # correct the sharded norm reduction (issue #8073)
        new_param_norm = jnp.sqrt(jnp.sum(jnp.square(new_param), axis=axes, keepdims=True))
        return new_param / jnp.maximum(new_param_norm, 1e-10) * param_norm - param

    return jax.tree.map(scale_invariant_update, params, direction_updates, is_leaf=lambda x: x is None)


# Power iterations per step for sigma_1 (warm-started from the previous step's vector), and at init (cold).


# KDA-layer leaves (``kda_blocks.stacked.attn.<leaf>``) and their update rules. The q/k/v/o and
# output-gate matrices take the MuonH catch-all, and the ShortConv kernels and output-norm scale are ``.weight``
# leaves (Adam).
_KDA_ATTN_LEAF = re.compile(r"kda_blocks\.stacked\.attn\.(\w+)")
# Low-rank forget gate, per-head A_log and per-channel dt_bias: Adam (no weight decay).
_KDA_ADAM_LEAVES = frozenset({"w_a_down", "w_a_up", "a_log", "dt_bias"})
# Write-strength projection: MuonH at ``KDA_BETA_LR_MULT`` x the MuonH LR, or Adam (``kda_beta_group``).
_KDA_BETA_LEAF = "w_beta"


def _kda_leaf(path_lower: str) -> str | None:
    match = _KDA_ATTN_LEAF.fullmatch(path_lower)
    return None if match is None else match.group(1)


def _is_gate_or_router_weight(path_lower: str) -> bool:
    """True for exactly the ``attn_gate`` and MoE ``router`` weight leaves.

    Matches the leaf attribute name at the end of the path, so it selects ``...attn.attn_gate`` and
    ``...mlp.router`` but not the separate ``...mlp.router_bias`` leaf.
    """
    return path_lower.endswith((".attn_gate", ".router"))


def _is_router_weight(path_lower: str) -> bool:
    return path_lower.endswith(".mlp.router")


def _adam_decay_coefficients(params, gate_router_weight_decay: float):
    """Per-leaf decoupled weight decay of the ``adam`` group: ``gate_router_weight_decay`` on the
    ``attn_gate`` and ``router`` weight leaves, 0 everywhere else."""
    paths = leaf_key_paths(params)

    def coefficient(_, path):
        path_lower = (".".join(path) if isinstance(path, (list, tuple)) else str(path)).lower()
        return gate_router_weight_decay if _is_gate_or_router_weight(path_lower) else 0.0

    return jax.tree.map(coefficient, params, paths)


def _ademamix_beta3_schedule(beta1: float, beta3: float, total_steps: int):
    """AdEMAMix's beta3 warmup: linear in half-life from ``beta1``'s to ``beta3``'s over ``total_steps``."""
    log_b1, log_b3 = jnp.log(beta1), jnp.log(beta3)

    def schedule(step):
        frac = jnp.clip(step / total_steps, 0.0, 1.0)
        return jnp.exp(log_b1 * log_b3 / ((1 - frac) * log_b3 + frac * log_b1))

    return schedule


def _scale_by_adam_decoupled_decay(
    adam: optax.GradientTransformation, weight_decay: float, total_steps: int
) -> optax.GradientTransformation:
    """``scale_by_adam`` plus decoupled weight decay on ``attn_gate`` and the ``router`` weight, annealed
    linearly to 0 over ``total_steps``. The coefficient reads the Adam ``count`` and the state stays
    ``ScaleByAdamState``, so a checkpoint written without decay resumes at the right step with its moments
    intact."""

    def init_fn(params):
        return adam.init(params)

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("_scale_by_adam_decoupled_decay requires params for decoupled decay")
        step = optax.tree_utils.tree_get(state, "count")
        updates, next_state = adam.update(updates, state, params)
        anneal = jnp.clip(1.0 - step / total_steps, 0.0, None)
        coefficients = _adam_decay_coefficients(params, weight_decay)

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
    """``_fixed_decoupled_decay`` on the leaves of rank 2 or more only (MuonC's ``muonc_anneal_decay`` Adam rule)."""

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


def _hold_power_schedule(peak: float, floor: float, warmup_steps: int, total_steps: int, hold: float, power: float):
    """Node fh: linear warmup to ``peak``, hold ``peak`` for post-warmup progress ``p <= hold``, then
    ``floor + (peak - floor) * (1 - x**power)`` with ``x = (p - hold) / (1 - hold)``: the recipe's power decay
    compressed into ``[hold, 1]`` (same peak, warmup, floor and end)."""

    def schedule(step):
        step = jnp.asarray(step, jnp.float32)
        warm = peak * step / max(warmup_steps, 1)
        progress = jnp.clip((step - warmup_steps) / max(total_steps - warmup_steps, 1), 0.0, 1.0)
        x = jnp.clip((progress - hold) / (1.0 - hold), 0.0, 1.0)
        decayed = floor + (peak - floor) * (1.0 - x**power)
        return jnp.where(step < warmup_steps, warm, decayed)

    return schedule


class OrcaState(NamedTuple):
    """``scale_with_grug_muonh``'s state with ORCA on: the Muon state and the step count for its release."""

    base: object
    count: jax.Array


def scale_with_grug_muonh(
    momentum: float,
    nesterov: bool,
    steps: int,
    muon_eps: float,
    learning_rate,
    coefficient_type: CoefficientType,
    pre_norm: str,
    sparrow: bool = False,
    sparrow_scope: str = "up_g",
    normuon_beta2: float = 0.0,
    orca_gamma: float = 0.0,
    orca_until: int = 0,
) -> optax.GradientTransformation:
    """MuonH transform for the stacked model: Newton-Schulz direction + Frobenius hyperball step.
    ``sparrow``: the Sparrow direction (``grugmuon_stacked._grug_scale_with_muon``) instead of Muon's.
    ``normuon_beta2`` > 0: NorMuon's per-output-unit normalization after it (``_grug_scale_with_muon``).
    ``orca_gamma`` > 0: ORCA's shaping (``orca_shaping``) in the hyperball step while the step count is below
    ``orca_until``, then released (gamma 0); the state then carries the count beside the Muon state."""
    muon_transform = _grug_scale_with_muon(
        momentum=momentum,
        nesterov=nesterov,
        steps=steps,
        muon_eps=muon_eps,
        coefficient_type=coefficient_type,
        pre_norm=pre_norm,
        sparrow=sparrow,
        sparrow_scope=sparrow_scope,
        normuon_beta2=normuon_beta2,
    )
    if orca_gamma < 0:
        raise ValueError(f"orca_gamma must be >= 0, got {orca_gamma}")

    if not orca_gamma:

        def update_fn(updates, state, params=None):
            if params is None:
                raise ValueError("scale_with_grug_muonh requires params for norm-preserving updates")
            directions, core_state = muon_transform.update(updates, state, params)
            return _scale_invariant_hyperball_updates(params, directions, learning_rate), core_state

        return optax.GradientTransformation(muon_transform.init, update_fn)

    def orca_init(params):
        return OrcaState(muon_transform.init(params), jnp.zeros([], jnp.int32))

    def orca_update(updates, state, params=None):
        if params is None:
            raise ValueError("scale_with_grug_muonh requires params for norm-preserving updates")
        directions, core_state = muon_transform.update(updates, state.base, params)
        gamma = jnp.where(state.count < orca_until, jnp.float32(orca_gamma), jnp.float32(0.0))
        new = _scale_invariant_hyperball_updates(params, directions, learning_rate, orca_gamma=gamma)
        return new, OrcaState(core_state, optax.safe_increment(state.count))

    return optax.GradientTransformation(orca_init, orca_update)


def muonw_step(
    *, learning_rate, weight_decay, momentum, nesterov, steps, muon_eps, coefficient_type, pre_norm="none"
) -> optax.GradientTransformation:
    """MuonW matrix step (KMA ``muon_mup_tpu.optimizer.muon_step``): ``-lr (O + weight_decay W)``. The Muon direction
    ``O`` already carries sqrt(max(1, fan_out/fan_in)); the decoupled decay uses the group LR without it."""
    direction = _grug_scale_with_muon(
        momentum=momentum,
        nesterov=nesterov,
        steps=steps,
        muon_eps=muon_eps,
        coefficient_type=coefficient_type,
        pre_norm=pre_norm,
    )

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("muonw_step requires params for decoupled decay")
        updates, state = direction.update(updates, state, params)
        updates = _match_named_sharding_to_params(updates, params)

        def step(u, p):
            if u is None:
                return None
            return -learning_rate * (u + weight_decay * p)

        return jax.tree.map(step, updates, params, is_leaf=lambda x: x is None), state

    return optax.GradientTransformation(direction.init, update_fn)


def logical_matrix_decay_mask(params):
    """AdamW decay mask of MuonW's head and Adam groups (KMA): logical matrices only, a stacked layer axis dropped."""

    def decay(param, path):
        path = ".".join(path) if isinstance(path, (tuple, list)) else str(path)
        logical_rank = param.ndim - int(".stacked." in path)
        return logical_rank >= 2

    return jax.tree.map(decay, params, leaf_key_paths(params))


def _is_matrix_stack(x) -> bool:
    return hasattr(x, "ndim") and x.ndim >= 2


ATTN_RES_QUERY_LR_SCALE = 0.1
"""Adam LR of the AttnRes pseudo-queries as a multiple of ``adam_lr``."""
KDA_BETA_LR_MULT = 2.0
"""MuonH LR multiple of the ``kda_beta`` group (the KDA write-strength projection)."""
_ADAM_LEAVES = re.compile(r"(?:^|\.)(value_embed|ve_lambda|ve_gate|qk_mult)$")
# ``radial_muonh``: the MuonH matrices whose output feeds a normalization through linear maps only, so the loss does
# not depend on their scale (Euler: <dL/dW, W> = 0) and they learn no radius. In the recipe (MLA global layers with
# ``mla_q_norm`` and ``mla_k_norm`` on, ``qk_norm`` off; latent MoE) these are the MLA KV down-projection (into
# ``kv_latent_norm``), the MLA query (per-head RMSNorm) and key up-projection (linear SConv, then per-head RMSNorm),
# and the MoE latent down-projection (into ``latent_norm``). KDA's q/k/v pass a SiLU before their norm, so they are
# not scale invariant and keep a radius. experiments/grug/fast_track/test_radial_muonh.py checks this set numerically.
RADIAL_FROZEN = re.compile(r"(?:^|\.)(?:stacked_blocks\.stacked\.attn\.(?:w_dkv|w_q|w_uk)|mlp\.w_latent_down)$")
RADIAL_MODES = ("nonsi", "softcap")
ADAM_ALIGN_MODES = ("muonc",)
"""``adam_align``: whose Adam-side rules the MuonH Adam groups take (``muonc``: Belay X0281's)."""
MUONC_ADAMW_DECAY = 0.05
"""``adam_align=muonc``: AdamW decoupled decay of the rank >= 2 leaves of every Adam group (Belay's
``MUONC_ANNEAL_ADAMW_DECAY``; the stacked per-layer gains, convs and KDA decay leaves are rank 2)."""
MUONC_ADAMC_DECAY = 0.3
"""``adam_align=muonc``: AdamC lambda of the ``adamc_adam`` group (router weights and token_embed), X0281's
``adamc_adam_decay``: ``p <- p - lr_t u - (lr_t^2 / lr_peak) lambda p``."""
ADAMC_ADAM_GROUP = "adamc_adam"
ADAMC_EMBED_GROUP = "adamc_embed"
"""``adam_align=muonc`` with ``embed_lr_mult`` m != 1 (operator node aae): token_embed alone, AdamC at m x the Adam LR,
``p <- p - m lr_t u - (m lr_t)^2 / (m lr_peak) lambda p`` (X0281's AdamC rule with its LR scaled by m)."""
# Node hyb: the Muon-matrix groups (group 1) of either carrier; every other group is group 2. The same set as
# angle_path_io.PATH_LABELS.
HYB_MATRIX_LABELS = ("muonh", "muonh_radial", "kda_beta", "kda_beta_radial")
# Node hys: group 2 split into its head part (2h: the output head's group, and the learned logit temperature when
# on) and its fallback part (2f: every other group-2 group: embeddings, routers, gates, rel-pos, norm gains, AttnRes
# queries, the kda Adam leaves). ``swap_head`` takes only 2h from the other carrier, ``swap_fallback`` only 2f.
HYB_HEAD_LABELS = ("adamh", "logit_temp")
HYB_MODES = ("swap", "same", "swap_head", "swap_fallback")


def power_anneal_schedule(base, peak, power, start=0, continuous=True):
    """tl's anneal rule (KMA ``muon_mup_tpu.optimizer.power_anneal_schedule``, commit dcf8950c9), ported for tl-d.

    ``s(t) = base(t) / peak`` is the run's own LR fraction (warmup, then the decay to ``min_lr_ratio``).
    start == 0 (whole run):  ``peak * s(t)**power``.
    start > 0, continuous:   ``base(t)`` before ``start``, ``base(t) * (s(t) / s(start))**(power - 1)`` from it, so the
                             step is continuous at ``start`` and falls as ``s**power`` from there.
    start > 0, literal:      ``base(t)`` before ``start``, ``peak * s(t)**power`` from it (a jump of s(start)**(power-1)).
    power == 1 returns ``base`` itself (bitwise the unannealed run).
    """
    if power == 1.0:
        return base
    peak = float(peak)
    if start <= 0:
        return lambda step: peak * jnp.power(jnp.maximum(base(step) / peak, 0.0), power)
    s_start = float(base(int(start))) / peak
    if s_start <= 0.0:
        raise ValueError(f"LR fraction at anneal start {start} is {s_start}")

    def schedule(step):
        lr = base(step)
        s = jnp.maximum(lr / peak, 0.0)
        factor = jnp.power(s / s_start, power - 1.0) if continuous else jnp.power(s, power - 1.0)
        return jnp.where(step >= start, lr * factor, lr)

    return schedule


def table_schedule(base, frac, peak: float, warmup_steps: int, steps: int, keep_last: bool = False):
    """Node elt: ``base`` itself when ``frac`` is None; else a per-update lookup table. The table's values are
    ``base`` evaluated (jitted, float32) at every update for ``"recipe"`` and the warmup updates, and
    ``float32(peak * frac[t])`` after the warmup. Update ``steps`` (past the end) repeats the last update's value.
    Node air: ``keep_last`` keeps ``base``'s own value at the last update (``steps - 1``) as well."""
    if frac is None:
        return base
    ts = jnp.arange(steps + 1, dtype=jnp.int32)
    vals = np.array(jax.device_get(jax.jit(base)(ts)), dtype=np.float32)
    if not isinstance(frac, str):
        last = vals[steps - 1]
        vals[warmup_steps:steps] = (float(peak) * frac[warmup_steps:]).astype(np.float32)
        if keep_last:
            vals[steps - 1] = last
        vals[steps] = vals[steps - 1]
    table = jnp.asarray(vals)

    def schedule(step):
        return table[jnp.clip(jnp.asarray(step, jnp.int32), 0, steps)]

    return schedule


AIR_TAU = 1.41496
"""AIR's timescale in post-warmup progress units, set once (not per rung) so its mean post-warmup angular step equals
nonsi + tl-d's (0.43357 of peak: 1% warmup, power-0.7 decay to 0.05, s^2 late anneal from 0.7937): the AIR paper
compares shapes at matched warmup, terminal and cumulative LR."""

ELR_SHAPES = ("msqrt", "pow0.4", "air", "wsd0.2", "wsd0.5", "air8", "hold1t", "pwl", "fa1.3", "ld3.4", "flat0.03", "flat0.3")
FLAT_SHAPES = {"flat0.03": 0.03, "flat0.3": 0.3}
"""Area-matched flat shapes (proposer j12414): linear from the peak to a level c over u in [0, u1], hold c to
u2 = 0.79365 (tl-d's anneal start fraction), then c (1 - x)**2 to 0 with x = (u - u2) / (1 - u2). c is solved in closed
form so the mean post-warmup step equals the recipe path's (FLAT_AREA = 0.43357 of peak, as AIR_TAU), so the total
angle is unchanged and only its time allocation moves. At fixed area a flat path minimizes the mean squared step
(Jensen); flat0.03 has mean g^2 0.2138, flat0.3 0.2404, against the recipe's 0.258."""
FLAT_AREA = 0.43357
FLAT_U2 = 5500 / 6930
FLAT_Q = 2.0


def flat_level(u1: float) -> float:
    """The hold level c of flat<u1>: u1 (1 + c) / 2 + c (u2 - u1) + c (1 - u2) / (q + 1) = FLAT_AREA."""
    return (FLAT_AREA - u1 / 2.0) / (u1 / 2.0 + (FLAT_U2 - u1) + (1.0 - FLAT_U2) / (FLAT_Q + 1.0))

MATCHED_AREA_SHAPES = {"fa1.3": (1.0, 1.3), "ld3.4": (2.0, 3.4)}
"""Matched-area shapes (proposer j12241): g(u) = (1 - u**a)**b with (a, b) chosen so the mean post-warmup step is the
recipe path's (0.434 of the peak with tl-d; fa1.3 1/2.3 = 0.4348, ld3.4 0.4346). fa1.3 = front-flat (1 - u)**1.3,
ld3.4 = late-drop (1 - u**2)**3.4: same peak, warmup, steps and total angle, different time allocation. Terminal 0."""
PWL_U_B = 0.318
PWL_V_B = 0.008 / 0.030
"""pwl (node elrs): Hunyuan "From LR to ELR" piecewise-linear ELR, linear from the peak to (u_b, v_b * peak), then
linear to 0. (u_b, v_b) is Figure 12's best point, read once in progress units (breakpoint step 1750 of a 200-step
warmup and ~5075-step horizon: u_b = 0.318; value 0.008 of peak 0.030), as node elrk (b76dd55b6). No grid; their
higher peak and shorter warmup are not part of the shape (fixed-peak ruling). Mean 0.5 * (1 + v_b) * u_b +
0.5 * v_b * (1 - u_b) = 0.2925 of the peak."""
ELR_TLD_SHAPES = ("d2z",)
"""Node elrw: shapes that rebuild tl-d's own path instead of replacing it by ``peak * g(u)``. d2z = the recipe's power-0.7
decay with floor 0 (not ``min_lr_ratio``), tl-d's s^2 matrix anneal from ``matrix_anneal_start`` and (with
``head_elr_shape``) tl-d's head rule ``peak * s0**head_anneal_power`` on that zero-floor base s0."""
ELR_ALL_SHAPES = (*ELR_SHAPES, *ELR_TLD_SHAPES)
HOLD1T_U0 = 5500 / 6930  # 0.79365, tl-d's start fraction (as proposer j12181's 2c58636ad)
HOLD1T_K = 19.0
"""hold1t (node elrw, j12158 derivation P5): hold at the peak to u0 = 0.7937 (tl-d's start fraction), then the inverse-time
tail 1 / (1 + K (u - u0) / (1 - u0)), K = 19, ending at 0.05 = the recipe's min_lr_ratio. One rule in progress."""
AIR8_TAU = 0.125
"""air8 (node elrs): AIR at the paper's default offset, alpha = K / 8 (Yu, Ma, Bin, He, arXiv 2610.40362, Eqs. 16-17,
as node air / j12156 read them), i.e. tau = 1/8 in post-warmup progress units at every rung. Unlike ``air`` it is not
area-matched: its mean post-warmup step is 0.250 of the peak (msqrt 1/3, pow0.4 0.286)."""
WSD_TAIL_POWER = 1.5
"""wsd<r>: hold at the peak, then (1 - x)**1.5 to zero over the last fraction r of post-warmup progress (Li et al.
2602.06797's functional-scaling-law optimum, as proposer j12164 read it)."""


def elr_shape_value(shape: str, u):
    """g(u) on post-warmup progress u in [0, 1], g(0) = 1, g(1) = 0.

    msqrt:  1 - u**0.5 (Hy ELR post, modded-nanogpt #343).   pow0.4: 1 - u**0.4 (#345).
    air:    affine inverse square root, ((1 + u/tau)**-0.5 - (1 + 1/tau)**-0.5) / (1 - (1 + 1/tau)**-0.5)
            (Yu et al. AIR: 1/sqrt(t) decay mapped affinely onto the peak and terminal values).
    wsd<r>: 1 for u < 1 - r, then (1 - (u - 1 + r) / r)**1.5.
    hold1t: 1 for u < u0, then 1 / (1 + K (u - u0) / (1 - u0)) (ends at 1 / (1 + K) = 0.05, not 0).
    pwl:    1 - (1 - v_b) u / u_b for u <= u_b, then v_b (1 - u) / (1 - u_b)."""
    if shape == "msqrt":
        return 1.0 - jnp.sqrt(u)
    if shape == "pow0.4":
        return 1.0 - jnp.power(u, 0.4)
    if shape in ("air", "air8"):
        tau = AIR_TAU if shape == "air" else AIR8_TAU
        end = (1.0 + 1.0 / tau) ** -0.5
        return (jnp.power(1.0 + u / tau, -0.5) - end) / (1.0 - end)
    if shape.startswith("wsd") and shape in ELR_SHAPES:
        r = float(shape.removeprefix("wsd"))
        x = jnp.clip((u - (1.0 - r)) / r, 0.0, 1.0)
        return jnp.power(1.0 - x, WSD_TAIL_POWER)
    if shape == "hold1t":
        x = jnp.clip((u - HOLD1T_U0) / (1.0 - HOLD1T_U0), 0.0, 1.0)
        return 1.0 / (1.0 + HOLD1T_K * x)
    if shape == "pwl":
        early = 1.0 - (1.0 - PWL_V_B) * u / PWL_U_B
        late = PWL_V_B * (1.0 - u) / (1.0 - PWL_U_B)
        return jnp.where(u <= PWL_U_B, early, late)
    if shape in MATCHED_AREA_SHAPES:
        a, b = MATCHED_AREA_SHAPES[shape]
        return jnp.power(jnp.clip(1.0 - jnp.power(u, a), 0.0, 1.0), b)
    if shape in FLAT_SHAPES:
        u1 = FLAT_SHAPES[shape]
        c = flat_level(u1)
        drop = 1.0 - (1.0 - c) * u / u1
        x = jnp.clip((u - FLAT_U2) / (1.0 - FLAT_U2), 0.0, 1.0)
        tail = c * jnp.power(1.0 - x, FLAT_Q)
        return jnp.where(u <= u1, drop, jnp.where(u <= FLAT_U2, c, tail))
    raise ValueError(f"matrix_elr_shape must be one of {ELR_SHAPES}, got {shape!r}")


def elr_shape_schedule(shape: str, peak: float, warmup_steps: int, total_steps: int):
    """The recipe's linear warmup to ``peak``, then ``peak * g(u)``, ``u = (step - warmup) / (total - warmup)``."""
    if shape not in ELR_SHAPES:
        raise ValueError(f"matrix_elr_shape must be one of {ELR_SHAPES}, got {shape!r}")
    peak = float(peak)

    def schedule(step):
        step = jnp.asarray(step, jnp.float32)
        warm = peak * step / max(warmup_steps, 1)
        u = jnp.clip((step - warmup_steps) / max(total_steps - warmup_steps, 1), 0.0, 1.0)
        return jnp.where(step < warmup_steps, warm, peak * jnp.maximum(elr_shape_value(shape, u), 0.0))

    return schedule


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
    coefficient_type: CoefficientType = "quintic"
    gate_router_weight_decay: float = 0.02
    kda_beta_group: str = "kda_beta"
    muon_pre_norm: str = "none"
    """MuonH momentum normalization before Newton-Schulz: ``none``, ``out`` or ``in`` (MuonEq). With
    ``muon_sparrow`` it applies to the Muon (non-Sparrow) matrices only. With ``matrix_direction=okls`` every
    gradient matrix is normalized before OKLS (``okls.okls_pre_norm``)."""
    muon_sparrow: bool = False
    """Operator node sparrow (2026-12-06): the Sparrow direction (arXiv 2611.31513) on the MuonH and learned-radius
    MuonH groups: ReLU^2 first-layer matrices (expert / shared w_up) take RowClip(Spectral(Row(G))), the KDA output gate
    Row(G), every other matrix Muon's. The hyperball step is unchanged (direction-normalized SparrowH). Off: Muon.
    With ``matrix_direction=okls``: Sparrow's map of the OKLS direction on those matrices, OKLS elsewhere
    (``okls.okls_sparrow_post``)."""
    muon_sparrow_scope: str = "up_g"
    """Node sparrow: which matrices take the Sparrow direction (``grugmuon_stacked.SPARROW_SCOPES``): ``up`` (w_up only),
    ``up_g`` (w_up and the KDA output gate), ``up_g_attn`` (also attention w_q/w_k/w_v)."""
    matrix_direction: str = "muon"
    """Operator node kls (2026-12-06): the direction of every MuonH sphere step. ``muon``: Newton-Schulz (the
    recipe). ``kl_shampoo``: the paper's QR KL-Shampoo (``kl_shampoo.py``) on the same momentum. ``okls``: Tilde's
    Online KL-Shampoo (``okls.py``, fresh inverse roots every step). The sphere step, radius and angle schedule are
    unchanged."""
    kls_beta: float = 0.95
    """Node kls: weight on the old KL-Shampoo statistics (factors and eigenvalues), the paper's 1 - beta_2."""
    kls_damping: float = 1e-3
    """Node kls: relative damping, lambda + kls_damping * mean(lambda) before every inverse root."""
    kls_freq: int = 1
    """Node kls: QR refresh of the eigenbases every ``kls_freq`` updates (1: tracked online)."""
    okls_beta1: float = 0.9684
    """Node okls: OKLS's Nesterov momentum EMA (the release's default)."""
    okls_beta2: float = 0.9482
    """Node okls: OKLS's Kronecker-factor EMA (the release's default)."""
    okls_eps: float = 1e-9
    """Node okls: OKLS's diagonal stability term (the release's default)."""
    okls_norm: str = "sphere"
    """Node okls: ``sphere`` keeps OKLS's magnitudes within a sphere; ``matrix`` rescales each matrix to Muon's norm."""
    okls_impl: str = "release"
    """okls kernel: ``release`` is the per-leaf port; ``kernel`` the same update batched by shape and spread over the
    devices (``okls_kernel``)."""
    okls_mm: str = "highest"
    """okls kernel: precision of OKLS's fp32 GEMMs (``highest``, ``bf16x3``, or ``tf32``; ``okls_impl=kernel`` only)."""
    okls_refresh_every: int = 1
    """okls kernel: recompute the inverse roots on every k-th update only (k = 1: every update, the release; kernel
    only). Changes the algorithm."""
    okls_balance: bool = False
    """okls stability: rescale each matrix's factor pair to equal mean eigenvalues after every update (the direction
    is invariant to that ratio, which otherwise drifts toward the eps floor; kernel only)."""
    okls_cans_delta: float | None = None
    """okls kernel: CANS root schedule for eigenvalue ratios down to this (``okls_kernel.cans.CANS_SCHEDULES``: 1e-2 to
    1e-6, 5 to 10 steps; None: the release's 10 steps; kernel only). Eigenvalues below it get a floored root."""
    okls_cans_gemm: str = "fp16"
    """okls kernel: ``tf32`` runs the ``okls_cans_delta`` root schedule with TF32 GEMMs instead of scaled fp16 copies."""
    okls_post: str = "none"
    """okls stage-1 variants. B2, ``ns``: orthogonalizes each OKLS direction with Muon's Newton-Schulz (this config's
    ``coefficient_type`` table and ``backend_steps``; not ``aol``); kernel only. B3, ``sparrow``: Sparrow's map on the
    OKLS direction (``muon_sparrow_scope``'s matrices take RowClip(Spectral(Row(D))) or Row(D), every other matrix
    Muon's Newton-Schulz of D; ``grugmuon_stacked._grug_scale_with_muon`` with momentum 0); either impl."""
    okls_eps_rel: float = 0.0
    """okls stability: take every inverse root of S + eps_rel (tr S / d) I, a ridge relative to the factor's mean
    eigenvalue (0: the release's absolute eps only). With ``okls_eps=0`` the direction ignores the gradient scale;
    the absolute eps floor otherwise swamps the shrinking factors (the eps 1e-7 / b2 .98 slow mode). Turns
    ``okls_balance`` on (the gauge pin without an absolute eps); kernel only."""
    okls_warm_ridge: float = 1.0
    """okls stability: the warm start's isotropic term, warm_ridge |S_0|_F / sqrt(d) I (1: the release; 0 needs
    ``okls_eps_rel``); kernel only (``okls_kernel.core``)."""
    kls_norm: str = "matrix"
    """Node kls: ``matrix`` rescales each matrix's direction to Muon's norm (MuonH's step allocation within a
    sphere); ``sphere`` keeps KL-Shampoo's own magnitudes."""
    muon_normuon_beta2: float = 0.0
    """Operator-optimizer directions: NorMuon (arXiv 2510.05491) on the MuonH groups, the second-moment decay of its
    per-output-unit normalization after Newton-Schulz (paper: 0.95). 0: off. With ``matrix_direction=okls`` it
    normalizes the OKLS direction (``okls.scale_by_normuon``)."""
    orca_gamma: float = 0.0
    """Operator-optimizer directions: ORCA (arXiv 2610.06116) shaping strength on the MuonH groups, scale-matched to
    the sphere (``orca_shaping``; paper: 1). 0: off."""
    orca_fraction: float = 0.25
    """ORCA's active window: shaping for the first floor(orca_fraction * num_train_steps) steps, then released."""
    muonh_decay_power: float | None = None
    """Decay shape of the MuonH LR after warmup: ``floor + (peak - floor) * (1 - p**power)`` over training
    progress ``p`` (modded-nanogpt MuonH records #345/#351). None keeps the shared schedule (linear = 1)."""
    adam_ademamix_alpha: float = 0.0
    """AdEMAMix (arXiv 2409.03152) on the plain-Adam groups: weight of a slow gradient EMA added to Adam's
    first moment, warmed up linearly over the run (0: off; the paper uses 5-8)."""
    adam_ademamix_beta3: float = 0.999
    """Decay of the AdEMAMix slow EMA, warmed up over ``adam_ademamix_warmup`` as in the paper."""
    adam_lr_mult: float = 1.0
    """belay-wn node alr (the person's 2026-11-26 Adam LR fairness ruling): the peak of the Adam-group schedule as a
    multiple of ``adam_lr``, the same for the MuonH and the MuonW/MuonC builds. It scales every group that reads the
    ``adam_lr`` hyperparameter (``adam``, ``embed``, ``router``, ``attn_res_query``, ``kda_beta_adam``, ``kda_decay``,
    ``null_gain``, ``embed2``); the MuonH/Muon matrices and the head (``adamh``, on the MuonH/head schedule) do not read
    it. At 1.0 nothing is multiplied (bitwise the recipe)."""
    router_lr_mult: float = 1.0
    """LR multiplier of the router weights alone (of ``adam_lr`` or, with ``router_group=muonh``, the MuonH LR)."""
    embed_lr_mult: float = 1.0
    """Proposer j13431: LR of ``token_embed`` alone, as a multiple of the Adam-group LR (after ``adam_lr_mult``).
    Needs ``embed_optimizer`` other than ``adam_group`` (``ademamix`` keeps the Adam group's own moments and no decay,
    so at 1.0 the table's update is the recipe's). Large-vocabulary theory (Hayou & Liu 2025, arXiv 2506.15025) puts
    the optimal embedding LR at about sqrt(width) times the hidden LR, above the shared Adam LR."""
    embed_optimizer: EmbedOptimizer = EmbedOptimizer.ADAM_GROUP
    """How ``token_embed`` (the input table alone) is optimized, at the Adam LR (``EmbedOptimizer``)."""
    embed_weight_decay: float = 0.0
    """Fixed (not annealed) decoupled decay of ``token_embed``, ``p <- p (1 - adam_lr_t wd) - adam_lr_t u``; needs
    ``embed_optimizer`` ``ademamix`` or ``adam``."""
    radial_muonh: str | None = None
    """Learned log-radius per MuonH sphere (``radial_muonh.py``): ``W = exp(s) r0 W_hat``, ``s`` stepped by Adam on
    ``<G, W>`` at the group's MuonH LR. None: off. ``nonsi``: no bound, on every MuonH sphere except the scale-invariant
    ``RADIAL_FROZEN`` (the ``kda_beta`` group included, at its own LR). ``softcap``: an outward-only barrier keeps
    ``|s| < radial_muonh_cap``, on the ``muonh`` group except ``RADIAL_FROZEN`` (``kda_beta`` stays plain MuonH)."""
    radial_muonh_cap: float = 0.0
    """The softcap bound c on the log-radius (radius within ``r0 e^{+-c}``); only with ``radial_muonh=softcap``."""
    radial_lr_mult: float = 1.0
    """belay-wn node bnt: radial MuonH's matrix LR as a multiple of the recipe's MuonH LR, as KMA ns's ``--lr-mult``
    (f29cd7197): every Muon matrix (``muonh``, ``kda_beta``, the sphere step of ``muonh_radial`` / ``kda_beta_radial``,
    tl-d-annealed when on) and the log-radius rate with it (KMA: rho_lr = rho_lr_mult x the matrix LR). The AdamH
    head and the Adam groups stay at the recipe's LR, like ``muonw_lr_mult``. At 1.0 nothing is multiplied."""
    radial_rho_lr_mult: float = 1.0
    """belay-wn node bnt: the log-radius rate as a multiple of its default (``RHO_LR_MULT`` x the matrix LR), as KMA
    ns's ``--rho-lr-mult``. Only with ``radial_muonh``. At 1.0 the radius rate is exactly the default."""
    radial_pin: str = ""
    """Operator node pin (2026-12-01, the d1536 radius sawtooth): learned radii with a pinned total. After each
    log-radius step the pinned slices of the ``muonh_radial`` group share one common shift so that their summed squared
    Frobenius norm stays at its initial value (``radial_muonh.RADIAL_PIN_MODES``): ``writers`` (every slice that writes
    the residual stream: attention w_o, routed expert w_down, w_latent_up, shared-expert w_down), ``family`` (each
    stacked leaf over its layers), ``global`` (every learned-radius slice). Pinned slices take no softcap barrier (the
    pin bounds them); the others keep it. Empty: off (exactly the previous update)."""
    radial_pin_rho: float = 0.0
    """Node pinb (2026-12-02): bounds on a pinned group's shares (``radial_muonh.share_bounds``): with initial shares
    u_i, every share stays in [(1 - beta) u_i, (1 - beta) u_i + beta], beta = (rho^2 - 1) / (L_eff - 1) clipped to
    [0, 1], so an average slice moves between sqrt(1 - beta) and rho times its start. The step is projected onto
    that set (total fixed). 0: unbounded (the plain pin, exactly as before). Needs ``radial_pin``."""
    radial_rho_path: str = "base"
    """Operator node pin: which LR path the log-radius rate follows. ``base``: the recipe's MuonH LR (the previous
    behaviour, unannealed under AIR / tl-d). ``angle``: the sphere step's own angular LR (the AIR path with its anneal),
    as Belay's X0268 does, so the radii slow with the matrices and freeze in the anneal."""
    adam_align: str = ""
    """Operator node aam (2026-12-04): the Adam side of Belay's X0281 (MuonC, ``muonc_anneal_decay`` with
    ``muonc_anneal_adamc`` and ``adamc_adam_decay=0.3``) on the MuonH recipe; the Muon matrices and the AdamH head
    keep their rules. ``muonc``: (a) every Adam group (``adam``, ``attn_res_query``, ``kda_beta_adam``,
    ``kda_decay``, ``null_gain``, ``router``) is AdamW with decay ``MUONC_ADAMW_DECAY`` on its rank >= 2 leaves in
    place of the recipe's annealed gate/router decay; (b) the MoE router weights and ``token_embed`` move to the
    ``adamc_adam`` group, Adam at the Adam LR with AdamC decay ``MUONC_ADAMC_DECAY``. Needs the recipe's embedding
    optimizer and Adam LR (no ``embed_optimizer`` / ``adam_lr_mult``). With ``embed_lr_mult`` m != 1 (node aae)
    token_embed alone moves on to ``adamc_embed``: the same AdamC rule at m x the Adam LR. Empty: off (exactly as
    before)."""
    radial_r0_mult: float = 1.0
    """belay-wn node bnr: the initial radius r0 of every learned-radius sphere (the ``muonh_radial`` and
    ``kda_beta_radial`` leaves) as a multiple of the model's init: those leaves are multiplied by this at init
    (``scale_initial_params``, called by train.py's ``initial_state`` before the optimizer state is built). The sphere
    step keeps |W|, so r0 is the leaf's initial norm. Frozen (``RADIAL_FROZEN``) spheres, the head and the Adam groups
    keep their init. Only with ``radial_muonh``. At 1.0 the params are returned untouched."""
    radial_r0_table: str = ""
    """belay-wn node psn: per-slice initial radius. A JSON table (``psn_radius.load_table``; a bare name is looked up
    next to this file) mapping each learned-radius sphere's W&B ``params/norm`` key (one layer of a stacked leaf, or a
    whole 2-D leaf) to a Frobenius norm. At init every slice of the ``muonh_radial`` / ``kda_beta_radial`` leaves is
    rescaled to its table norm (``scale_initial_params``); the sphere step keeps |W|, so that is the slice's r0.
    Frozen (``RADIAL_FROZEN``) spheres, the head and the Adam groups keep their init. Empty: off. Excludes
    ``radial_r0_mult`` != 1."""
    radial_radius_frozen: bool = False
    """belay-wn node psn: the learned-radius leaves take the plain MuonH sphere step (no log-radius), so their size
    stays at r0 (the init, or ``radial_r0_table``'s per-slice norms) and only the direction trains. Same angular LR
    (tl-d-annealed when on) as the radial form's sphere step, so this is radial MuonH with the radius step set to 0."""
    radial_norm_replay: str = ""
    """Operator node nrp (2026-12-04): a per-slice norm trajectory table (``norm_replay.py``; JSON, relative to this
    directory) that sets the radius of every learned-radius slice at every update (and at init) while the direction
    takes the recipe's MuonH sphere step at the same angular LR. With it ``kda_beta`` also joins the learned-radius
    set (``kda_beta_radial``, its own LR as plain MuonH). Empty: off. Needs ``radial_muonh``; excludes
    ``radial_radius_frozen``, ``radial_pin``, ``radial_r0_table`` and ``radial_r0_mult`` != 1."""
    muonw: bool = False
    """MuonW baseline (belay-wn node lad), ported from the KMA d768 code (``muon_mup_tpu.MuonWComparisonConfig`` with
    ``aux_weight_decay``, commit 8e2406d30). Off: the recipe's MuonH. On, with the same groups, LR schedules and
    Muon direction (Newton-Schulz with sqrt(max(1, fan_out/fan_in))):

    - ``muonh`` / ``kda_beta`` matrices: ``W <- W - lr_m (O + muonw_matrix_weight_decay W)``, ``O`` the Muon
      direction, ``lr_m = muonw_lr_mult x`` the MuonH schedule (x ``KDA_BETA_LR_MULT`` for ``kda_beta``); no sphere.
    - ``adamh`` head: AdamW at the (unmultiplied) MuonH schedule, decay ``muonw_aux_weight_decay``.
    - every Adam group (``adam``, ``router``, ``attn_res_query``, KDA gates, ``embed``, ...): AdamW at its own recipe
      LR, decay ``muonw_aux_weight_decay``. AdamW decay is masked to logical matrices (rank >= 2 once a stacked
      layer axis is dropped), as in KMA; it replaces the recipe's annealed gate/router decay."""
    muonw_lr_mult: float = 1.0
    """MuonW matrix LR as a multiple of the recipe's MuonH LR (the head and Adam LRs stay at the recipe's)."""
    muonw_matrix_weight_decay: float = 0.1
    muonw_aux_weight_decay: float = 0.1
    muonc: bool = False
    """MuonC (Defazio, arXiv 2506.02285; belay-wn nodes mcd/lad4), only with ``muonw``: the ``muonh`` / ``kda_beta``
    matrices decay with ``lambda_t = muonw_matrix_weight_decay * lr_t / lr_max``, so their step is
    ``-lr_m (O + lambda_t W)`` and the decay term ``(lr_m lr_t / lr_max) lambda W``. ``lr_t / lr_max`` is the MuonH
    schedule's ratio to its peak ``learning_rate`` (the same for ``kda_beta``, a constant multiple; ``muonw_lr_mult``
    cancels). The AdamW head and every Adam group keep MuonW's unscaled decay. At ``lr_t = lr_max`` it is MuonW."""
    muonw_init_mult: float = 1.0
    """belay-wn node mci (q0213 part b): MuonW/MuonC's starting size. Every leaf of the ``muonh`` and ``kda_beta``
    groups (all the hidden Muon matrices, scale-invariant ones included) is multiplied by this at init
    (``scale_initial_params``, called by train.py's ``initial_state`` before the optimizer state is built). The head,
    embeddings and every Adam group keep their init. Only with ``muonw``. At 1.0 the params are returned untouched."""
    muonw_init_law: bool = False
    """belay-wn node mci: MuonW/MuonC's starting size at the law ball's size (L149 cap at this config's own decay).
    Every slice (a 2-D leaf, or one layer of a stacked leaf; a 4-D expert bank's whole layer) of the ``muonh`` and
    ``kda_beta`` leaves is rescaled at init to kappa |U_slice|_typ, kappa = sqrt(tau e_max / (2 lambda)) with tau =
    ``ball_law_tau`` (39), e_max = ``learning_rate`` x ``muonw_lr_mult`` (the Muon matrices' peak LR) and lambda =
    ``muonw_matrix_weight_decay``; |U|_typ is law_ball's shape-only Muon update norm. One kappa for both groups, as the
    law ball. Shape, lr_max and lambda only: no data. Only with ``muonw``; excludes ``muonw_init_mult`` != 1."""
    muonw_head_lr_mult: float = 1.0
    """MuonW's ``adamh`` head AdamW LR as a multiple of its default (the unmultiplied MuonH schedule); belay-wn node
    lwh (the best measured d768 MuonW head, x0.35). Only with ``muonw``. At 1.0 the optimizer is built exactly as
    before (no multiplication is traced), so default-head MuonW runs are unchanged."""
    head_anneal_power: float = 1.0
    """tl-d (belay-wn node ltd; tl at KMA d768, commit dcf8950c9): the AdamH head's relative step is
    ``peak * s(t)**head_anneal_power`` over the whole run, ``s(t) = lr_t / peak`` the MuonH schedule's fraction
    (2: the head step multiplied by s(t) once more; 1: the recipe, bitwise). With ``muonw`` (node lmca, as KMA's
    mw/mcs): the AdamW head's LR follows the same schedule (its lr-scaled decoupled decay with it)."""
    matrix_anneal_power: float = 1.0
    """tl-d: every Muon matrix's angular (sphere) step -- ``muonh``, ``kda_beta`` and the sphere part of
    ``muonh_radial`` / ``kda_beta_radial`` -- follows ``power_anneal_schedule(lr, peak, power, matrix_anneal_start,
    matrix_anneal_continuous)``. The learned log-radius keeps its rate at the unannealed ``lr_t``; Adam groups are
    unchanged. 1: the recipe, bitwise. With ``muonw`` (node lmca, KMA's AnnealMuonCConfig): the Muon matrices' LR
    ``lr_m`` is ``muonw_lr_mult`` x this annealed schedule, so the step ``-lr_m (O + lambda_t W)`` anneals with it,
    and MuonC's ratio is the annealed LR over the peak (``lambda_t = lambda lr'_t / lr_max``)."""
    matrix_anneal_start: int = 0
    """First update of the matrix angle anneal (0: the whole run)."""
    matrix_anneal_continuous: bool = True
    """Continuous form: ``lr_t (s(t) / s(start))**(power - 1)`` from ``start`` (no jump); literal: ``peak s(t)**power``."""
    muonw_uh: bool = False
    """belay-wn node uhs2 (L143/L144): the unnormalized hyperball (``unnorm_hyperball.py``), only with ``muonw``. The
    ``muonh`` / ``kda_beta`` matrices take MuonH's hyperball step with no rescale to the sphere, ``-lr_m |W| O/|O|``
    (per slice, MuonH's relative step), plus MuonW's decay term ``-lr_m lambda_t W`` (``muonc``: lambda_t = lambda
    lr'_t / lr_max; else constant). Head and Adam groups are MuonW/MuonC's AdamW, unchanged. Off: nothing changes."""
    muon_step_stats: bool = False
    """belay-wn node uhs2: logging-only per-slice step statistics (``unnorm_hyperball.MuonStepStats``) in the MuonW /
    MuonC / UH matrix state, only with ``muonw``. The update expression is unchanged."""
    ball_kappa_mult: float | None = None
    """belay-wn node lbt (t0065): the law-cap no-decay ball (``law_ball.py``, KMA lcb). None: off (nothing changes).
    Set: on the recipe's MuonH path, the ``muonh`` and ``kda_beta`` matrices take Muon's step with no decay at
    ``ball_lr_mult`` x their (tl-d-annealed) MuonH schedule as an absolute LR, projected onto
    |W|_F <= ``law_ball_kappa`` |U_l|_typ per slice when a step leaves it; the AdamH head and the Adam groups are the
    recipe's (tl-d's head anneal when on)."""
    head_law_decay: float | None = None
    """belay-wn node lgd (t0096): the law head. None: off (the AdamH head exactly as before). Set (MuonH path only):
    the AdamH head keeps its direction step and stays on a sphere, whose radius follows the AdamW norm law
    r_t = r0 sqrt(rho_t), rho_{t+1} = (1 - head_law_decay eta_t)^2 rho_t + eta_t^2 / sigma0^2, rho_0 = 1, with eta_t the
    head's own (tl-d-annealed) LR and sigma0 the head's init RMS (``adamh.scale_by_adamh_law``). lgd sets it to MuonC's
    head decay, 0.05."""
    learned_logit_temp: bool = False
    """belay-wn node lgt (t0098): the model's learned logit log-temperature ``logit_log_temp`` (a scalar, from 0) gets
    its own group ``logit_temp``: plain Adam (beta1, beta2, epsilon) at the head's LR schedule (tl-d's annealed head LR
    when the anneal is on; MuonW/MuonC's head LR including ``muonw_head_lr_mult``), no decay. Needs the model's
    ``learned_logit_temp``. False: no such group, every other group exactly as before."""
    ball_lr_mult: float = 1.0
    """The ball's matrix LR as a multiple of the recipe's MuonH LR (MuonC's ladder multiplier, 1)."""
    ball_law_weight_decay: float = 0.1
    """MuonC's matrix decay lambda, used only in the cap law (the ball itself has no decay)."""
    ball_law_tau: float = 39.0
    """The law's momentum-noise factor tau (L13)."""
    matrix_elr_shape: str | None = None
    """belay-wn ELR-shape ruling (2026-11-24/25): replace every Muon matrix's angular-step path (``angle_lr``; tl-d's
    late anneal included) by ``peak * g(u)`` after the recipe's own linear warmup, ``u`` = post-warmup progress, with
    the peak, warmup and step count unchanged (``ELR_SHAPES``). None: off, nothing changes (bitwise)."""
    head_elr_shape: bool = False
    head_elr_power: float | None = None
    """Node elrs: with ``head_elr_shape``, the head's step is ``peak * g(u)**head_elr_power`` instead of
    ``g(u)**head_anneal_power`` (1.0: the head follows the shape itself, no tl-d anneal on top). None: tl-d's power."""
    """With ``matrix_elr_shape``: the head's step is ``peak * g(u)**head_anneal_power`` (tl-d's head rule on the new
    shape) in place of ``peak * s(t)**head_anneal_power``. False: the head keeps its path exactly."""
    elr_warmup: float | None = None
    """belay-wn node d5s (ruling 2026-11-25, fixed-peak ELR axes): the warmup fraction of the base ELR path that the
    Muon matrices' angular step and the head's step are built on (tl-d's anneals then act on it as before). The base is
    the recipe's power decay ``_power_decay_schedule(peak, peak * floor, int(elr_warmup N), N, muonh_decay_power)``;
    the log-radius rate and every Adam group keep the recipe's schedule. None: the recipe's ``warmup`` (bitwise off)."""
    elr_floor: float | None = None
    """belay-wn node d5s: the floor (fraction of peak) of that base ELR path, in place of ``min_lr_ratio`` for the
    matrices' angle and the head only. None: ``min_lr_ratio`` (bitwise off). The tl-d anneal start is the existing
    ``matrix_anneal_start`` (d5s's as0.6/as0.9 cells set it to round(f N))."""

    elr_hold: float | None = None
    """belay-wn node fh (front-heavy, area-matched): the Muon matrices' angle base holds the peak for post-warmup
    progress ``u <= elr_hold``, then decays as ``floor + (peak - floor) (1 - x**elr_hold_power)``,
    ``x = (u - elr_hold) / (1 - elr_hold)`` (``_hold_power_schedule``); tl-d's late matrix anneal then acts on it as
    before (``matrix_anneal_start``, continuous). The arm solves ``elr_hold_power`` so the annealed angle's area equals
    the recipe's (speedrun_arm.fh_power). The head (tl-d's rule on the recipe base), the log-radius rate and the Adam
    groups keep the recipe's schedules. None: off (bitwise the recipe)."""
    elr_hold_power: float | None = None
    """belay-wn node fh: the decay exponent q after the hold; set together with ``elr_hold``."""
    elr_hold_floor: float | None = None
    """belay-wn node fhq: the floor (fraction of peak) of the front-heavy angle base alone, in place of
    ``min_lr_ratio`` (the q0.25-fm cell re-solves it so the annealed angle keeps the control's area at a directly set
    q). Needs ``elr_hold``; the head, the radius rate and the Adam groups keep ``min_lr_ratio``. None: bitwise fh."""

    elr_table: str | None = None
    """belay-wn node elt (ruling 2026-11-26, step (1): an arbitrary per-step angle sequence): a JSON file (absolute, or
    relative to the repository root) whose ``sequences[elr_table_seq]`` gives the Muon matrices' angle and the head's
    step per update as fractions of the fixed peak (``load_elr_table``). It replaces the whole realized path (tl-d's
    anneal is not applied on top: node elm's sequences are the annealed path). The recipe's warmup steps stay the
    recipe's own float32 values; the log-radius rate and the Adam groups keep the recipe's schedules. An entry
    ``"recipe"`` is the recipe's own path evaluated per step (bitwise the recipe). None: off."""
    elr_table_seq: str | None = None
    """belay-wn node elt: the sequence name in ``elr_table`` (set together)."""

    @property
    def elr_base_on(self) -> bool:
        return self.elr_warmup is not None or self.elr_floor is not None

    angle_alloc: str | None = None
    """belay-wn node elra (``angle_alloc.py``): reallocate each step's angle across the Muon matrices at fixed
    parameter-weighted mean, after the whole group transform. ``sig``: w_i from each matrix's own signal fraction;
    ``perm``: the same w permuted across matrices every 100 steps (control); ``one``: w = 1 (bitwise the inner update).
    None: off, nothing is wrapped (bitwise). MuonH path only (the sphere / radial-sphere groups). ``dstep`` /
    ``dblock`` (proposer j12274): information-free +-50% angle dither at fixed mean_p (the Jensen test)."""

    angle_alloc_stop_step: int = 0
    """With a dither ``angle_alloc``: w = 1 (the control's step) from update stop_step + 1 on; 0 never stops."""

    elr_clg: str | None = None
    """belay-wn node clg (``elr_clg.py``): the closed-loop global ELR multiplier on the Muon matrices, after the
    whole group transform. ``log``: the hypergradient statistics only (updates bitwise the inner ones); ``clg``: the
    angle times exp(z), z driven by the measured hypergradient, never above the peak; ``replay``: z from another
    run's ``clg`` history (``elr_clg_replay``). None: off, nothing is wrapped (bitwise). On the MuonH path the step is
    rotated along its sphere (tangent geometry); with ``muonw`` (MuonC, labelled side cell) the update is scaled."""
    elr_clg_replay: str | None = None
    """With ``elr_clg=replay``: the URL (or path) of the source run's history JSON."""

    angle_path: str | None = None
    """belay-wn node htx (``angle_path.py``): ``log`` keeps every Muon slice's exact per-update angle in the optimizer
    state (updates bitwise the inner ones; MuonH or MuonW/MuonC); ``replay`` rotates every Muon slice's sphere step to
    the angle a ``log`` run took at that slice and update (``angle_path_source``), the radius change kept (MuonH path
    only). None: off, nothing is wrapped (bitwise)."""
    angle_path_source: str | None = None
    """With ``angle_path=replay``: the URL (or path) of the source run's history .npz."""

    logit_treplay: str | None = None
    """belay-wn node tr0 (``logit_treplay.py``, labelled mechanism test): the model's log-temperature leaf s follows a
    prescribed per-step path instead of being learned (its ``logit_temp`` group is zeroed and a wrapper outside every
    group sets s's update). ``open``: s_t = path[t] (a multiplier on the head output); ``track``: s chosen each step so
    that exp(s) |W_head|_F |g_final_norm|_2 = exp(path[t]). Needs ``learned_logit_temp`` and ``logit_treplay_path``.
    None: off, nothing is wrapped (bitwise)."""
    logit_treplay_path: str | None = None
    """With ``logit_treplay``: the URL (or path) of the per-step path JSON (``tr0.build_path``)."""

    hyb_group2: str | None = None
    """belay-wn node hyb (t0466, labelled mechanism test): a parameter-group crossover. Group 1 is every Muon matrix
    (the ``HYB_MATRIX_LABELS`` groups: hidden 2-D / stacked slices, GatedNorms, kda_beta); group 2 is everything else
    (head, embeddings, norm gains, biases, routers, every Adam-family group). The config's own carrier (MuonW/MuonC
    with ``muonw``, else the MuonH / radial-MuonH path) keeps group 1, its mask and its init; ``swap`` takes group 2's
    transforms from the OTHER carrier built from this same config's fields (MuonC's AdamW groups at
    ``muonw_aux_weight_decay`` and ``muonw_head_lr_mult``, or MuonH's AdamH head and Adam groups), on the same injected
    schedules. ``same`` composes both groups through the same hybrid code from the own carrier (bitwise the carrier;
    the check's reproduction cell). Node hys: ``swap_head`` takes only the head part of group 2 (``HYB_HEAD_LABELS``)
    from the other carrier, ``swap_fallback`` only the rest of group 2. None: off, nothing changes (bitwise)."""

    @property
    def elr_clg_geometry(self) -> str:
        return "full" if self.muonw else "tangent"

    @property
    def anneal_on(self) -> bool:
        return (
            self.head_anneal_power != 1.0
            or self.matrix_anneal_power != 1.0
            or self.matrix_elr_shape is not None
            or self.elr_base_on
            or self.elr_hold is not None
            or self.elr_table is not None
        )

    @property
    def law_ball_kappa_star(self) -> float:
        """MuonC's plateau law sqrt(tau e_max / (2 lambda)) at this config's own peak LR (x ``ball_lr_mult``)."""
        from experiments.grug.fast_track.law_ball import law_kappa_star

        return law_kappa_star(self.learning_rate * self.ball_lr_mult, self.ball_law_weight_decay, self.ball_law_tau)

    @property
    def law_ball_kappa(self) -> float | None:
        """The ball's cap in units of |U_l|_typ: ``ball_kappa_mult`` x kappa*; None when the ball is off."""
        return None if self.ball_kappa_mult is None else self.ball_kappa_mult * self.law_ball_kappa_star

    def muonh_schedule(self, num_train_steps):
        """The MuonH LR schedule (also the AdamH head's): the shared schedule, or the power decay when set."""
        if self.muonh_decay_power is None:
            return self.lr_scheduler(num_train_steps)
        return _power_decay_schedule(
            self.learning_rate,
            self.learning_rate * self.min_lr_ratio,
            _convert_frac_or_steps(self.warmup, num_train_steps),
            num_train_steps,
            self.muonh_decay_power,
        )

    def annealed_schedules(self, num_train_steps):
        """tl-d's head and matrix-angle schedules as ``build`` injects them, or the ELR shape's when set."""
        learning_rate_schedule = self.muonh_schedule(num_train_steps)
        if self.elr_base_on:
            # Node d5s: the angle and head base path at its own warmup / floor; the radius rate keeps the recipe's.
            learning_rate_schedule = _power_decay_schedule(
                self.learning_rate,
                self.learning_rate * (self.min_lr_ratio if self.elr_floor is None else self.elr_floor),
                _convert_frac_or_steps(self.warmup if self.elr_warmup is None else self.elr_warmup, num_train_steps),
                num_train_steps,
                self.muonh_decay_power,
            )
        head_lr = power_anneal_schedule(learning_rate_schedule, self.learning_rate, self.head_anneal_power)
        angle_lr = power_anneal_schedule(
            learning_rate_schedule,
            self.learning_rate,
            self.matrix_anneal_power,
            self.matrix_anneal_start,
            self.matrix_anneal_continuous,
        )
        if self.elr_hold is not None:
            # Node fh: the angle alone on the front-heavy base (hold, then a faster power decay), tl-d's anneal on top.
            hold_base = _hold_power_schedule(
                self.learning_rate,
                self.learning_rate * (self.min_lr_ratio if self.elr_hold_floor is None else self.elr_hold_floor),
                _convert_frac_or_steps(self.warmup, num_train_steps),
                num_train_steps,
                self.elr_hold,
                self.elr_hold_power,
            )
            angle_lr = power_anneal_schedule(
                hold_base,
                self.learning_rate,
                self.matrix_anneal_power,
                self.matrix_anneal_start,
                self.matrix_anneal_continuous,
            )
        if self.matrix_elr_shape == "d2z":
            # Node elrw: tl-d's own rule on the recipe's decay with floor 0 (the radius rate keeps ``learning_rate``).
            zero_floor = _power_decay_schedule(
                self.learning_rate,
                0.0,
                _convert_frac_or_steps(self.warmup, num_train_steps),
                num_train_steps,
                self.muonh_decay_power,
            )
            angle_lr = power_anneal_schedule(
                zero_floor,
                self.learning_rate,
                self.matrix_anneal_power,
                self.matrix_anneal_start,
                self.matrix_anneal_continuous,
            )
            if self.head_elr_shape:
                head_lr = power_anneal_schedule(zero_floor, self.learning_rate, self.head_anneal_power)
        elif self.matrix_elr_shape is not None:
            warmup_steps = _convert_frac_or_steps(self.warmup, num_train_steps)
            angle_lr = elr_shape_schedule(self.matrix_elr_shape, self.learning_rate, warmup_steps, num_train_steps)
            if self.head_elr_shape:
                power = self.head_anneal_power if self.head_elr_power is None else self.head_elr_power
                head_lr = power_anneal_schedule(angle_lr, self.learning_rate, power)
        if self.elr_table is not None:
            # Node elt: the per-step table replaces the realized angle (and, when the entry gives one, the head) path.
            warmup_steps = _convert_frac_or_steps(self.warmup, num_train_steps)
            fracs = load_elr_table(self.elr_table, self.elr_table_seq, num_train_steps, warmup_steps)
            angle_lr = table_schedule(
                angle_lr, fracs["matrix"], self.learning_rate, warmup_steps, num_train_steps, fracs["recipe_last"]
            )
            head_lr = table_schedule(head_lr, fracs["head"], self.learning_rate, warmup_steps, num_train_steps)
        return dict(head_lr=head_lr, angle_lr=angle_lr)

    def build(self, num_train_steps):
        learning_rate_schedule = self.muonh_schedule(num_train_steps)
        adam_peak = self.adam_lr if self.adam_lr_mult == 1.0 else self.adam_lr * self.adam_lr_mult  # node alr
        adam_lr_schedule = self.lr_scheduler(num_train_steps, override_lr=adam_peak)

        treplay_path = None
        if self.logit_treplay is not None:
            from experiments.grug.fast_track.logit_treplay import load_path

            treplay_path = load_path(self.logit_treplay_path, num_train_steps, self.logit_treplay)

        def logit_temp_group(lr):
            """Node lgt's learned s, or node tr0's prescribed s (no group step; the outer wrapper sets it)."""
            return optax.set_to_zero() if treplay_path is not None else logit_temp_at(lr)

        def treplay_wrap(tx):
            """Node tr0: ``tx`` wrapped by the prescribed log-temperature path; ``tx`` itself when off."""
            if treplay_path is None:
                return tx
            from experiments.grug.fast_track.logit_treplay import logit_treplay

            return _named_scope_transform("opt_logit_treplay", logit_treplay(tx, self.logit_treplay, treplay_path))

        path_source = None
        if self.angle_path == "replay":
            from experiments.grug.fast_track.angle_path import load_source

            path_source = load_source(self.angle_path_source, num_train_steps)

        def path_wrap(groups):
            """Node htx: ``groups`` wrapped by the per-slice angle logger / replay; ``groups`` itself when off."""
            if self.angle_path is None:
                return groups
            from experiments.grug.fast_track.angle_path import angle_path

            return _named_scope_transform(
                "opt_angle_path", angle_path(groups, self.create_mask, self.angle_path, num_train_steps, path_source)
            )

        clg_replay = None
        if self.elr_clg == "replay":
            from experiments.grug.fast_track.elr_clg import load_replay

            clg_replay = load_replay(self.elr_clg_replay, num_train_steps)

        def clg_wrap(groups, angle_lr):
            """Node clg: ``groups`` wrapped by the closed-loop ELR multiplier (``frac`` = this update's matrix-angle
            schedule over its peak); ``groups`` itself when ``elr_clg`` is off."""
            if self.elr_clg is None:
                return treplay_wrap(groups)
            from experiments.grug.fast_track.elr_clg import elr_clg

            frac = angle_lr / self.learning_rate
            return treplay_wrap(_named_scope_transform(
                "opt_elr_clg",
                elr_clg(groups, self.create_mask, self.elr_clg, self.elr_clg_geometry, num_train_steps, frac, clg_replay),
            ))

        # Operator-optimizer directions: NorMuon and ORCA on the MuonH groups; empty at their defaults, so the
        # transforms (and their states) are exactly as before.
        direction_kw = {}
        if self.muon_normuon_beta2:
            direction_kw["normuon_beta2"] = self.muon_normuon_beta2
        if self.orca_gamma:
            direction_kw.update(orca_gamma=self.orca_gamma, orca_until=int(self.orca_fraction * num_train_steps))

        def sphere_step(lr):
            """The MuonH sphere step at ``lr``: Newton-Schulz direction, or KL-Shampoo's (node kls)."""
            if self.matrix_direction == "okls":
                from experiments.grug.fast_track.okls import okls_pre_norm, okls_sparrow_post, scale_with_okls_h

                return scale_with_okls_h(
                    learning_rate=lr, beta1=self.okls_beta1, beta2=self.okls_beta2, eps=self.okls_eps,
                    norm=self.okls_norm, impl=self.okls_impl, mm=self.okls_mm, refresh_every=self.okls_refresh_every,
                    balance=self.okls_balance, cans_delta=self.okls_cans_delta, cans_gemm=self.okls_cans_gemm,
                    post="none" if self.okls_post == "sparrow" else self.okls_post, eps_rel=self.okls_eps_rel,
                    warm_ridge=self.okls_warm_ridge,
                    ns_coeffs=(tuple(_newton_schulz_coefficients(self.coefficient_type, self.backend_steps))
                               if self.okls_post == "ns" else ()),
                    # B3: Sparrow's map (RowClip(Spectral(Row(.))) on its matrices, Row on the gates, Muon's
                    # Newton-Schulz elsewhere) applied to the OKLS direction; momentum 0 makes it a pure map.
                    # muon_sparrow: Sparrow's map on its own matrices only, OKLS's direction on the rest.
                    post_tx=(_grug_scale_with_muon(momentum=0.0, nesterov=False, steps=self.backend_steps,
                                                   muon_eps=self.muon_epsilon, coefficient_type=self.coefficient_type,
                                                   sparrow=True, sparrow_scope=self.muon_sparrow_scope)
                             if self.okls_post == "sparrow"
                             else okls_sparrow_post(self.muon_sparrow_scope, steps=self.backend_steps,
                                                    muon_eps=self.muon_epsilon, coefficient_type=self.coefficient_type)
                             if self.muon_sparrow else None),
                    # MuonEq pre-normalization of the gradients OKLS sees; NorMuon after the direction
                    pre_tx=okls_pre_norm(self.muon_pre_norm) if self.muon_pre_norm != "none" else None,
                    normuon_beta2=self.muon_normuon_beta2,
                )
            if self.matrix_direction == "kl_shampoo":
                from experiments.grug.fast_track.kl_shampoo import scale_with_kl_shampoo_h

                return scale_with_kl_shampoo_h(
                    learning_rate=lr, momentum=self.momentum, nesterov=self.nesterov, beta=self.kls_beta,
                    damping=self.kls_damping, freq=self.kls_freq, norm=self.kls_norm,
                )
            return scale_with_grug_muonh(
                momentum=self.momentum,
                nesterov=self.nesterov,
                steps=self.backend_steps,
                muon_eps=self.muon_epsilon,
                learning_rate=lr,
                coefficient_type=self.coefficient_type,
                pre_norm=self.muon_pre_norm,
                sparrow=self.muon_sparrow,
                sparrow_scope=self.muon_sparrow_scope,
                **direction_kw,
            )

        def muonh_at(lr):
            return optax.chain(sphere_step(lr), _match_named_update_sharding())

        def radial_at(lr, cap, sphere_lr=None, pin=""):
            # tl-d: ``sphere_lr`` (default ``lr``) is the angular step alone; the log-radius rate stays at ``lr``
            # unless ``radial_rho_path`` is ``angle`` (node pin), which puts it on the angular path.
            from experiments.grug.fast_track.radial_muonh import RHO_LR_MULT, radial_muonh

            # node bnt: the radius-rate multiplier; at 1.0 the call is exactly as before.
            rho_kw = {} if self.radial_rho_lr_mult == 1.0 else {"rho_lr_mult": RHO_LR_MULT * self.radial_rho_lr_mult}
            if pin:
                rho_kw["pin"] = pin
                if self.radial_pin_rho:
                    rho_kw["pin_rho"] = self.radial_pin_rho
            rho_lr = sphere_lr if (self.radial_rho_path == "angle" and sphere_lr is not None) else lr
            base = sphere_step(lr if sphere_lr is None else sphere_lr)
            return optax.chain(radial_muonh(base, learning_rate=rho_lr, cap=cap, **rho_kw), _match_named_update_sharding())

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

        def adam_at(lr, *, decay: bool = False):
            """Adam at ``lr``; ``decay`` adds the annealed decoupled ``gate_router_weight_decay``."""
            adam = adam_moments(self.beta1, self.beta2)
            if self.adam_align == "muonc":
                # Node aam: X0281's Adam groups, AdamW on the rank >= 2 leaves whatever ``decay`` says.
                return optax.chain(adam, _matrix_decoupled_decay(MUONC_ADAMW_DECAY), optax.scale(-lr))
            if decay and self.gate_router_weight_decay > 0.0:
                adam = _scale_by_adam_decoupled_decay(adam, self.gate_router_weight_decay, num_train_steps)
            return optax.chain(adam, optax.scale(-lr))

        def embed_at(lr):
            if self.embed_optimizer == EmbedOptimizer.ROW_ADAMH:
                return optax.chain(scale_by_row_sphere_adam(self.beta1, self.beta2, self.epsilon, lr))
            if self.embed_optimizer == EmbedOptimizer.ADAM:
                moments = optax.scale_by_adam(self.beta1, self.beta2, self.epsilon)
            else:
                moments = adam_moments(self.beta1, self.beta2)
            decay = (_fixed_decoupled_decay(self.embed_weight_decay),) if self.embed_weight_decay else ()
            return optax.chain(moments, *decay, optax.scale(-lr))

        def muonw_matrix_at(lr, decay_ratio=1.0):
            if self.muonw_uh or self.muon_step_stats:
                # node uhs2: UH's step, and/or MuonW's step with per-slice statistics in its state.
                from experiments.grug.fast_track.unnorm_hyperball import muon_matrix_step

                return optax.chain(
                    muon_matrix_step(
                        learning_rate=lr,
                        weight_decay=self.muonw_matrix_weight_decay * decay_ratio,
                        momentum=self.momentum,
                        nesterov=self.nesterov,
                        steps=self.backend_steps,
                        muon_eps=self.muon_epsilon,
                        coefficient_type=self.coefficient_type,
                        pre_norm=self.muon_pre_norm,
                        unnormalized_hyperball=self.muonw_uh,
                        step_stats=self.muon_step_stats,
                    ),
                    _match_named_update_sharding(),
                )
            return optax.chain(
                muonw_step(
                    learning_rate=lr,
                    weight_decay=self.muonw_matrix_weight_decay * decay_ratio,
                    momentum=self.momentum,
                    nesterov=self.nesterov,
                    steps=self.backend_steps,
                    muon_eps=self.muon_epsilon,
                    coefficient_type=self.coefficient_type,
                    pre_norm=self.muon_pre_norm,
                ),
                _match_named_update_sharding(),
            )

        def logit_temp_at(lr):
            """Node lgt: plain Adam on the scalar log-temperature at ``lr`` (the head's LR), no decay."""
            return optax.chain(optax.scale_by_adam(self.beta1, self.beta2, self.epsilon), optax.scale(-lr))

        def adamw_at(lr):
            return optax.adamw(
                lr,
                b1=self.beta1,
                b2=self.beta2,
                eps=self.epsilon,
                weight_decay=self.muonw_aux_weight_decay,
                mask=logical_matrix_decay_mask,
            )

        def muonw_transforms(learning_rate, adam_lr, head_lr, angle_lr):
            """MuonW/MuonC groups. ``head_lr`` / ``angle_lr`` are ``learning_rate`` itself unless tl-d's anneal rules
            are on (node lmca): then the AdamW head runs at ``head_lr`` and the Muon matrices at ``angle_lr`` (x
            ``muonw_lr_mult``), and MuonC's ratio reads the annealed matrix LR, as KMA's AnnealMuonCConfig (mcs)."""
            transforms = muonw_dict(learning_rate, adam_lr, head_lr, angle_lr)
            if self.hyb_group2 is not None:
                transforms = hyb_compose(transforms, transforms_dict(learning_rate, adam_lr, head_lr, angle_lr))
            groups = optax.multi_transform(
                {name: _named_scope_transform(f"opt_{name}", tx) for name, tx in transforms.items()}, self.create_mask
            )
            return clg_wrap(path_wrap(groups), angle_lr)

        def hyb_compose(own, other):
            """Node hyb: group 1 (``HYB_MATRIX_LABELS``) from ``own``, group 2 from ``other`` (``swap``) or from
            ``own`` (``same``); a new dict, every transform object reused as its carrier built it."""
            src = own if self.hyb_group2 == "same" else other
            own2 = {k for k in own if k not in HYB_MATRIX_LABELS}
            src2 = {k for k in src if k not in HYB_MATRIX_LABELS}
            if own2 != src2:
                raise ValueError(f"hyb: the carriers' group-2 groups differ: {sorted(own2 ^ src2)}")

            def swapped(k):
                # node hys: the head part (2h) or the fallback part (2f) of group 2 alone
                if k in HYB_MATRIX_LABELS:
                    return False
                if self.hyb_group2 == "swap_head":
                    return k in HYB_HEAD_LABELS
                if self.hyb_group2 == "swap_fallback":
                    return k not in HYB_HEAD_LABELS
                return True

            return {k: (src[k] if swapped(k) else own[k]) for k in own}  # the own carrier's group order

        def muonw_dict(learning_rate, adam_lr, head_lr, angle_lr):
            matrix_lr = angle_lr * self.muonw_lr_mult
            # node lwh: the head's AdamW LR alone scaled; at 1.0 nothing is multiplied (default MuonW unchanged).
            if self.muonw_head_lr_mult != 1.0:
                head_lr = head_lr * self.muonw_head_lr_mult
            # MuonC: lambda_t = lambda * lr_t / lr_max on the Muon matrices only (1.0: MuonW).
            ratio = angle_lr / self.learning_rate if self.muonc else 1.0
            transforms = {
                "muonh": muonw_matrix_at(matrix_lr, ratio),
                "kda_beta": muonw_matrix_at(matrix_lr * KDA_BETA_LR_MULT, ratio),
                "adamh": adamw_at(head_lr),
                "adam": adamw_at(adam_lr),
                "attn_res_query": adamw_at(adam_lr * ATTN_RES_QUERY_LR_SCALE),
                "kda_beta_adam": adamw_at(adam_lr),
                "kda_decay": adamw_at(adam_lr),
                "null_gain": adamw_at(adam_lr),
                "embed2": adamw_at(adam_lr),
                "router": adamw_at(adam_lr * self.router_lr_mult),
                "embed": adamw_at(adam_lr if self.embed_lr_mult == 1.0 else adam_lr * self.embed_lr_mult),
            }
            if self.learned_logit_temp:
                transforms["logit_temp"] = logit_temp_group(head_lr)
            return transforms

        def annealed_schedules():
            """tl-d's injected head and matrix schedules (``power_anneal_schedule`` on the MuonH schedule)."""
            return self.annealed_schedules(num_train_steps)

        def ball_at(lr):
            from experiments.grug.fast_track.law_ball import law_ball_muon

            return optax.chain(
                law_ball_muon(
                    learning_rate=lr,
                    kappa=self.law_ball_kappa,
                    momentum=self.momentum,
                    nesterov=self.nesterov,
                    steps=self.backend_steps,
                    muon_eps=self.muon_epsilon,
                    coefficient_type=self.coefficient_type,
                    pre_norm=self.muon_pre_norm,
                ),
                _match_named_update_sharding(),
            )

        def transforms_at(learning_rate, adam_lr, head_lr, angle_lr):
            """The recipe's MuonH groups. ``head_lr`` / ``angle_lr`` are ``learning_rate`` itself unless tl-d's anneal
            rules are on (then the AdamH head and the Muon matrices' angular steps take their annealed schedules)."""
            clg_angle_lr = angle_lr  # node clg: the schedule before radial_lr_mult (its peak is learning_rate)
            transforms = transforms_dict(learning_rate, adam_lr, head_lr, angle_lr)
            if self.hyb_group2 is not None:
                transforms = hyb_compose(transforms, muonw_dict(learning_rate, adam_lr, head_lr, angle_lr))
            groups = optax.multi_transform(
                {name: _named_scope_transform(f"opt_{name}", tx) for name, tx in transforms.items()}, self.create_mask
            )
            if self.angle_alloc is None:
                return clg_wrap(path_wrap(groups), clg_angle_lr)
            # node elra: the Muon matrices' angles reallocated across matrices at fixed parameter-weighted mean.
            from experiments.grug.fast_track.angle_alloc import angle_alloc

            return _named_scope_transform(
                "opt_angle_alloc",
                angle_alloc(groups, self.create_mask, self.angle_alloc, self.angle_alloc_stop_step),
            )

        def transforms_dict(learning_rate, adam_lr, head_lr, angle_lr):
            same = angle_lr is learning_rate
            if self.radial_lr_mult != 1.0:
                # node bnt: radial MuonH's matrix LR (and radius rate) alone; ``head_lr`` is bound already.
                learning_rate = learning_rate * self.radial_lr_mult
                angle_lr = learning_rate if same else angle_lr * self.radial_lr_mult
            transforms = {
                "muonh": muonh_at(angle_lr),
                "adamh": optax.chain(
                    scale_by_adamh(self.beta1, self.beta2, self.epsilon, head_lr)
                    if self.head_law_decay is None
                    else scale_by_adamh_law(self.beta1, self.beta2, self.epsilon, head_lr, self.head_law_decay)
                ),
                "adam": adam_at(adam_lr, decay=True),
                "attn_res_query": adam_at(adam_lr * ATTN_RES_QUERY_LR_SCALE),
                "kda_beta": muonh_at(angle_lr * KDA_BETA_LR_MULT),
                "kda_beta_adam": adam_at(adam_lr, decay=True),
                "kda_decay": adam_at(adam_lr),
                # The entropy head and the skip router: no decay pull. (Group names stay as the checkpoints
                # of earlier runs store them; "embed2" holds no parameter.)
                "null_gain": adam_at(adam_lr),
                "embed2": adam_at(adam_lr),
                "router": adam_at(adam_lr * self.router_lr_mult, decay=True),
                "embed": embed_at(adam_lr if self.embed_lr_mult == 1.0 else adam_lr * self.embed_lr_mult),
            }
            if self.adam_align == "muonc":
                # Node aam: X0281's AdamC group, p <- p - lr_t u - (lr_t^2 / lr_peak) lambda p.
                transforms[ADAMC_ADAM_GROUP] = optax.chain(
                    adam_moments(self.beta1, self.beta2),
                    _fixed_decoupled_decay(MUONC_ADAMC_DECAY * adam_lr / adam_peak),
                    optax.scale(-adam_lr),
                )
                if self.embed_lr_mult != 1.0:
                    # Node aae: token_embed on the same AdamC rule at embed_lr_mult x the Adam LR; the decay term
                    # (m lr_t)^2 / (m lr_peak) lambda = m lr_t^2 / lr_peak lambda.
                    transforms[ADAMC_EMBED_GROUP] = optax.chain(
                        adam_moments(self.beta1, self.beta2),
                        _fixed_decoupled_decay(MUONC_ADAMC_DECAY * adam_lr / adam_peak),
                        optax.scale(-adam_lr * self.embed_lr_mult),
                    )
            if self.radial_muonh is not None and self.radial_norm_replay:
                # node nrp: the plain sphere step at the same angular LR, then each slice's radius from the table.
                from experiments.grug.fast_track.norm_replay import norm_replay

                transforms["muonh_radial"] = optax.chain(
                    norm_replay(muonh_at(angle_lr), self.radial_norm_replay), _match_named_update_sharding()
                )
                transforms["kda_beta_radial"] = optax.chain(
                    norm_replay(muonh_at(angle_lr * KDA_BETA_LR_MULT), self.radial_norm_replay),
                    _match_named_update_sharding(),
                )
            elif self.radial_muonh is not None and self.radial_radius_frozen:
                # node psn: the learned-radius leaves on the plain sphere step at the same angular LR (radius fixed).
                transforms["muonh_radial"] = muonh_at(angle_lr)
                if self.radial_muonh == "nonsi":
                    transforms["kda_beta_radial"] = muonh_at(angle_lr * KDA_BETA_LR_MULT)
            elif self.radial_muonh is not None:
                cap = self.radial_muonh_cap if self.radial_muonh == "softcap" else 0.0
                if same:
                    transforms["muonh_radial"] = radial_at(learning_rate, cap, pin=self.radial_pin)
                else:
                    transforms["muonh_radial"] = radial_at(learning_rate, cap, angle_lr, pin=self.radial_pin)
                if self.radial_muonh == "nonsi":
                    if same:
                        transforms["kda_beta_radial"] = radial_at(learning_rate * KDA_BETA_LR_MULT, 0.0)
                    else:
                        transforms["kda_beta_radial"] = radial_at(
                            learning_rate * KDA_BETA_LR_MULT, 0.0, angle_lr * KDA_BETA_LR_MULT
                        )
            if self.ball_kappa_mult is not None:
                # node lbt: every Muon matrix on the law-cap ball (one kappa for both groups, as KMA lcb).
                transforms["muonh"] = ball_at(angle_lr * self.ball_lr_mult)
                transforms["kda_beta"] = ball_at(angle_lr * self.ball_lr_mult * KDA_BETA_LR_MULT)
            if self.learned_logit_temp:
                transforms["logit_temp"] = logit_temp_group(head_lr)
            return transforms

        # Node hyb: dispatched after every group builder (muonw_dict and transforms_dict) is defined, so a MuonC
        # carrier's hyb_group2=swap can reach the MuonH group-2 rule.
        if self.muonw:
            if not self.anneal_on:
                # lad4's MuonW / MuonC exactly as before: one schedule for head and matrices.
                def muonw_optimizer(learning_rate, adam_lr):
                    return muonw_transforms(learning_rate, adam_lr, learning_rate, learning_rate)

                return optax.inject_hyperparams(muonw_optimizer)(
                    learning_rate=learning_rate_schedule, adam_lr=adam_lr_schedule
                )

            # node lmca: MuonW / MuonC with tl-d's head and late matrix anneals as their own injected hyperparameters.
            def annealed_muonw_optimizer(learning_rate, adam_lr, head_lr, angle_lr):
                return muonw_transforms(learning_rate, adam_lr, head_lr, angle_lr)

            return optax.inject_hyperparams(annealed_muonw_optimizer)(
                learning_rate=learning_rate_schedule, adam_lr=adam_lr_schedule, **annealed_schedules()
            )

        if not self.anneal_on:
            # The recipe's MuonH (and lad's radial variants) exactly as before: one schedule for head and matrices.
            def optimizer(learning_rate, adam_lr):
                return transforms_at(learning_rate, adam_lr, learning_rate, learning_rate)

            return optax.inject_hyperparams(optimizer)(learning_rate=learning_rate_schedule, adam_lr=adam_lr_schedule)

        # tl-d: the head and matrix-angle schedules are their own injected hyperparameters (logged with the state).
        def annealed_optimizer(learning_rate, adam_lr, head_lr, angle_lr):
            return transforms_at(learning_rate, adam_lr, head_lr, angle_lr)

        return optax.inject_hyperparams(annealed_optimizer)(
            learning_rate=learning_rate_schedule, adam_lr=adam_lr_schedule, **annealed_schedules()
        )

    def __post_init__(self):
        if self.kda_beta_group not in ("kda_beta", "adam"):
            raise ValueError(f"kda_beta_group must be kda_beta or adam, got {self.kda_beta_group!r}")
        if self.embed_weight_decay and self.embed_optimizer not in (EmbedOptimizer.ADEMAMIX, EmbedOptimizer.ADAM):
            raise ValueError("embed_weight_decay needs embed_optimizer ademamix or adam")
        if self.embed_lr_mult != 1.0 and self.embed_optimizer == EmbedOptimizer.ADAM_GROUP and not self.adam_align:
            raise ValueError("embed_lr_mult needs token_embed in its own group (embed_optimizer other than adam_group)")
        if not (math.isfinite(self.embed_lr_mult) and self.embed_lr_mult > 0.0):
            raise ValueError(f"embed_lr_mult must be positive and finite, got {self.embed_lr_mult!r}")
        if self.matrix_direction not in ("muon", "kl_shampoo", "okls"):
            raise ValueError(f"matrix_direction must be muon, kl_shampoo or okls, got {self.matrix_direction!r}")
        if self.matrix_direction == "okls":
            from experiments.grug.fast_track.okls import OKLS_IMPLS, OKLS_NORMS
            from experiments.grug.fast_track.okls_kernel import MM_MODES

            if self.muonw:
                raise ValueError("matrix_direction=okls replaces MuonH's direction: no muonw")
            if self.muon_sparrow and self.okls_post != "none":
                raise ValueError(f"muon_sparrow on OKLS maps Sparrow's matrices only; okls_post={self.okls_post!r} "
                                 "maps the direction already (B3 is okls_post=sparrow)")
            if not (0.0 <= self.okls_beta1 < 1.0 and 0.0 <= self.okls_beta2 < 1.0 and self.okls_eps >= 0.0
                    and self.okls_norm in OKLS_NORMS and self.okls_impl in OKLS_IMPLS and self.okls_mm in MM_MODES
                    and self.okls_refresh_every >= 1
                    and (self.okls_impl == "kernel"
                         or (self.okls_mm == "highest" and self.okls_refresh_every == 1 and not self.okls_balance
                             and self.okls_cans_delta is None and self.okls_post in ("none", "sparrow")
                             and self.okls_cans_gemm == "fp16" and self.okls_eps_rel == 0.0
                             and self.okls_warm_ridge == 1.0))
                    and self.okls_eps_rel >= 0.0 and self.okls_warm_ridge >= 0.0
                    and (self.okls_warm_ridge > 0.0 or self.okls_eps_rel > 0.0)
                    and self.okls_cans_gemm in ("fp16", "tf32")
                    and (self.okls_cans_gemm == "fp16" or self.okls_cans_delta is not None)
                    and self.okls_post in ("none", "ns", "sparrow")
                    and not (self.okls_post in ("ns", "sparrow") and self.coefficient_type == "aol")):
                raise ValueError(f"bad OKLS settings: beta1={self.okls_beta1} beta2={self.okls_beta2} "
                                 f"eps={self.okls_eps} norm={self.okls_norm!r} impl={self.okls_impl!r} "
                                 f"mm={self.okls_mm!r} refresh_every={self.okls_refresh_every} balance={self.okls_balance} "
                                 f"cans_delta={self.okls_cans_delta} post={self.okls_post!r} eps_rel={self.okls_eps_rel}")
        if self.matrix_direction == "kl_shampoo":
            from experiments.grug.fast_track.kl_shampoo import KLS_NORMS

            if self.muonw or self.muon_pre_norm != "none":
                raise ValueError("matrix_direction=kl_shampoo replaces MuonH's direction: no muonw or muon_pre_norm")
            if not (0.0 < self.kls_beta < 1.0 and self.kls_damping >= 0.0 and self.kls_freq >= 1
                    and self.kls_norm in KLS_NORMS):
                raise ValueError(f"bad KL-Shampoo settings: beta={self.kls_beta} damping={self.kls_damping} "
                                 f"freq={self.kls_freq} norm={self.kls_norm!r}")
        if self.adam_align and self.adam_align not in ADAM_ALIGN_MODES:
            raise ValueError(f"adam_align must be empty or one of {ADAM_ALIGN_MODES}, got {self.adam_align!r}")
        if self.adam_align and (
            self.muonw
            or self.embed_optimizer != EmbedOptimizer.ADAM_GROUP
            or self.adam_lr_mult != 1.0
        ):
            raise ValueError("adam_align replaces the Adam side of the MuonH recipe: no muonw, embed_optimizer or "
                             "adam_lr_mult with it")
        if self.radial_muonh is not None and self.radial_muonh not in RADIAL_MODES:
            raise ValueError(f"radial_muonh must be None or one of {RADIAL_MODES}, got {self.radial_muonh!r}")
        if self.radial_muonh == "softcap" and not self.radial_muonh_cap > 0:
            raise ValueError("radial_muonh=softcap needs radial_muonh_cap > 0")
        if self.radial_muonh_cap and self.radial_muonh != "softcap":
            raise ValueError("radial_muonh_cap is used only with radial_muonh=softcap")
        if self.muonw and self.radial_muonh is not None:
            raise ValueError("muonw and radial_muonh are separate optimizers; set one")
        if (self.radial_lr_mult != 1.0 or self.radial_rho_lr_mult != 1.0) and self.radial_muonh is None:
            raise ValueError("radial_lr_mult / radial_rho_lr_mult are radial MuonH's step sizes; they need radial_muonh")
        if not (self.radial_lr_mult > 0 and self.radial_rho_lr_mult > 0):
            raise ValueError("radial_lr_mult and radial_rho_lr_mult must be positive")
        if self.radial_r0_mult != 1.0 and self.radial_muonh is None:
            raise ValueError("radial_r0_mult is radial MuonH's initial radius; it needs radial_muonh")
        if self.radial_pin:
            from experiments.grug.fast_track.radial_muonh import RADIAL_PIN_MODES

            if self.radial_pin not in RADIAL_PIN_MODES:
                raise ValueError(f"radial_pin must be '' or one of {RADIAL_PIN_MODES}, got {self.radial_pin!r}")
            if self.radial_muonh not in ("nonsi", "softcap") or self.radial_radius_frozen:
                raise ValueError("radial_pin pins learned log-radii; it needs radial_muonh nonsi/softcap, not frozen")
        if self.radial_pin_rho and (not self.radial_pin or not self.radial_pin_rho > 1.0):
            raise ValueError(f"radial_pin_rho bounds a pinned group: it needs radial_pin and rho > 1, got {self.radial_pin_rho}")
        if self.muon_sparrow_scope != "up_g" and not (self.muon_sparrow or self.okls_post == "sparrow"):
            raise ValueError(f"muon_sparrow_scope={self.muon_sparrow_scope!r} needs muon_sparrow")
        if self.muon_sparrow and self.matrix_direction not in ("muon", "okls"):
            raise ValueError(f"muon_sparrow replaces the Newton-Schulz direction; matrix_direction={self.matrix_direction!r}")
        if not 0.0 <= self.muon_normuon_beta2 < 1.0:
            raise ValueError(f"muon_normuon_beta2 must be in [0, 1), got {self.muon_normuon_beta2}")
        if self.orca_gamma < 0 or not 0.0 < self.orca_fraction <= 1.0:
            raise ValueError(f"orca_gamma must be >= 0 and orca_fraction in (0, 1], got {self.orca_gamma}, {self.orca_fraction}")
        directions = {"muon_pre_norm": self.muon_pre_norm != "none", "coefficient_type": self.coefficient_type != "quintic",
                      "muon_normuon_beta2": bool(self.muon_normuon_beta2), "orca_gamma": bool(self.orca_gamma)}
        if self.matrix_direction == "okls":
            # OKLS has its own paths for these (okls_pre_norm / scale_by_normuon in scale_with_okls_h); the Polar
            # Express quintics and ORCA act on Newton-Schulz / the MuonH step, which OKLS replaces
            directions["muon_pre_norm"] = directions["muon_normuon_beta2"] = False
        if self.matrix_direction != "muon" and any(directions.values()):
            on = [k for k, v in directions.items() if v]
            raise ValueError(f"{on} act on the Newton-Schulz direction / MuonH step; matrix_direction={self.matrix_direction!r}")
        if self.radial_rho_path not in ("base", "angle"):
            raise ValueError(f"radial_rho_path must be 'base' or 'angle', got {self.radial_rho_path!r}")
        if self.radial_rho_path != "base" and self.radial_muonh is None:
            raise ValueError("radial_rho_path is radial MuonH's log-radius rate; it needs radial_muonh")
        if not self.radial_r0_mult > 0:
            raise ValueError("radial_r0_mult must be positive")
        if (self.radial_r0_table or self.radial_radius_frozen) and self.radial_muonh is None:
            raise ValueError("radial_r0_table / radial_radius_frozen are radial MuonH's (node psn); they need radial_muonh")
        if self.radial_r0_table and self.radial_r0_mult != 1.0:
            raise ValueError("radial_r0_table sets every learned slice's r0; it excludes radial_r0_mult != 1")
        if self.radial_norm_replay:
            if self.radial_muonh is None:
                raise ValueError("radial_norm_replay sets radial MuonH's slice radii; it needs radial_muonh")
            if self.radial_radius_frozen or self.radial_pin or self.radial_r0_table or self.radial_r0_mult != 1.0:
                raise ValueError("radial_norm_replay sets every learned radius itself; it excludes "
                                 "radial_radius_frozen, radial_pin, radial_r0_table and radial_r0_mult != 1")
        if self.muonw_lr_mult <= 0 or self.muonw_matrix_weight_decay < 0 or self.muonw_aux_weight_decay < 0:
            raise ValueError("muonw_lr_mult must be positive and the MuonW decays non-negative")
        if self.muonc and not self.muonw:
            raise ValueError("muonc is MuonW's corrected matrix decay; it needs muonw=true")
        if (self.muonw_uh or self.muon_step_stats) and not self.muonw:
            raise ValueError("muonw_uh / muon_step_stats change MuonW's matrix step; they need muonw=true")
        if self.head_anneal_power <= 0 or self.matrix_anneal_power <= 0 or self.matrix_anneal_start < 0:
            raise ValueError("anneal powers must be positive and matrix_anneal_start non-negative")
        if self.matrix_elr_shape is not None and self.matrix_elr_shape not in ELR_ALL_SHAPES:
            raise ValueError(f"matrix_elr_shape must be None or one of {ELR_ALL_SHAPES}, got {self.matrix_elr_shape!r}")
        if self.matrix_elr_shape in ELR_TLD_SHAPES and (
            self.muonh_decay_power is None or self.head_elr_power is not None or self.matrix_anneal_start <= 0
        ):
            raise ValueError("d2z rebuilds tl-d's path: it needs muonh_decay_power, matrix_anneal_start > 0 and no "
                             "head_elr_power (the head keeps head_anneal_power on the zero-floor base)")
        if self.head_elr_shape and self.matrix_elr_shape is None:
            raise ValueError("head_elr_shape puts the head on matrix_elr_shape's path; it needs matrix_elr_shape")
        if self.head_elr_power is not None and (not self.head_elr_shape or not self.head_elr_power > 0):
            raise ValueError("head_elr_power needs head_elr_shape and must be positive")
        if self.elr_base_on and (self.matrix_elr_shape is not None or self.muonh_decay_power is None or self.muonw):
            raise ValueError("elr_warmup / elr_floor (node d5s) rebuild the recipe's MuonH power-decay ELR base: they "
                             "need muonh_decay_power, the MuonH path (no muonw) and no matrix_elr_shape")
        if self.elr_warmup is not None and not 0.0 < self.elr_warmup < 1.0:
            raise ValueError(f"elr_warmup is a fraction of the run in (0, 1), got {self.elr_warmup}")
        if self.elr_floor is not None and not 0.0 <= self.elr_floor < 1.0:
            raise ValueError(f"elr_floor is a fraction of the peak in [0, 1), got {self.elr_floor}")
        if (self.elr_hold is None) != (self.elr_hold_power is None):
            raise ValueError("elr_hold and elr_hold_power (node fh) are set together")
        if self.elr_hold is not None:
            # Node d5t's side cell: MuonC (+ tl-d) takes the same hold on its matrix LR path (angle_lr x muonw_lr_mult,
            # decay ratio angle_lr / peak as Defazio's rule); plain MuonW and the unnormalized hyperball stay refused.
            muonw_ok = not self.muonw or (self.muonc and not self.muonw_uh)
            if self.matrix_elr_shape is not None or self.elr_base_on or self.muonh_decay_power is None or not muonw_ok:
                raise ValueError("elr_hold (node fh) reshapes the recipe's MuonH power-decay angle: it needs "
                                 "muonh_decay_power, the MuonH or MuonC path, no matrix_elr_shape and no d5s knob")
            if not 0.0 < self.elr_hold < 1.0 or not self.elr_hold_power > 0.0:
                raise ValueError(f"elr_hold in (0, 1) and elr_hold_power > 0, got {self.elr_hold}, {self.elr_hold_power}")
        if self.elr_hold_floor is not None and (self.elr_hold is None or not 0.0 <= self.elr_hold_floor < 1.0):
            raise ValueError(f"elr_hold_floor (node fhq) is fh's angle floor in [0, 1); it needs elr_hold, got "
                             f"{self.elr_hold_floor}")
        if (self.elr_table is None) != (self.elr_table_seq is None):
            raise ValueError("elr_table and elr_table_seq (node elt) are set together")
        # Node air's side cell: MuonC (+ tl-d) takes the table on its matrix LR path (angle_lr x muonw_lr_mult, decay
        # ratio angle_lr / peak as Defazio's rule), as d5t's side cell takes elr_hold; plain MuonW and UH stay refused.
        table_muonw_ok = not self.muonw or (self.muonc and not self.muonw_uh)
        if self.elr_table is not None and (
            self.matrix_elr_shape is not None or self.elr_base_on or self.elr_hold is not None or not table_muonw_ok
            or self.muonh_decay_power is None
        ):  # fmt: skip
            raise ValueError("elr_table (node elt) replaces the recipe's MuonH angle path: it needs muonh_decay_power, "
                             "the MuonH or MuonC path and no matrix_elr_shape, d5s knob or elr_hold")
        if self.muonw_head_lr_mult != 1.0 and not self.muonw:
            raise ValueError("muonw_head_lr_mult is MuonW's AdamW head LR multiplier; it needs muonw=true")
        if self.muonw_head_lr_mult <= 0:
            raise ValueError("muonw_head_lr_mult must be positive")
        if (self.muonw_init_mult != 1.0 or self.muonw_init_law) and not self.muonw:
            raise ValueError("muonw_init_mult / muonw_init_law are MuonW/MuonC's starting size (node mci); need muonw")
        if not self.muonw_init_mult > 0:
            raise ValueError("muonw_init_mult must be positive")
        if self.muonw_init_law and self.muonw_init_mult != 1.0:
            raise ValueError("muonw_init_law sets every Muon slice's starting size; it excludes muonw_init_mult != 1")
        if self.muonw_init_law and not self.muonw_matrix_weight_decay > 0:
            raise ValueError("muonw_init_law needs a positive matrix decay (the law's lambda)")
        if self.head_law_decay is not None:
            if self.muonw:
                raise ValueError("head_law_decay is the AdamH head's radius law; MuonW/MuonC's head is AdamW already")
            if not self.head_law_decay > 0:
                raise ValueError("head_law_decay must be positive")
        if self.angle_alloc is not None:
            from experiments.grug.fast_track.angle_alloc import ALLOC_MODES

            if self.angle_alloc not in ALLOC_MODES:
                raise ValueError(f"angle_alloc must be None or one of {ALLOC_MODES}, got {self.angle_alloc!r}")
            if self.muonw or self.ball_kappa_mult is not None:
                raise ValueError("angle_alloc rotates sphere steps: it needs the MuonH path (no muonw, no law ball)")
        if self.elr_clg is not None:
            from experiments.grug.fast_track.elr_clg import CLG_MODES

            if self.elr_clg not in CLG_MODES:
                raise ValueError(f"elr_clg must be None or one of {CLG_MODES}, got {self.elr_clg!r}")
            if (self.elr_clg == "replay") != bool(self.elr_clg_replay):
                raise ValueError("elr_clg_replay (the source history) goes with elr_clg=replay, and that mode needs it")
            if self.angle_alloc is not None or self.ball_kappa_mult is not None or self.muonw_uh:
                raise ValueError("elr_clg wraps the MuonH sphere step or MuonC's step; not with angle_alloc, ball, UH")
        elif self.elr_clg_replay:
            raise ValueError("elr_clg_replay needs elr_clg=replay")
        if self.angle_path is not None:
            from experiments.grug.fast_track.angle_path_io import PATH_MODES

            if self.angle_path not in PATH_MODES:
                raise ValueError(f"angle_path must be None or one of {PATH_MODES}, got {self.angle_path!r}")
            if (self.angle_path == "replay") != bool(self.angle_path_source):
                raise ValueError("angle_path_source (the source history) goes with angle_path=replay, which needs it")
            if (self.angle_alloc is not None or self.elr_clg is not None or self.logit_treplay is not None
                    or self.ball_kappa_mult is not None or self.muonw_uh):  # fmt: skip
                raise ValueError("angle_path wraps the plain group transform; not with angle_alloc, elr_clg, "
                                 "logit_treplay, the law ball or UH")  # fmt: skip
            if self.angle_path == "replay" and self.muonw:
                raise ValueError("angle_path=replay rotates sphere steps: it needs the MuonH path (no muonw)")
        elif self.angle_path_source:
            raise ValueError("angle_path_source needs angle_path=replay")
        if self.logit_treplay is not None:
            from experiments.grug.fast_track.logit_treplay import TREPLAY_MODES

            if self.logit_treplay not in TREPLAY_MODES:
                raise ValueError(f"logit_treplay must be None or one of {TREPLAY_MODES}, got {self.logit_treplay!r}")
            if not self.learned_logit_temp or not self.logit_treplay_path:
                raise ValueError("logit_treplay drives the logit_log_temp leaf: it needs learned_logit_temp and a path")
            if self.angle_alloc is not None or self.muonw or self.radial_muonh is None:
                raise ValueError("logit_treplay wraps the radial-MuonH clg/group transform; not with angle_alloc or muonw")
        elif self.logit_treplay_path:
            raise ValueError("logit_treplay_path needs logit_treplay")
        if self.hyb_group2 is not None:
            if self.hyb_group2 not in HYB_MODES:
                raise ValueError(f"hyb_group2 must be None or one of {HYB_MODES}, got {self.hyb_group2!r}")
            if not self.muonw and self.radial_muonh is None:
                raise ValueError("hyb_group2 crosses MuonC (muonw) with radial MuonH: one of them must be the carrier")
            if (self.angle_alloc is not None or self.elr_clg is not None or self.logit_treplay is not None
                    or self.ball_kappa_mult is not None or self.muonw_uh or self.angle_path == "replay"):  # fmt: skip
                raise ValueError("hyb_group2 composes the plain carriers' groups; not with angle_alloc, elr_clg, "
                                 "logit_treplay, the law ball, UH or an angle-path replay")  # fmt: skip
        if self.ball_kappa_mult is not None:
            if self.muonw or self.radial_muonh is not None:
                raise ValueError("the law-cap ball replaces the MuonH matrices; it excludes muonw and radial_muonh")
            if not self.ball_kappa_mult > 0 or not self.ball_lr_mult > 0:
                raise ValueError("ball_kappa_mult and ball_lr_mult must be positive")
            if not self.ball_law_weight_decay > 0 or not self.ball_law_tau > 0:
                raise ValueError("the cap law needs a positive lambda and tau")

    RADIAL_LEARNED_LABELS = ("muonh_radial", "kda_beta_radial")

    def scale_initial_params(self, params):
        """belay-wn node bnr: the learned-radius leaves (``RADIAL_LEARNED_LABELS``) times ``radial_r0_mult``, every
        other leaf unchanged; at 1.0 ``params`` itself. Node psn: with ``radial_r0_table``, every slice of those leaves
        rescaled to its table norm instead (``psn_radius.rescale_to_table``). Node mci: with ``muonw``, the Muon-group
        leaves times ``muonw_init_mult`` or rescaled per slice to ``muonw_law_r0`` (``muonw_init_law``)."""
        if self.muonw:
            return self.scale_muonw_init(params)
        if self.radial_norm_replay:
            # node nrp: every replayed slice starts at the table's step-0 norm.
            from experiments.grug.fast_track.norm_replay import load_replay_table, norms_at
            from experiments.grug.fast_track.psn_radius import rescale_to_table

            steps, slices = load_replay_table(self.radial_norm_replay)
            return rescale_to_table(params, self.create_mask(params), norms_at(slices, steps, 0.0),
                                    self.RADIAL_LEARNED_LABELS)  # fmt: skip
        if self.radial_r0_table:
            from experiments.grug.fast_track.psn_radius import load_table, rescale_to_table

            return rescale_to_table(params, self.create_mask(params), load_table(self.radial_r0_table),
                                    self.RADIAL_LEARNED_LABELS)  # fmt: skip
        if self.radial_r0_mult == 1.0:
            return params
        mult = self.radial_r0_mult

        def scale(p, label):
            if label not in self.RADIAL_LEARNED_LABELS:
                return p
            return (p * jnp.asarray(mult, dtype=p.dtype)).astype(p.dtype)

        return jax.tree.map(scale, params, self.create_mask(params))

    MUONW_INIT_LABELS = ("muonh", "kda_beta")

    @property
    def muonw_law_kappa(self) -> float:
        """Node mci: the law ball's size at MuonW/MuonC's own constants, sqrt(tau e_max / (2 lambda)), |U|_typ units."""
        from experiments.grug.fast_track.law_ball import law_kappa_star

        return law_kappa_star(self.learning_rate * self.muonw_lr_mult, self.muonw_matrix_weight_decay, self.ball_law_tau)

    def muonw_law_r0(self, shape) -> float:
        """Node mci: one Muon slice's law size kappa |U_slice|_typ for a leaf of this shape."""
        from experiments.grug.fast_track.law_ball import muon_update_norm

        return self.muonw_law_kappa * muon_update_norm(shape)

    def scale_muonw_init(self, params):
        """Node mci: MuonW/MuonC's starting size; ``params`` itself at the defaults."""
        if self.muonw_init_mult == 1.0 and not self.muonw_init_law:
            return params
        mult, law = self.muonw_init_mult, self.muonw_init_law

        def scale(p, label):
            if label not in self.MUONW_INIT_LABELS:
                return p
            if not law:
                return (p * jnp.asarray(mult, dtype=p.dtype)).astype(p.dtype)
            axes = (0, 1) if p.ndim == 2 else tuple(range(1, p.ndim))
            x = p.astype(jnp.float32)
            norm = jnp.sqrt(jnp.sum(jnp.square(x), axis=axes, keepdims=True))
            return (x * (jnp.float32(self.muonw_law_r0(p.shape)) / norm)).astype(p.dtype)

        return jax.tree.map(scale, params, self.create_mask(params))

    def create_mask(self, params):
        mask = self._base_mask(params)
        if self.radial_muonh is None:
            return mask
        paths = leaf_key_paths(params)

        def radial(label, path):
            path_lower = (".".join(path) if isinstance(path, (list, tuple)) else str(path)).lower()
            if label == "muonh" and not RADIAL_FROZEN.search(path_lower):
                return "muonh_radial"
            if label == "kda_beta" and (self.radial_muonh == "nonsi" or self.radial_norm_replay):
                return "kda_beta_radial"
            return label

        return jax.tree.map(radial, mask, paths)

    def _base_mask(self, params):
        paths = leaf_key_paths(params)

        def mask_fn(param, path):
            path_lower = (".".join(path) if isinstance(path, (list, tuple)) else str(path)).lower()
            if "logit_log_temp" in path_lower:
                return "logit_temp"  # node lgt; only present when the model's learned_logit_temp is on
            kda_leaf = _kda_leaf(path_lower)
            if kda_leaf == _KDA_BETA_LEAF:
                return "kda_beta_adam" if self.kda_beta_group == "adam" else self.kda_beta_group
            if kda_leaf in _KDA_ADAM_LEAVES:
                return "kda_decay"
            if re.search(r"entropy_head|skip_router", path_lower):
                return "null_gain"
            # AttnRes pseudo-queries are per-layer vectors (2D once stacked, which would route to MuonH).
            if "attn_res_query" in path_lower:
                return "attn_res_query"
            # Inkling rel-pos weights; value embeddings and their mixing weights; small per-layer gates.
            if ".rel_pos." in path_lower or _ADAM_LEAVES.search(path_lower):
                return "adam"
            if self.adam_align == "muonc" and self.embed_lr_mult != 1.0 and _TOKEN_EMBED.search(path_lower):
                return ADAMC_EMBED_GROUP  # node aae
            if self.adam_align == "muonc" and (_TOKEN_EMBED.search(path_lower) or _is_router_weight(path_lower)):
                return ADAMC_ADAM_GROUP  # node aam, as X0281's muonc_anneal_adamc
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
    "power_anneal_schedule",
    "scale_with_grug_muonh",
]
