# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node elra: area-matched allocation of each step's angle ACROSS Muon matrices by their own signal fraction.

The d512 cells show that the recipe's progress path (1 - u^0.7 plus tl-d) sits at a sharp optimum of total angle,
so this keeps the total and moves only its split between matrices. A "matrix" is one MuonH sphere: a 2-D leaf, or one
layer of a stacked 3-D / 4-D leaf (``radial_muonh.sphere_axes``), exactly the slice the hyperball step normalizes.

Wraps the recipe's group transform (``optax.multi_transform`` of every group) and acts on the Muon-group leaves only
(``ALLOC_LABELS``; head and Adam groups pass through untouched). Per step t and matrix i, from the inner (unallocated)
parameter delta u_i = W'_i - W_i of the control rule (nonsi-tld: sphere step plus learned log-radius):

    e_i,t   = unit tangent direction of u_i at W_i  (u_i minus its radial part, normalized; lr- and w-free)
    rho_i,t = |EMA_b(e_i)| / EMA_b(|e_i|),          b = 0.95  (both EMAs from zero, so the bias correction cancels)
    s_i,t   = clip((rho_i - rho_0) / (1 - rho_0), 0.01, 1),   rho_0 = 0.71
    w_i,t   = clip(c_t s_i / mean_p(s), 0.25, 4)  with c_t solved (bisection) so that mean_p(w) = 1,

mean_p the parameter-count-weighted mean over all Muon matrices. rho_0 = 0.71 is the pure-noise level of the ratio
for b = 0.95 when the direction itself is an AR(1) with lag correlation 0.95 (Muon's momentum):
rho_0^2 = (1-b)/(1+b) * (1+b m)/(1-b m) = 0.5004 at b = m = 0.95.

``perm`` (permalloc, the control for "allocation by signal" vs mere heterogeneity): the same w vector randomly
permuted across matrices, with a fresh permutation every ``PERM_EVERY`` = 100 steps (fixed key, folded with the block
index, so a resumed run draws the same permutations), then the same clip-and-renormalize solve so mean_p(w) = 1.

``one``: w = 1 everywhere (test mode; the update is the inner update bitwise).

``dstep`` / ``dblock`` (proposer j12274, the Jensen test of the irreversible-noise law): w carries NO information,
only variance. Each matrix draws w_raw = 1 + DITHER_DELTA * xi, xi = +-1 with probability 1/2, independently per matrix
and per step (``dstep``) or per DITHER_BLOCK-step block (``dblock``), then the same clip-and-renormalize solve so
mean_p(w) = 1 exactly (area unchanged in every step). From update ``stop_step`` + 1 on (the tl-d anneal start), w = 1
(bitwise the control). The law dL = -a ln(area) + b mean(eta^2) predicts dL = b * DITHER_DELTA^2 * (the control's
pre-anneal mean eta^2) for both; a purely restorable (fast-mode) noise term predicts ~0 for ``dblock``.
``sigb`` / ``permb`` (proposer j12274): ``sig`` / ``perm`` with w clipped to BOUNDED_W = [0.75, 1.25] instead of
[0.25, 4]. The dither cells measured +0.0146 for +-0.5 held 256 steps but ~0 (+0.0015 +- 0.0018) for +-0.25, so a
signal allocation kept inside +-25% should keep the first-order gain a Cov(w, g) without the heterogeneity cost.
``dstep25`` / ``dblock25``: the same at +-0.25 (amplitude test: a quadratic Jensen cost is 1/4 of the +-0.5 cells').

The allocation itself rotates each matrix's step along its own great circle to w_i times its angle, keeping the
step's radius change (the learned log-radius of nonsi) exactly as the control's:

    W_i = r phat,  W'_i = W_i + u_i = r' (cos th phat + sin th e),   th = atan2(|u_t|, r + <u, phat>)
    W''_i = r' (cos(w th) phat + sin(w th) e)

so the nominal angle of matrix i is w_i x the recipe path and, with mean_p(w) = 1, the parameter-weighted mean
nominal angle (hence the total angle area) equals the control's at every step. At w_i = 1 exactly the inner update
is returned unchanged (bitwise). The rotation is written without float32 cancellation:
W'' - W = [(2 r a + a^2 + y^2) / (r' + r) - 2 r' sin^2(w th / 2)] phat + r' sin(w th) e, a = <u, phat>, y = |u_t|.

State (logging reads it, training reads only the EMAs): count, the two EMAs, the last s / rho / w per matrix, and the
running sum of w per matrix (a log hook takes window means by differencing).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

ALLOC_MODES = ("sig", "perm", "one", "dstep", "dblock", "dstep25", "dblock25", "sigb", "permb")
BOUNDED_MODES = ("sigb", "permb")
BOUNDED_W = (0.75, 1.25)
DITHER_MODES = ("dstep", "dblock", "dstep25", "dblock25")
DITHER_DELTA = 0.5
DITHER_DELTAS = {"dstep": 0.5, "dblock": 0.5, "dstep25": 0.25, "dblock25": 0.25}
DITHER_BLOCK = 256
DITHER_KEY = 12274
ALLOC_LABELS = ("muonh", "muonh_radial", "kda_beta", "kda_beta_radial")
ALLOC_BETA = 0.95
ALLOC_RHO0 = 0.71
ALLOC_S_MIN, ALLOC_S_MAX = 0.01, 1.0
ALLOC_W_MIN, ALLOC_W_MAX = 0.25, 4.0
PERM_EVERY = 100
PERM_KEY = 20261125
BISECT_ITERS = 64
_TINY = 1e-30


def rho0_noise(beta: float = ALLOC_BETA, momentum: float = 0.95) -> float:
    """The ratio's pure-noise level for an AR(1) direction with lag correlation ``momentum``."""
    return math.sqrt((1 - beta) / (1 + beta) * (1 + beta * momentum) / (1 - beta * momentum))


class AngleAllocState(NamedTuple):
    inner: object
    count: jax.Array
    ema_dir: object  # per Muon leaf: EMA of the unit tangent direction (float32, the leaf's shape); else ()
    ema_norm: object  # per Muon leaf, per slice (keepdims): EMA of |e|; else ()
    rho: object  # last rho per slice
    signal: object  # last s per slice
    weight: object  # last w per slice
    weight_sum: object  # running sum of w per slice (window means by differencing)


def sphere_axes(x) -> tuple[int, ...]:
    return (0, 1) if x.ndim == 2 else tuple(range(1, x.ndim))


def slice_sizes(shape) -> tuple[int, int]:
    """(number of slices, parameters per slice) of a Muon leaf of this shape."""
    if len(shape) == 2:
        return 1, int(shape[0]) * int(shape[1])
    return int(shape[0]), int(np.prod(shape[1:]))


def solve_weights(raw: jax.Array, pw: jax.Array, lo: float = ALLOC_W_MIN, hi: float = ALLOC_W_MAX,
                  iters: int = BISECT_ITERS) -> jax.Array:
    """w = clip(c raw / mean_p(raw), lo, hi) with c such that mean_p(w) = 1 (``pw`` sums to 1). mean_p(clip(c x)) is
    nondecreasing in c, lo at c <= lo / max(x) and hi at c >= hi / min(x); bisection in log c."""
    raw = raw.astype(jnp.float32)
    x = raw / jnp.sum(pw * raw)
    log_lo = jnp.log(lo / jnp.max(x)) - 1e-3
    log_hi = jnp.log(hi / jnp.min(x)) + 1e-3

    def mean_at(log_c):
        return jnp.sum(pw * jnp.clip(jnp.exp(log_c) * x, lo, hi))

    def body(_, bounds):
        a, b = bounds
        mid = 0.5 * (a + b)
        below = mean_at(mid) < 1.0
        return jnp.where(below, mid, a), jnp.where(below, b, mid)

    a, b = jax.lax.fori_loop(0, iters, body, (log_lo, log_hi))
    # Of the two final brackets, the one whose mean is nearer 1 (they differ by one float32 step in c).
    wa, wb = jnp.clip(jnp.exp(a) * x, lo, hi), jnp.clip(jnp.exp(b) * x, lo, hi)
    da, db = jnp.abs(jnp.sum(pw * wa) - 1.0), jnp.abs(jnp.sum(pw * wb) - 1.0)
    return jnp.where(da <= db, wa, wb)


def signal_fraction(rho, rho0: float = ALLOC_RHO0):
    return jnp.clip((rho - rho0) / (1.0 - rho0), ALLOC_S_MIN, ALLOC_S_MAX)


def tangent_parts(p, u) -> dict:
    """Per slice: |W| ``r``, the radial component ``a`` = <u, phat>, ``phat``, the unit tangent direction ``e`` of the
    step and its tangent length ``y`` (all float32; full-size intermediates pinned to ``p``'s sharding, issue #8073)."""
    from experiments.grug.fast_track.optimizer import _pin_sharding

    axes = sphere_axes(p)
    p32, u32 = p.astype(jnp.float32), u.astype(jnp.float32)
    r = jnp.sqrt(jnp.sum(jnp.square(p32), axis=axes, keepdims=True))
    a = jnp.sum(p32 * u32, axis=axes, keepdims=True) / jnp.maximum(r, _TINY)
    phat = _pin_sharding(p32 / jnp.maximum(r, _TINY), p)
    u_t = _pin_sharding(u32 - a * phat, p)
    y = jnp.sqrt(jnp.sum(jnp.square(u_t), axis=axes, keepdims=True))
    e = _pin_sharding(u_t / jnp.maximum(y, _TINY), p)
    return {"r": r, "a": a, "phat": phat, "e": e, "y": y}


def rotate_step(p, u, w, parts: dict | None = None):
    """The inner delta ``u`` at ``p`` with its angle scaled by ``w`` per slice (radius change kept); ``u`` itself where
    ``w == 1`` (bitwise). Returns (new delta, angle th of the inner step per slice)."""
    from experiments.grug.fast_track.optimizer import _pin_sharding

    q = tangent_parts(p, u) if parts is None else parts
    r, a, phat, e, y = q["r"], q["a"], q["phat"], q["e"], q["y"]
    x = r + a
    r_new = jnp.sqrt(x * x + y * y)
    theta = jnp.arctan2(y, x)
    phi = w * theta
    radial = (2.0 * r * a + a * a + y * y) / jnp.maximum(r_new + r, _TINY) - 2.0 * r_new * jnp.square(jnp.sin(0.5 * phi))
    tangent = r_new * jnp.sin(phi)
    rotated = _pin_sharding((radial * phat + tangent * e).astype(u.dtype), p)
    return jnp.where(w == 1.0, u, rotated), theta


STEP_PRESENT = 1e-6
"""A step counts in the EMAs only if its tangent length exceeds this x |W| (the lr = 0 first step leaves only the
sphere projection's float32 rounding, ~1e-7 |W|; the smallest scheduled angle, at the end of tl-d, is ~1e-4)."""


def dither_raw(count, n: int, mode: str):
    """The dither modes' raw weights for update ``count`` (1-based): 1 +- DITHER_DELTA per slice, fresh per step
    (``dstep``) or per DITHER_BLOCK-step block (``dblock``); a fixed key, so a resumed run draws the same values."""
    index = count if mode.startswith("dstep") else (count - 1) // DITHER_BLOCK
    key = jax.random.fold_in(jax.random.PRNGKey(DITHER_KEY), index)
    sign = jnp.where(jax.random.bernoulli(key, 0.5, (n,)), 1.0, -1.0)
    return (1.0 + DITHER_DELTAS[mode] * sign).astype(jnp.float32)


def angle_alloc(
    inner: optax.GradientTransformation, label_fn, mode: str, stop_step: int = 0
) -> optax.GradientTransformation:
    """``inner`` (the whole group transform) with the Muon matrices' angles reallocated (``mode`` in ALLOC_MODES).
    ``stop_step`` > 0 (dither modes only): w = 1 from update stop_step + 1 on."""
    if mode not in ALLOC_MODES:
        raise ValueError(f"angle alloc mode must be one of {ALLOC_MODES}, got {mode!r}")
    if stop_step < 0 or (stop_step and mode not in DITHER_MODES):
        raise ValueError(f"angle alloc stop_step must be 0, or > 0 with a dither mode, got {stop_step} for {mode!r}")
    beta = ALLOC_BETA

    def is_alloc(label) -> bool:
        return label in ALLOC_LABELS

    def per_slice_zeros(p):
        return jnp.zeros(jnp.sum(p, axis=sphere_axes(p), keepdims=True).shape, jnp.float32)

    def init(params):
        labels = label_fn(params)

        def full(p, lab):
            return jnp.zeros_like(p, dtype=jnp.float32) if is_alloc(lab) else jnp.zeros((), jnp.float32)

        def small(p, lab):
            return per_slice_zeros(p) if is_alloc(lab) else jnp.zeros((), jnp.float32)

        zeros = jax.tree.map(small, params, labels)
        return AngleAllocState(inner.init(params), jnp.zeros([], jnp.int32), jax.tree.map(full, params, labels),
                               zeros, zeros, zeros, zeros, zeros)  # fmt: skip

    def update(grads, state, params=None):
        from experiments.grug.fast_track.optimizer import _pin_sharding

        if params is None:
            raise ValueError("angle_alloc requires params")
        updates, inner_state = inner.update(grads, state.inner, params)
        labels = label_fn(params)
        count = optax.safe_increment(state.count)
        flat_p, treedef = jax.tree_util.tree_flatten(params)
        flat_u = treedef.flatten_up_to(updates)
        flat_l = treedef.flatten_up_to(labels)
        fields = [treedef.flatten_up_to(getattr(state, f)) for f in ("ema_dir", "ema_norm", "weight_sum")]
        idx = [i for i, lab in enumerate(flat_l) if is_alloc(lab) and flat_u[i] is not None]
        if not idx:
            return updates, state._replace(inner=inner_state, count=count)

        # Pass 1: each Muon matrix's unit step direction and its signal fraction.
        parts, ema_dir, ema_norm, rho_l, s_l, sizes = {}, {}, {}, {}, {}, []
        for i in idx:
            p = flat_p[i]
            parts[i] = q = tangent_parts(p, flat_u[i])
            has = (q["y"] > STEP_PRESENT * q["r"]).astype(jnp.float32)
            ema_dir[i] = _pin_sharding(beta * fields[0][i] + (1 - beta) * has * q["e"], p)
            ema_norm[i] = beta * fields[1][i] + (1 - beta) * has
            num = jnp.sqrt(jnp.sum(jnp.square(ema_dir[i]), axis=sphere_axes(p), keepdims=True))
            rho_l[i] = num / jnp.maximum(ema_norm[i], _TINY)
            s_l[i] = signal_fraction(rho_l[i])
            sizes.append(slice_sizes(p.shape))
        counts = np.concatenate([np.full(n, float(k)) for n, k in sizes])
        pw = jnp.asarray(counts / counts.sum(), jnp.float32)
        from experiments.grug.fast_track.law_ball import _replicated

        s_vec = jnp.concatenate([_replicated(s_l[i]).reshape(-1) for i in idx])
        if mode == "one":
            w_vec = jnp.ones_like(s_vec)
        elif mode in DITHER_MODES:
            w_vec = solve_weights(dither_raw(count, s_vec.shape[0], mode), pw)
            if stop_step:
                w_vec = jnp.where(count > stop_step, jnp.ones_like(w_vec), w_vec)
        else:
            lo, hi = BOUNDED_W if mode in BOUNDED_MODES else (ALLOC_W_MIN, ALLOC_W_MAX)
            w_vec = solve_weights(s_vec, pw, lo, hi)
            if mode in ("perm", "permb"):
                key = jax.random.fold_in(jax.random.PRNGKey(PERM_KEY), (count - 1) // PERM_EVERY)
                w_vec = solve_weights(w_vec[jax.random.permutation(key, w_vec.shape[0])], pw, lo, hi)

        # Pass 2: rotate each matrix's step to w_i times its angle.
        out_u = list(flat_u)
        new = {f: list(v) for f, v in zip(("ema_dir", "ema_norm", "weight_sum"), fields, strict=True)}
        rho_out = treedef.flatten_up_to(state.rho)
        s_out = treedef.flatten_up_to(state.signal)
        w_out = treedef.flatten_up_to(state.weight)
        start = 0
        for i, (n, _) in zip(idx, sizes, strict=True):
            p = flat_p[i]
            w = w_vec[start:start + n].reshape(s_l[i].shape)
            start += n
            out_u[i] = rotate_step(p, flat_u[i], w, parts[i])[0]
            new["ema_dir"][i], new["ema_norm"][i] = ema_dir[i], ema_norm[i]
            new["weight_sum"][i] = fields[2][i] + w
            rho_out[i], s_out[i], w_out[i] = rho_l[i], s_l[i], w
        unflat = lambda xs: jax.tree_util.tree_unflatten(treedef, xs)  # noqa: E731
        new_state = AngleAllocState(inner_state, count, unflat(new["ema_dir"]), unflat(new["ema_norm"]),
                                    unflat(rho_out), unflat(s_out), unflat(w_out), unflat(new["weight_sum"]))  # fmt: skip
        return unflat(out_u), new_state

    return optax.GradientTransformation(init, update)


def find_alloc_states(opt_state):
    leaves = jax.tree_util.tree_leaves(opt_state, is_leaf=lambda x: isinstance(x, AngleAllocState))
    return [leaf for leaf in leaves if isinstance(leaf, AngleAllocState)]


__all__ = ["ALLOC_MODES", "DITHER_MODES", "AngleAllocState", "angle_alloc", "dither_raw", "find_alloc_states",
           "rho0_noise", "rotate_step",
           "signal_fraction", "solve_weights", "tangent_parts"]
