# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Radial MuonH: the recipe's MuonH sphere step plus one learned log-radius per MuonH sphere.

Ported unchanged in its update rule from the belay-wn campaign's KMA d768 forms (softcap: commit 4bfc40cb0,
``experiments/grug/muon_mup_tpu/softcap_radial.py``; nonsi: commit f29cd7197, ``radial.py`` with
``rho_frozen_scope=scale_invariant``), so the d512 speedrun tests their transfer with no new tuning.

Per sphere (a whole 2-D matrix, or each layer of a stacked 3-D/4-D leaf, exactly the slice MuonH normalizes):

    W = exp(s) * r0 * W_hat
    W_hat: the unchanged MuonH step (Newton-Schulz direction, relative step lr, projection to the sphere)
    s:     a learned log-radius, stepped by Adam on g_s = dL/ds = <G, W>:
           a = -rho_lr * m_hat / (sqrt(v_hat) + eps),  rho_lr = RHO_LR_MULT * lr(t)  (the group's MuonH LR)

``cap = 0`` (nonsi): ds = a, no bound.
``cap = c > 0`` (softcap): outward steps get a barrier, inward steps are full size:
    ds = a * (1 - (s/c)^2)   if a moves s away from 0,   else a
so s stays inside (-c, c) and the radius in (r0 e^-c, r0 e^c).

The parameter update is (p + u) exp(ds) - p, written as u exp(ds) + p expm1(ds) (exact at ds = 0).
Matrices whose output feeds a normalization are scale invariant (Euler: <dL/dW, W> = 0), so they learn no
radius; the optimizer config routes them to plain MuonH instead (``GrugMoeMuonHConfig.radial_muonh``).

``pin`` (operator node pin, 2026-12-01): learned radii with a pinned total. The slices of a pin group take their own
Adam steps (no softcap barrier) and then one common shift c, so their summed squared norm stays at its initial value:

    sum_i r0_i^2 exp(2 s_i') = sum_i r0_i^2,   c = (log sum_i r0_i^2 exp(2 (s_i + a_i)) - log sum_i r0_i^2) / 2,
    s_i' = s_i + a_i - c

with r0_i^2 = |W_i|^2 exp(-2 s_i) read from the parameters. Each pinned radius is then at most the group's initial
total, and the common mode (all slices growing together) is removed exactly; only the shares are learned.
``writers``: one group of every slice writing the residual stream (``WRITER_LEAVES``); ``family``: one group per
stacked leaf (its layers), single-slice leaves keep the softcap; ``global``: one group of every slice.
"""

import functools
import re
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

RADIAL_PIN_MODES = ("writers", "family", "global")
WRITER_LEAVES = re.compile(r"(?:^|\.)(?:attn\.w_o|mlp\.expert_mlp\.w_down|mlp\.w_latent_up|shared\.\d+\.w_down)$")
"""Residual-stream writers of the recipe: MLA and KDA attention outputs, the latent MoE's routed experts' down
projection and its up-projection back to the model width, and the shared experts' down projections."""
WRITER_KINDS = ("attn.w_o", "expert_mlp.w_down", "w_latent_up", "shared")
"""Writer kinds a ``writers`` pin must find (a guard against a renamed parameter silently leaving the pin)."""


def leaf_name(path) -> str:
    """A dotted lower-case name for a ``tree_flatten_with_path`` key path (attribute, dict and sequence keys)."""
    parts = []
    for key in path:
        for attr in ("name", "key", "idx"):
            if hasattr(key, attr):
                parts.append(str(getattr(key, attr)))
                break
        else:
            parts.append(str(key).strip(".[]'\""))
    return ".".join(parts).lower()


def pin_groups(names: list[str], shapes: list[tuple[int, ...]], pin: str) -> list[int | None]:
    """The pin group of each leaf (None: unpinned, keeps the softcap)."""
    if pin == "global":
        return [0] * len(names)
    if pin == "writers":
        groups = [0 if WRITER_LEAVES.search(n) else None for n in names]
        found = [n for n, g in zip(names, groups, strict=True) if g is not None]
        missing = [k for k in WRITER_KINDS if not any(k in n for n in found)]
        if missing:
            raise ValueError(f"radial pin 'writers' found no {missing} leaves among {names}")
        return groups
    if pin == "family":
        return [i if len(s) > 2 and s[0] > 1 else None for i, s in enumerate(shapes)]
    raise ValueError(f"pin must be one of {RADIAL_PIN_MODES}, got {pin!r}")


PIN_BISECT_STEPS = 60
"""Bisection steps for the bounded pin's common shift (the bracket shrinks 2^-60: exact in float32)."""


def share_bounds(r0sq_idx, rho):
    """Node pinb: per-slice log-radius bounds of a bounded pin group, from the share mixture
    p_i = (1 - beta) u_i + beta q_i (u_i = r0_i^2 / sum r0^2 the initial shares, q any distribution): the floor
    p_i >= (1 - beta) u_i and ceiling p_i <= (1 - beta) u_i + beta, i.e. in log-radius
        s_lo = log(1 - beta) / 2,   s_hi_i = log(1 - beta + beta / u_i) / 2,
    with beta = (rho^2 - 1) / (L_eff - 1) clipped to [0, 1], L_eff = 1 / sum u_i^2 (the group's slice count when its
    slices start equal, continuous otherwise), so an average slice can grow to rho times its start."""
    den = sum(jnp.sum(r) for r in r0sq_idx)
    u = [r / den for r in r0sq_idx]
    l_eff = 1.0 / sum(jnp.sum(x * x) for x in u)
    beta = jnp.clip((rho * rho - 1.0) / jnp.maximum(l_eff - 1.0, 1e-6), 0.0, 1.0)
    lo = 0.5 * jnp.log(jnp.maximum(1.0 - beta, 1e-12))  # beta = 1: no floor (a very negative bound)
    hi = [0.5 * jnp.log(1.0 - beta + beta / x) for x in u]
    return lo, hi


def pinned_steps(s_list, a_list, r0sq_list, groups, rho: float = 0.0):
    """Each group's steps shifted by one common c so that sum r0^2 exp(2 s') = sum r0^2; unpinned steps unchanged.

    ``rho > 0`` (node pinb): the shifted log-radii are also clipped to ``share_bounds`` and c is the root of
    sum r0^2 exp(2 clip(s + a - c, lo, hi)) = sum r0^2 (found by bisection; the left side falls in c), i.e. the
    projection of the proposed point onto {total fixed, floor <= share <= ceiling}. The stored s is the projected
    point itself, so a slice at a bound moves off it as soon as its step points inward (no hidden logit)."""
    out = list(a_list)
    for g in sorted({x for x in groups if x is not None}):
        idx = [i for i, x in enumerate(groups) if x == g]
        den = sum(jnp.sum(r0sq_list[i]) for i in idx)
        if not rho:
            num = sum(jnp.sum(r0sq_list[i] * jnp.exp(2.0 * (s_list[i] + a_list[i]))) for i in idx)
            c = 0.5 * (jnp.log(num) - jnp.log(den))
            for i in idx:
                out[i] = a_list[i] - c
            continue
        lo, hi = share_bounds([r0sq_list[i] for i in idx], rho)
        prop = [s_list[i] + a_list[i] for i in idx]

        def total(c, prop=prop, hi=hi, lo=lo, idx=idx):
            return sum(jnp.sum(r0sq_list[i] * jnp.exp(2.0 * jnp.clip(p - c, lo, h))) for i, p, h in zip(idx, prop, hi))

        c_lo = functools.reduce(jnp.minimum, [jnp.min(p - h) for p, h in zip(prop, hi)]) - 1.0  # all at ceiling: total >= den
        c_hi = functools.reduce(jnp.maximum, [jnp.max(p) for p in prop]) - lo + 1.0  # all at the floor: total <= den

        def bisect(_, bracket, total=total, den=den):
            a, b = bracket
            mid = 0.5 * (a + b)
            above = total(mid) > den
            return jnp.where(above, mid, a), jnp.where(above, b, mid)

        a, b = jax.lax.fori_loop(0, PIN_BISECT_STEPS, bisect, (c_lo, c_hi))
        c = 0.5 * (a + b)
        for i, p, h in zip(idx, prop, hi):
            out[i] = jnp.clip(p - c, lo, h) - s_list[i]
    return out

RHO_LR_MULT = 1.0
"""Radius LR as a multiple of the MuonH LR (d768 setting)."""
RHO_BETA1 = 0.9
RHO_BETA2 = 0.99
RHO_EPS = 1e-30
"""Adam settings of the log-radius (d768 setting)."""


class RadialMuonHState(NamedTuple):
    base: object
    count: jax.Array
    mu: object
    nu: object
    s: object


def sphere_axes(x) -> tuple[int, ...]:
    """Axes of one MuonH sphere: the whole matrix, or everything but the leading layer axis of a stack."""
    return (0, 1) if x.ndim == 2 else tuple(range(1, x.ndim))


def radial_muonh(
    base: optax.GradientTransformation,
    *,
    learning_rate,
    cap: float = 0.0,
    rho_lr_mult: float = RHO_LR_MULT,
    rho_beta1: float = RHO_BETA1,
    rho_beta2: float = RHO_BETA2,
    rho_eps: float = RHO_EPS,
    rho_weight_decay: float = 0.0,
    pin: str = "",
    pin_rho: float = 0.0,
) -> optax.GradientTransformation:
    """``base`` (the recipe's ``scale_with_grug_muonh`` at ``learning_rate``) plus a learned log-radius per sphere.

    ``base`` must return the full sphere-step parameter delta (new sphere point minus the parameter)."""
    from experiments.grug.fast_track.optimizer import _match_named_sharding_to_params

    if rho_weight_decay and (cap or pin or not 0 < rho_weight_decay < float("inf")):
        raise ValueError("Log-radius AdamW requires finite positive decay, no barrier and no pin")
    if cap < 0:
        raise ValueError(f"cap must be >= 0, got {cap}")
    if pin_rho and (not pin or pin_rho <= 1.0):
        raise ValueError(f"pin_rho bounds a pin group; it needs a pin and rho > 1, got pin={pin!r} rho={pin_rho}")
    if pin and pin not in RADIAL_PIN_MODES:
        raise ValueError(f"pin must be '' or one of {RADIAL_PIN_MODES}, got {pin!r}")

    def zeros(params):
        return jax.tree.map(
            lambda p: jnp.zeros(jnp.sum(p, axis=sphere_axes(p), keepdims=True).shape, jnp.float32), params
        )

    def init(params):
        return RadialMuonHState(base.init(params), jnp.zeros([], jnp.int32), zeros(params), zeros(params), zeros(params))

    def update(grads, state, params=None):
        if params is None:
            raise ValueError("radial_muonh requires params")
        sphere_updates, base_state = base.update(grads, state.base, params)
        sphere_updates = _match_named_sharding_to_params(sphere_updates, params)
        grads = _match_named_sharding_to_params(grads, params)
        g_s = jax.tree.map(
            lambda g, p: jnp.sum(g.astype(jnp.float32) * p.astype(jnp.float32), axis=sphere_axes(p), keepdims=True),
            grads,
            params,
        )
        count = optax.safe_increment(state.count)
        mu = jax.tree.map(lambda m, g: rho_beta1 * m + (1 - rho_beta1) * g, state.mu, g_s)
        nu = jax.tree.map(lambda v, g: rho_beta2 * v + (1 - rho_beta2) * g * g, state.nu, g_s)
        c1 = 1 - rho_beta1 ** count.astype(jnp.float32)
        c2 = 1 - rho_beta2 ** count.astype(jnp.float32)
        rho_lr = rho_lr_mult * learning_rate

        def step(s, m, v, barrier=True):
            a = -rho_lr * (m / c1) / (jnp.sqrt(v / c2) + rho_eps)
            if rho_weight_decay:
                # AdamW decays the log-radius toward zero, leaving both moments untouched.
                return a - rho_lr * rho_weight_decay * s
            if not cap or not barrier:
                return a
            outward = a * s > 0
            return jnp.where(outward, a * (1.0 - jnp.square(s / cap)), a)

        if not pin:
            delta = jax.tree.map(step, state.s, mu, nu)
        else:
            flat_p, _ = jax.tree_util.tree_flatten_with_path(params)
            s_list, s_def = jax.tree.flatten(state.s)
            m_list, v_list = jax.tree.leaves(mu), jax.tree.leaves(nu)
            names = [leaf_name(path) for path, _ in flat_p]
            arrays = [p for _, p in flat_p]
            groups = pin_groups(names, [tuple(p.shape) for p in arrays], pin)
            a_list = [step(s, m, v, barrier=g is None) for s, m, v, g in zip(s_list, m_list, v_list, groups, strict=True)]
            r0sq = [
                jnp.sum(jnp.square(p.astype(jnp.float32)), axis=sphere_axes(p), keepdims=True) * jnp.exp(-2.0 * s)
                for p, s in zip(arrays, s_list, strict=True)
            ]
            delta = jax.tree.unflatten(s_def, pinned_steps(s_list, a_list, r0sq, groups, pin_rho))
        s_next = jax.tree.map(lambda s, d: s + d, state.s, delta)

        def apply(p, u, d):
            # (p + u) * exp(d) - p without float32 cancellation; exactly u at d = 0.
            return u * jnp.exp(d).astype(u.dtype) + p * jnp.expm1(d).astype(p.dtype)

        updates = jax.tree.map(apply, params, sphere_updates, delta)
        updates = _match_named_sharding_to_params(updates, params)
        return updates, RadialMuonHState(base_state, count, mu, nu, s_next)

    return optax.GradientTransformation(init, update)


__all__ = ["RADIAL_PIN_MODES", "RadialMuonHState", "leaf_name", "pin_groups", "pinned_steps", "radial_muonh", "share_bounds", "sphere_axes"]
