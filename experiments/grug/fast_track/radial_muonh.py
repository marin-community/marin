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
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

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
) -> optax.GradientTransformation:
    """``base`` (the recipe's ``scale_with_grug_muonh`` at ``learning_rate``) plus a learned log-radius per sphere.

    ``base`` must return the full sphere-step parameter delta (new sphere point minus the parameter)."""
    from experiments.grug.fast_track.optimizer import _match_named_sharding_to_params

    if cap < 0:
        raise ValueError(f"cap must be >= 0, got {cap}")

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

        def step(s, m, v):
            a = -rho_lr * (m / c1) / (jnp.sqrt(v / c2) + rho_eps)
            if not cap:
                return a
            outward = a * s > 0
            return jnp.where(outward, a * (1.0 - jnp.square(s / cap)), a)

        delta = jax.tree.map(step, state.s, mu, nu)
        s_next = jax.tree.map(lambda s, d: s + d, state.s, delta)

        def apply(p, u, d):
            # (p + u) * exp(d) - p without float32 cancellation; exactly u at d = 0.
            return u * jnp.exp(d).astype(u.dtype) + p * jnp.expm1(d).astype(p.dtype)

        updates = jax.tree.map(apply, params, sphere_updates, delta)
        updates = _match_named_sharding_to_params(updates, params)
        return updates, RadialMuonHState(base_state, count, mu, nu, s_next)

    return optax.GradientTransformation(init, update)


__all__ = ["RadialMuonHState", "radial_muonh", "sphere_axes"]
