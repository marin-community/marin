# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
#
# Local copy of AdamH for iteration without modifying Levanter.
# Adapted from levanter.optim.adamh.

from typing import Any, NamedTuple

import chex
import jax
import jax.numpy as jnp
import optax
from optax import tree_utils as otu


def _pin_sharding(x, ref):
    """Pin ``x`` to ``ref``'s named sharding so a following norm reduces correctly.

    The hyperball projection divides by ``norm(new_p)``; when ``new_p`` (a computed intermediate) is left
    with an SPMD-inferred sharding, the sharded reduction can over-count and collapse the whole tensor
    (issue #8073). Resharding to the parameter's own sharding is a same-layout no-op at runtime.
    """
    sharding = getattr(ref, "sharding", None)
    if sharding is None:
        sharding = getattr(jax.typeof(ref), "sharding", None)
    if isinstance(sharding, jax.sharding.NamedSharding):
        return jax.sharding.reshard(x, sharding)
    return x


class ScaleByAdamHState(NamedTuple):
    count: chex.Array
    mu: optax.Updates
    nu: optax.Updates


def scale_by_adamh(
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    learning_rate: float = 0.02,
    mu_dtype: Any | None = None,
) -> optax.GradientTransformation:
    """AdamH: the Adam direction taken as a hyperball step (fixed Frobenius norm per matrix)."""
    mu_dtype = jax.dtypes.canonicalize_dtype(mu_dtype)

    def init_fn(params):
        mu = otu.tree_zeros_like(params, dtype=mu_dtype)
        nu = otu.tree_zeros_like(params)
        return ScaleByAdamHState(count=jnp.zeros([], jnp.int32), mu=mu, nu=nu)

    def update_fn(updates, state, params):
        mu = otu.tree_update_moment(updates, state.mu, b1, 1)
        nu = otu.tree_update_moment_per_elem_norm(updates, state.nu, b2, 2)
        count_inc = optax.safe_increment(state.count)
        mu_hat = otu.tree_bias_correction(mu, b1, count_inc)
        nu_hat = otu.tree_bias_correction(nu, b2, count_inc)

        adam_updates = jax.tree.map(
            lambda m, v: None if m is None else m / (jnp.sqrt(v) + eps),
            mu_hat,
            nu_hat,
            is_leaf=lambda x: x is None,
        )
        mu = otu.tree_cast(mu, mu_dtype)

        def _norm(x):
            # jnp.linalg.norm over a sharded matrix mis-lowers under SPMD and over-counts (issue #8073);
            # sum-of-squares in float32 reduces correctly.
            return jnp.sqrt(jnp.sum(jnp.square(x.astype(jnp.float32))))

        def _scale_invariant_2d(p, u):
            """Core update for a 2-D (matrix) parameter."""
            p_norm = _norm(p)
            u_norm = _norm(u)
            new_p = p - u * (learning_rate * p_norm / jnp.maximum(u_norm, 1e-10))
            new_p = _pin_sharding(new_p, p)
            return new_p / jnp.maximum(_norm(new_p), 1e-10) * p_norm - p

        def scale_invariant_update(p, u):
            if p is None:
                return None
            if p.ndim <= 2:
                return _scale_invariant_2d(p, u)
            # For higher-rank tensors, vmap the 2-D logic over the leading axis.
            return jax.vmap(_scale_invariant_2d)(p, u)

        adamh_updates = jax.tree_util.tree_map(scale_invariant_update, params, adam_updates, is_leaf=lambda x: x is None)
        return adamh_updates, ScaleByAdamHState(count=count_inc, mu=mu, nu=nu)

    return optax.GradientTransformation(init_fn, update_fn)


class ScaleByAdamHLawState(NamedTuple):
    count: chex.Array
    mu: optax.Updates
    nu: optax.Updates
    rho: chex.Array
    """(r_t / r0)^2, shared by every leaf of the group; 1 at init."""
    r0: optax.Updates
    """Per leaf: its Frobenius norm at init (float32 scalar)."""
    inv_sigma2: optax.Updates
    """Per leaf: 1 / sigma0^2 = numel / r0^2, sigma0 the leaf's init RMS."""


def law_rho_step(rho, eta, decay, inv_sigma2):
    """One step of the AdamW norm law in units of the init norm: rho' = (1 - decay eta)^2 rho + eta^2 / sigma0^2."""
    return jnp.square(1.0 - decay * eta) * rho + jnp.square(eta) * inv_sigma2


def scale_by_adamh_law(
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    learning_rate: float = 0.02,
    decay: float = 0.05,
    mu_dtype: Any | None = None,
) -> optax.GradientTransformation:
    """belay-wn node lgd (t0096): the law head. AdamH's direction step (the same relative step ``learning_rate`` on the
    sphere), but the sphere's radius is not held at its init: it follows r_t = r0 sqrt(rho_t),
    rho_{t+1} = (1 - decay eta_t)^2 rho_t + eta_t^2 / sigma0^2, rho_0 = 1, the closed-form norm path of an AdamW head
    with decoupled decay ``decay`` at LR eta_t = ``learning_rate`` (|u|^2 ~ numel for a noise-dominated Adam step).
    sigma0 = r0 / sqrt(numel) is the leaf's own init RMS. The parameter stays exactly on the sphere of radius r_t
    (norm-constrained); nothing about r_t depends on the gradient. rho is one scalar for the group (every leaf of the
    head shares eta and decay; inv_sigma2 is per leaf, so rho is integrated with the first leaf's sigma0 only if they
    differ -- the speedrun head is one leaf). Only 2-D leaves."""
    mu_dtype = jax.dtypes.canonicalize_dtype(mu_dtype)

    def _norm(x):
        return jnp.sqrt(jnp.sum(jnp.square(x.astype(jnp.float32))))

    def init_fn(params):
        mu = otu.tree_zeros_like(params, dtype=mu_dtype)
        nu = otu.tree_zeros_like(params)

        def leaf_r0(p):
            if p is None:
                return None
            if p.ndim > 2:
                raise ValueError(f"the law head supports 2-D leaves only, got shape {p.shape}")
            return _norm(p)

        r0 = jax.tree.map(leaf_r0, params, is_leaf=lambda x: x is None)
        inv_sigma2 = jax.tree.map(
            lambda p, r: None if p is None else jnp.float32(p.size) / jnp.square(r),
            params,
            r0,
            is_leaf=lambda x: x is None,
        )
        return ScaleByAdamHLawState(
            count=jnp.zeros([], jnp.int32), mu=mu, nu=nu, rho=jnp.ones([], jnp.float32), r0=r0, inv_sigma2=inv_sigma2
        )

    def update_fn(updates, state, params):
        mu = otu.tree_update_moment(updates, state.mu, b1, 1)
        nu = otu.tree_update_moment_per_elem_norm(updates, state.nu, b2, 2)
        count_inc = optax.safe_increment(state.count)
        mu_hat = otu.tree_bias_correction(mu, b1, count_inc)
        nu_hat = otu.tree_bias_correction(nu, b2, count_inc)
        adam_updates = jax.tree.map(
            lambda m, v: None if m is None else m / (jnp.sqrt(v) + eps),
            mu_hat,
            nu_hat,
            is_leaf=lambda x: x is None,
        )
        mu = otu.tree_cast(mu, mu_dtype)
        eta = jnp.asarray(learning_rate, jnp.float32)
        inv_s2 = [x for x in jax.tree.leaves(state.inv_sigma2) if x is not None]
        rho_new = law_rho_step(state.rho, eta, decay, inv_s2[0]) if inv_s2 else state.rho

        def leaf_update(p, u, r0):
            if p is None:
                return None
            p_norm = _norm(p)
            new_p = p - u * (learning_rate * p_norm / jnp.maximum(_norm(u), 1e-10))
            new_p = _pin_sharding(new_p, p)
            target = r0 * jnp.sqrt(rho_new)
            return (new_p / jnp.maximum(_norm(new_p), 1e-10) * target).astype(p.dtype) - p

        out = jax.tree_util.tree_map(leaf_update, params, adam_updates, state.r0, is_leaf=lambda x: x is None)
        return out, ScaleByAdamHLawState(count=count_inc, mu=mu, nu=nu, rho=rho_new, r0=state.r0,
                                         inv_sigma2=state.inv_sigma2)  # fmt: skip

    return optax.GradientTransformation(init_fn, update_fn)


__all__ = ["ScaleByAdamHLawState", "ScaleByAdamHState", "law_rho_step", "scale_by_adamh", "scale_by_adamh_law"]
