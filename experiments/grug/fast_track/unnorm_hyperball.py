# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node uhs2 (L143/L144, the person's 2026-11-19 19:40 request): the unnormalized hyperball (UH), and
logging-only per-slice step statistics for the MuonW/MuonC matrix step.

UH takes MuonH's hyperball step (``optimizer._scale_invariant_hyperball_updates``) without its final rescale back to
the sphere, and adds MuonW's decoupled decay in MuonC's or MuonW's form:

    W_{t+1} = W_t - eta_t |W_t|_F O_t / |O_t|_F - eta_t lambda_t W_t

O_t is the recipe's Muon direction (Nesterov momentum, Newton-Schulz, sqrt(max(1, fan_out/fan_in))), eta_t the MuonH
group LR exactly as MuonH applies it (the recipe's MuonH schedule, tl-d's late matrix anneal when on, x
``KDA_BETA_LR_MULT`` for ``kda_beta``), so the step relative to the current norm is MuonH's. lambda_t = lambda lr'_t /
lr_max (MuonC form, lr'_t the annealed matrix LR) or lambda (MuonW form). One slice is one 2-D leaf or each layer of a
stacked leaf, the hyperball's own slicing. The head and the Adam groups are MuonW/MuonC's (AdamW), set by the caller.

Norm drift per step (derived): |W_{t+1}|^2 / |W_t|^2 = (1 - d_t - eta_t c_t)^2 + eta_t^2 (1 - c_t^2), with
d_t = eta_t lambda_t and c_t = <O_hat, W_hat> (the direction's alignment with the weight), so for small steps the norm
moves by about eta^2/2 - eta c - d per step. The neutral decay at peak LR is lambda_eq = eta_peak / 2 when c = 0.

``MuonStepStats`` stores, per slice and per step (the last step at each read; logging only, never read by training):
  tangent  |t| / |W|, t the update's component orthogonal to W              (update_tangent_norm, relative)
  radial   <u, W_hat> / |W|, signed                                          (radial_update)
  growth   |W + u| / |W| - 1                                                 (norm change this step)
  angle    atan2(|t|, |W| + <u, W_hat>), the angle between W and W + u       (effective_angular_step)
  align    <O_hat, W_hat>                                                    (gradient_alignment of the direction)
  dir_rel  |direction part of u| / |W|; for UH this is eta_t by construction (the smoke checks it against MuonH's LR)
  eta      the matrix LR passed this step (scalar); decay  eta lambda_t (scalar)
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from experiments.grug.fast_track.grugmuon_stacked import _grug_scale_with_muon


class MuonStepStats(NamedTuple):
    base: object
    tangent: object
    radial: object
    growth: object
    angle: object
    align: object
    dir_rel: object
    eta: object
    decay: object


def slice_axes(x):
    return (0, 1) if x.ndim == 2 else tuple(range(1, x.ndim))


def _sq(x, axes):
    return jnp.sum(jnp.square(x.astype(jnp.float32)), axis=axes, keepdims=True)


def _dot(a, b, axes):
    return jnp.sum(a.astype(jnp.float32) * b.astype(jnp.float32), axis=axes, keepdims=True)


STAT_FIELDS = ("tangent", "radial", "growth", "angle", "align", "dir_rel")


def muon_matrix_step(
    *, learning_rate, weight_decay, momentum, nesterov, steps, muon_eps, coefficient_type, pre_norm="none",
    unnormalized_hyperball: bool = False, step_stats: bool = True,
) -> optax.GradientTransformation:
    """MuonW's matrix step ``-lr (O + wd W)`` (``unnormalized_hyperball=False``; the same expression as
    ``optimizer.muonw_step``) or UH's ``-lr |W| O/|O| - lr wd W``, with ``MuonStepStats`` when ``step_stats``."""
    from experiments.grug.fast_track.optimizer import _match_named_sharding_to_params, _pin_sharding

    direction = _grug_scale_with_muon(
        momentum=momentum, nesterov=nesterov, steps=steps, muon_eps=muon_eps, coefficient_type=coefficient_type,
        pre_norm=pre_norm,
    )

    def slice_scalar(p):
        if p is None:
            return None
        return jnp.sum(jnp.square(p.astype(jnp.float32)), axis=slice_axes(p), keepdims=True) * 0.0

    def init(params):
        base = direction.init(params)
        if not step_stats:
            return base
        zeros = {f: jax.tree.map(slice_scalar, params, is_leaf=lambda x: x is None) for f in STAT_FIELDS}
        return MuonStepStats(base=base, eta=jnp.zeros((), jnp.float32), decay=jnp.zeros((), jnp.float32), **zeros)

    def update(grads, state, params=None):
        if params is None:
            raise ValueError("muon_matrix_step requires params")
        base_state = state.base if step_stats else state
        o, base_state = direction.update(grads, base_state, params)
        o = _match_named_sharding_to_params(o, params)

        def step_of(u, p):
            if u is None:
                return None
            if not unnormalized_hyperball:
                return -learning_rate * (u + weight_decay * p)
            if p.ndim == 2:
                p_norm = jnp.sqrt(jnp.sum(jnp.square(p.astype(jnp.float32))))
                u_norm = jnp.sqrt(jnp.sum(jnp.square(u.astype(jnp.float32))))
            else:
                axes = tuple(range(1, p.ndim))
                p_norm = jnp.sqrt(jnp.sum(jnp.square(p), axis=axes, keepdims=True))
                u_norm = jnp.sqrt(jnp.sum(jnp.square(u), axis=axes, keepdims=True))
            # MuonH's hyperball step (the same expression), with no rescale back to |W|; then the decoupled decay.
            move = -learning_rate * u * p_norm / jnp.maximum(u_norm, 1e-10)
            return move - learning_rate * weight_decay * p

        none = lambda x: x is None  # noqa: E731
        updates = jax.tree.map(step_of, o, params, is_leaf=none)
        if not step_stats:
            return updates, base_state

        def stats_of(u, upd, p):
            axes = slice_axes(p)
            upd = _pin_sharding(upd, p)
            w_sq = _sq(p, axes)
            w_norm = jnp.sqrt(jnp.maximum(w_sq, 1e-30))
            o_norm = jnp.sqrt(jnp.maximum(_sq(u, axes), 1e-30))
            r = _dot(upd, p, axes) / w_norm  # <u, W_hat>
            t = _pin_sharding(upd.astype(jnp.float32) - (r / w_norm) * p.astype(jnp.float32), p)
            t_norm = jnp.sqrt(_sq(t, axes))
            dir_part = _pin_sharding(upd.astype(jnp.float32) + (learning_rate * weight_decay) * p.astype(jnp.float32), p)
            return {
                "tangent": t_norm / w_norm,
                "radial": r / w_norm,
                "growth": jnp.sqrt(jnp.square(1.0 + r / w_norm) + jnp.square(t_norm / w_norm)) - 1.0,
                "angle": jnp.arctan2(t_norm, w_norm + r),
                "align": _dot(u, p, axes) / (o_norm * w_norm),
                "dir_rel": jnp.sqrt(_sq(dir_part, axes)) / w_norm,
            }

        p_leaves, treedef = jax.tree_util.tree_flatten(params, is_leaf=none)
        o_leaves, u_leaves = treedef.flatten_up_to(o), treedef.flatten_up_to(updates)
        old = {name: treedef.flatten_up_to(getattr(state, name)) for name in STAT_FIELDS}
        new = {name: [] for name in STAT_FIELDS}
        for i, (u, upd, p) in enumerate(zip(o_leaves, u_leaves, p_leaves, strict=True)):
            row = None if u is None or p is None else stats_of(u, upd, p)
            for name in STAT_FIELDS:
                new[name].append(old[name][i] if row is None else row[name])
        fields = {name: treedef.unflatten(new[name]) for name in STAT_FIELDS}
        eta = jnp.asarray(learning_rate, jnp.float32)
        new_state = MuonStepStats(base=base_state, eta=eta, decay=eta * jnp.asarray(weight_decay, jnp.float32), **fields)
        return updates, new_state

    return optax.GradientTransformation(init, update)


def find_step_stats(opt_state):
    leaves = jax.tree_util.tree_leaves(opt_state, is_leaf=lambda x: isinstance(x, MuonStepStats))
    return [leaf for leaf in leaves if isinstance(leaf, MuonStepStats)]


__all__ = ["MuonStepStats", "STAT_FIELDS", "find_step_stats", "muon_matrix_step", "slice_axes"]
