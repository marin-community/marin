# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Operator node kls (2026-12-06): online KL-Shampoo directions on the MuonH sphere step.

KL-Shampoo (Lin et al., arXiv 2509.03378, "practical KL-Shampoo", Fig. box:pkl-shampoo) replaces MuonH's
Newton-Schulz direction; the sphere step, the learned radius / pin and the AIR angle schedule are unchanged. Per
matrix G in R^{d_a x d_b} (every 2D slice of a 2D/3D/4D MuonH leaf), with Kronecker factors S_a, S_b, their eigenbases
Q_a, Q_b and eigenvalues lambda_a, lambda_b:

    Delta_a = G Q_b diag(lambda_b^-1) Q_b^T G^T / d_b,     Delta_b = G^T Q_a diag(lambda_a^-1) Q_a^T G / d_a
    S_k     <- beta S_k + (1 - beta) Delta_k                                     (KL covariance EMA)
    lambda_a <- beta lambda_a + (1 - beta) mean_cols((Q_a^T G Q_b diag(lambda_b^-1/2))^2)   (EMA eigenvalues
    lambda_b <- beta lambda_b + (1 - beta) mean_rows((diag(lambda_a^-1/2) Q_a^T G Q_b)^2)    in the old basis)
    Q_k     <- qr(S_k Q_k)                     every ``freq`` updates (freq=1: the basis is tracked online)
    D       = Q_a diag(lambda_a^-1/2) Q_a^T  U  Q_b diag(lambda_b^-1/2) Q_b^T

``U`` is the recipe's (Nesterov) momentum of G, as Muon's; ``beta`` is the weight on the old statistics (the paper's
``1 - beta_2``). Every ``lambda^-1/2`` uses ``lambda + damping * mean(lambda)`` (relative damping: invariant to the
scale of the gradients and to the free split of the Kronecker product between the two factors). At the first update
the state starts from G itself: Q_k = eigh(G G^T / d_b), eigh(G^T G / d_a), and both factors are divided by the
gradient's RMS so that lambda_a (x) lambda_b matches its scale.

``norm="matrix"`` rescales each matrix's D to Muon's Frobenius norm sqrt(min(d_a, d_b)) * sqrt(max(1, d_b / d_a)),
so the step allocation across the matrices of one sphere (the experts of a layer) is MuonH's and KL-Shampoo changes
only the direction within each matrix; ``"sphere"`` leaves KL-Shampoo's own magnitudes (the sphere step normalizes
the whole sphere). A one-matrix sphere is unaffected either way.

State is float32. 4D expert leaves keep their state sharded over the ``expert`` mesh axis and run in a shard_map; the
other leaves are small and run replicated.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import shard_map
from jax.sharding import PartitionSpec, reshard

KLS_NORMS = ("matrix", "sphere")
_HI = jax.lax.Precision.HIGHEST


class KLFactors(NamedTuple):
    momentum: jax.Array
    s_a: jax.Array
    s_b: jax.Array
    q_a: jax.Array
    q_b: jax.Array
    lam_a: jax.Array
    lam_b: jax.Array


class KLShampooState(NamedTuple):
    count: jax.Array
    factors: object  # a tree of KLFactors, one per MuonH leaf


def _t(x):
    return jnp.swapaxes(x, -1, -2)


def _mm(a, b):
    return jnp.matmul(a, b, precision=_HI)


def _inv_sqrt(lam, damping: float):
    eff = lam + damping * jnp.mean(lam, axis=-1, keepdims=True)
    return jax.lax.rsqrt(jnp.maximum(eff, 1e-30))


def _eigh_desc(s):
    s = 0.5 * (s + _t(s))
    w, v = jnp.linalg.eigh(s)
    return jnp.flip(w, axis=-1), jnp.flip(v, axis=-1)


def _first(g):
    """State from the first gradient (batched over leading axes)."""
    d_a, d_b = g.shape[-2:]
    rms = jnp.sqrt(jnp.maximum(jnp.mean(jnp.square(g), axis=(-2, -1), keepdims=True), 1e-30))
    s_a = _mm(g, _t(g)) / (d_b * rms)
    s_b = _mm(_t(g), g) / (d_a * rms)
    lam_a, q_a = _eigh_desc(s_a)
    lam_b, q_b = _eigh_desc(s_b)
    return s_a, s_b, q_a, q_b, jnp.maximum(lam_a, 0.0), jnp.maximum(lam_b, 0.0)


def _step(g, s_a, s_b, q_a, q_b, lam_a, lam_b, *, beta: float, damping: float, refresh):
    """One KL-Shampoo statistics update (batched over leading axes); returns the new state."""
    d_a, d_b = g.shape[-2:]
    inv_a, inv_b = _inv_sqrt(lam_a, damping), _inv_sqrt(lam_b, damping)
    w_b = _mm(g, q_b) * inv_b[..., None, :]  # G Q_b diag(lam_b^-1/2)
    w_a = inv_a[..., :, None] * _mm(_t(q_a), g)  # diag(lam_a^-1/2) Q_a^T G
    s_a = beta * s_a + (1.0 - beta) * _mm(w_b, _t(w_b)) / d_b
    s_b = beta * s_b + (1.0 - beta) * _mm(_t(w_a), w_a) / d_a
    s_a, s_b = 0.5 * (s_a + _t(s_a)), 0.5 * (s_b + _t(s_b))
    proj = _mm(_mm(_t(q_a), g), q_b)
    lam_a = beta * lam_a + (1.0 - beta) * jnp.mean(jnp.square(proj * inv_b[..., None, :]), axis=-1)
    lam_b = beta * lam_b + (1.0 - beta) * jnp.mean(jnp.square(proj * inv_a[..., :, None]), axis=-2)

    def qr(s, q):
        return jnp.linalg.qr(_mm(s, q))[0]

    q_a, q_b = jax.lax.cond(refresh, lambda: (qr(s_a, q_a), qr(s_b, q_b)), lambda: (q_a, q_b))
    return s_a, s_b, q_a, q_b, lam_a, lam_b


def _direction(u, q_a, q_b, lam_a, lam_b, *, damping: float, norm: str):
    inv_a, inv_b = _inv_sqrt(lam_a, damping), _inv_sqrt(lam_b, damping)
    x = _mm(_mm(_t(q_a), u), q_b) * inv_a[..., :, None] * inv_b[..., None, :]
    d = _mm(_mm(q_a, x), _t(q_b))
    if norm == "matrix":
        d_a, d_b = u.shape[-2:]
        target = math.sqrt(min(d_a, d_b)) * math.sqrt(max(1.0, d_b / d_a))
        fro = jnp.sqrt(jnp.sum(jnp.square(d), axis=(-2, -1), keepdims=True))
        d = d * (target / jnp.maximum(fro, 1e-30))
    return d


def _local(count, g, u, f: KLFactors, *, beta: float, damping: float, freq: int, norm: str):
    """New factors and the direction of one leaf's matrices (all float32, batched over leading axes)."""
    g = g.astype(jnp.float32)

    def first():
        return _first(g)

    def later():
        return _step(g, f.s_a, f.s_b, f.q_a, f.q_b, f.lam_a, f.lam_b, beta=beta, damping=damping,
                     refresh=(count % freq) == 0)

    s_a, s_b, q_a, q_b, lam_a, lam_b = jax.lax.cond(count == 1, first, later)
    d = _direction(u.astype(jnp.float32), q_a, q_b, lam_a, lam_b, damping=damping, norm=norm)
    return d, (s_a, s_b, q_a, q_b, lam_a, lam_b)


def _expert_sharded(x, mesh) -> bool:
    if mesh is None or mesh.empty or "expert" not in mesh.shape or x.ndim != 4:
        return False
    return x.shape[1] % int(mesh.shape["expert"]) == 0


def _specs(ndim: int, expert: bool):
    """(matrix spec, factor spec, eigenvalue spec) of a leaf with ``ndim`` dims."""
    if expert:
        return (PartitionSpec(None, "expert", None, None), PartitionSpec(None, "expert", None, None),
                PartitionSpec(None, "expert", None))
    return (PartitionSpec(*([None] * ndim)), PartitionSpec(*([None] * ndim)), PartitionSpec(*([None] * (ndim - 1))))


def _put(x, spec, mesh):
    return x if mesh is None or mesh.empty else reshard(x, spec)


def scale_with_kl_shampoo(
    *, momentum: float, nesterov: bool, beta: float, damping: float, freq: int, norm: str
) -> optax.GradientTransformation:
    """KL-Shampoo directions of every 2D/3D/4D leaf (the MuonH matrix groups); see the module docstring."""
    if not 0.0 < beta < 1.0:
        raise ValueError(f"beta must be in (0, 1), got {beta}")
    if damping < 0.0 or freq < 1 or norm not in KLS_NORMS:
        raise ValueError(f"bad KL-Shampoo settings: damping={damping} freq={freq} norm={norm!r}")

    def init(params):
        mesh = jax.sharding.get_abstract_mesh()

        def one(p):
            if not hasattr(p, "ndim") or p.ndim not in (2, 3, 4):
                raise ValueError(f"KL-Shampoo needs 2D/3D/4D matrix leaves, got shape {getattr(p, 'shape', None)}")
            *batch, d_a, d_b = p.shape
            spec, fspec, lspec = _specs(p.ndim, _expert_sharded(p, mesh))
            z = lambda shape, s: _put(jnp.zeros(shape, jnp.float32), s, mesh)  # noqa: E731
            eye = lambda d: _put(jnp.broadcast_to(jnp.eye(d, dtype=jnp.float32), (*batch, d, d)), fspec, mesh)  # noqa: E731
            return KLFactors(
                momentum=jnp.zeros_like(p),
                s_a=z((*batch, d_a, d_a), fspec), s_b=z((*batch, d_b, d_b), fspec),
                q_a=eye(d_a), q_b=eye(d_b),
                lam_a=z((*batch, d_a), lspec), lam_b=z((*batch, d_b), lspec),
            )

        return KLShampooState(jnp.zeros([], jnp.int32), jax.tree.map(one, params))

    def update(updates, state, params=None):
        mesh = jax.sharding.get_abstract_mesh()
        count = optax.safe_increment(state.count)
        flat_g, treedef = jax.tree_util.tree_flatten(updates)
        flat_f = treedef.flatten_up_to(state.factors)
        dirs, new_f = [], []
        for g, f in zip(flat_g, flat_f, strict=True):
            buf = momentum * f.momentum + g
            u = momentum * buf + g if nesterov else buf
            expert = _expert_sharded(g, mesh)
            spec, fspec, lspec = _specs(g.ndim, expert)
            fn = lambda c, gg, uu, ff: _local(c, gg, uu, ff, beta=beta, damping=damping, freq=freq, norm=norm)  # noqa: E731
            ins = (_put(g, spec, mesh), _put(u, spec, mesh),
                   KLFactors(None, *(_put(x, s, mesh) for x, s in zip(f[1:], (fspec, fspec, fspec, fspec, lspec, lspec)))))
            if expert:
                fspecs = KLFactors(None, fspec, fspec, fspec, fspec, lspec, lspec)
                run = shard_map(
                    fn, mesh=mesh, in_specs=(PartitionSpec(), spec, spec, fspecs),
                    out_specs=(spec, (fspec, fspec, fspec, fspec, lspec, lspec)), check_vma=False,
                )
                d, st = run(count, *ins)
            else:
                d, st = fn(count, *ins)
            target = getattr(jax.typeof(g), "sharding", None)
            d = d.astype(g.dtype)
            if target is not None and not mesh.empty:
                d = reshard(d, target.spec)
            dirs.append(d)
            new_f.append(KLFactors(buf, *st))
        return treedef.unflatten(dirs), KLShampooState(count, treedef.unflatten(new_f))

    return optax.GradientTransformation(init, update)


def scale_with_kl_shampoo_h(*, learning_rate, **kw) -> optax.GradientTransformation:
    """KL-Shampoo direction + the MuonH Frobenius-sphere step (``_scale_invariant_hyperball_updates``)."""
    from experiments.grug.fast_track.optimizer import _scale_invariant_hyperball_updates

    inner = scale_with_kl_shampoo(**kw)

    def update(updates, state, params=None):
        if params is None:
            raise ValueError("scale_with_kl_shampoo_h requires params for norm-preserving updates")
        directions, state = inner.update(updates, state, params)
        return _scale_invariant_hyperball_updates(params, directions, learning_rate), state

    return optax.GradientTransformation(inner.init, update)


__all__ = ["KLS_NORMS", "KLFactors", "KLShampooState", "scale_with_kl_shampoo", "scale_with_kl_shampoo_h"]
