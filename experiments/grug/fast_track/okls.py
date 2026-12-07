# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Operator node okls (2026-12-06): Online KL-Shampoo (Tilde Research, github.com/tilde-research/online-kl-shampoo-release)
as the direction of the MuonH sphere step.

A JAX port of ``okls/okls_step.py`` and ``okls/scaled_cans_coupled_ns.py``. Per matrix G in R^{m x n} (every 2D slice
of a 2D/3D/4D MuonH leaf), with factors S_a, S_b and inverse roots P_a = S_a^-1/2, P_b = S_b^-1/2:

    step 0:  S_a = sqrt(m / (n |G|^2)) G G^T + (|S_a|_F / sqrt(m) + eps) I   (likewise S_b), P = S^-1/2
    every step:
        momentum <- beta1 momentum + (1 - beta1) G;     N = (1 - beta1) G + beta1 momentum   (Nesterov)
        S_a <- beta2 S_a + (1 - beta2)/n (G P_b)(G P_b)^T + eps I
        S_b <- beta2 S_b + (1 - beta2)/m (P_a G)^T (P_a G) + eps I                  (previous P: the KL rule)
        P_a, P_b <- S_a^-1/2, S_b^-1/2        (fresh: 10-step scaled CANS coupled Newton-Schulz, fp16 x fp16 -> fp32)
        D = P_a N P_b

OKLS's own step ``-lr c_momentum s_shape D`` and AdamC decay are replaced by the recipe's sphere step (radius /
pin / AIR unchanged): a constant factor does not change a sphere step, so ``norm="sphere"`` is OKLS's direction with
its relative magnitudes across the matrices of one sphere (the experts of a layer); ``norm="matrix"`` rescales each
matrix to Muon's Frobenius norm (MuonH's allocation within a sphere). State is float32; 4D expert leaves run in a
shard_map over the ``expert`` axis (``kl_shampoo._expert_sharded``).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import shard_map
from jax.sharding import PartitionSpec, reshard

from experiments.grug.fast_track.kl_shampoo import _expert_sharded, _put, _specs

OKLS_NORMS = ("sphere", "matrix")

# The CANS root lives in the self-contained kernel package (one copy); these names keep the port's API.
from experiments.grug.fast_track.okls_kernel.cans import (  # noqa: E402
    _add_diag,
    _estimate_max_eigenvalue,
    _mm,
    _t,
)
from experiments.grug.fast_track.okls_kernel.cans import cans_inv_sqrt as scaled_cans_coupled_ns  # noqa: E402
from experiments.grug.fast_track.okls_kernel.cans import exact_inv_sqrt as _exact_inv_sqrt  # noqa: E402

OKLS_IMPLS = ("release", "kernel")


class OKLSFactors(NamedTuple):
    momentum: jax.Array
    s_a: jax.Array
    s_b: jax.Array
    p_a: jax.Array
    p_b: jax.Array


class OKLSState(NamedTuple):
    count: jax.Array
    factors: object


def _warm_start(g, eps: float, root):
    m, n = g.shape[-2:]
    frob_sq = jnp.sum(jnp.square(g), axis=(-2, -1))[..., None, None]
    out = []
    for gram, d, other in ((_mm(g, _t(g)), m, n), (_mm(_t(g), g), n, m)):
        s = jnp.sqrt(d / (other * frob_sq + eps)) * gram
        s = 0.5 * (s + _t(s))
        k = jnp.sqrt(jnp.sum(jnp.square(s), axis=(-2, -1))) / math.sqrt(d)
        out.append(_add_diag(s, k + eps))
    s_a, s_b = out
    return s_a, s_b, root(s_a), root(s_b)


def _local(count, g, f: OKLSFactors, *, beta1: float, beta2: float, eps: float, norm: str, root):
    """One OKLS update of a batch of matrices. Each matrix warm-starts on its first nonzero gradient (the release
    warm-starts at step 0 unconditionally: a zero first gradient leaves S = eps*I, the next KL update is then rank
    deficient at the scale of P ~ eps^-1/2, numerically indefinite in fp32, and the CANS root is non-finite). Until
    then its factors stay zero and its direction is 0."""
    del count
    g = g.astype(jnp.float32)
    m, n = g.shape[-2:]
    frob_sq = jnp.sum(jnp.square(g), axis=(-2, -1))[..., None, None]
    unset = (jnp.sum(jnp.square(f.s_a), axis=(-2, -1)) == 0)[..., None, None]
    start = unset & (frob_sq > 0)

    def warm():
        fresh = _warm_start(g, eps, root)
        return tuple(jnp.where(start, a, b) for a, b in zip(fresh, (f.s_a, f.s_b, f.p_a, f.p_b), strict=True))

    with jax.named_scope("okls_warm"):
        s_a, s_b, p_a, p_b = jax.lax.cond(jnp.any(start), warm, lambda: (f.s_a, f.s_b, f.p_a, f.p_b))
    mom = beta1 * f.momentum.astype(jnp.float32) + (1.0 - beta1) * g
    nest = (1.0 - beta1) * g + beta1 * mom
    with jax.named_scope("okls_ema"):
        gpb, pag = _mm(g, p_b), _mm(p_a, g)
        s_a = beta2 * s_a + (1.0 - beta2) / n * _mm(gpb, _t(gpb))
        s_a = _add_diag(0.5 * (s_a + _t(s_a)), eps)
        s_b = beta2 * s_b + (1.0 - beta2) / m * _mm(_t(pag), pag)
        s_b = _add_diag(0.5 * (s_b + _t(s_b)), eps)
    with jax.named_scope("okls_root"):
        p_a, p_b = root(s_a), root(s_b)
    with jax.named_scope("okls_dir"):
        d = _mm(_mm(p_a, nest), p_b)
    if norm == "matrix":
        target = math.sqrt(min(m, n)) * math.sqrt(max(1.0, n / m))
        d = d * (target / jnp.maximum(jnp.sqrt(jnp.sum(jnp.square(d), axis=(-2, -1), keepdims=True)), 1e-30))
    wait = unset & ~start  # no nonzero gradient yet: keep the factors unset
    zero = lambda x: jnp.where(wait, jnp.zeros_like(x), x)  # noqa: E731
    return zero(d), (mom, zero(s_a), zero(s_b), zero(p_a), zero(p_b))


def scale_with_okls(
    *, beta1: float, beta2: float, eps: float, norm: str, exact_root: bool = False, impl: str = "release",
    mm: str = "highest", refresh_every: int = 1, balance: bool = False, cans_delta: float | None = None,
    cans_gemm: str = "fp16", post: str = "none", ns_coeffs: tuple = (), eps_rel: float = 0.0,
    warm_ridge: float = 1.0,
) -> optax.GradientTransformation:
    """OKLS directions of every 2D/3D/4D leaf (the MuonH matrix groups); see the module docstring.
    ``exact_root`` (tests) takes S^-1/2 by eigh instead of the CANS iteration. ``impl="kernel"`` runs the same
    update through ``okls_kernel`` (batched by shape, spread over the devices; ``mm`` and ``refresh_every`` are its
    speed knobs; ``balance`` the factor-scale gauge fix, ``okls_kernel.core``); ``"release"`` is the per-leaf port."""
    if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0 and eps >= 0.0 and norm in OKLS_NORMS and impl in OKLS_IMPLS):
        raise ValueError(f"bad OKLS settings: beta1={beta1} beta2={beta2} eps={eps} norm={norm!r} impl={impl!r}")
    if impl == "kernel":
        from experiments.grug.fast_track.okls_kernel import okls_directions

        import os

        # okls_bench only (wrong results): OKLS_KERNEL_ABLATE=root,warm skips those parts to time them
        ablate = tuple(a for a in os.environ.get("OKLS_KERNEL_ABLATE", "").split(",") if a)
        return okls_directions(beta1=beta1, beta2=beta2, eps=eps, norm=norm, root="exact" if exact_root else "cans",
                               mm=mm, refresh_every=refresh_every, balance=balance, cans_delta=cans_delta,
                               cans_gemm=cans_gemm, post=post, ns_coeffs=ns_coeffs, eps_rel=eps_rel, warm_ridge=warm_ridge,
                               expert_axis="expert",
                               exclude_axes=("replica_dcn",), ablate=ablate)
    if (mm != "highest" or refresh_every != 1 or balance or cans_delta is not None or post != "none"
            or cans_gemm != "fp16" or eps_rel != 0.0 or warm_ridge != 1.0):
        raise ValueError("mm, refresh_every, balance, cans_delta, post, cans_gemm, eps_rel and warm_ridge need impl=kernel")
    root = _exact_inv_sqrt if exact_root else scaled_cans_coupled_ns

    def init(params):
        mesh = jax.sharding.get_abstract_mesh()

        def one(p):
            if not hasattr(p, "ndim") or p.ndim not in (2, 3, 4):
                raise ValueError(f"OKLS needs 2D/3D/4D matrix leaves, got shape {getattr(p, 'shape', None)}")
            *batch, m, n = p.shape
            spec, fspec, _ = _specs(p.ndim, _expert_sharded(p, mesh))
            z = lambda d: _put(jnp.zeros((*batch, d, d), jnp.float32), fspec, mesh)  # noqa: E731
            # Every state leaf is placed as ``update`` returns it: a compiled train step rejects a state whose
            # sharding changes between calls.
            return OKLSFactors(_put(jnp.zeros(p.shape, jnp.float32), spec, mesh), z(m), z(n), z(m), z(n))

        return OKLSState(jnp.zeros([], jnp.int32), jax.tree.map(one, params))

    def update(updates, state, params=None):
        mesh = jax.sharding.get_abstract_mesh()
        count = optax.safe_increment(state.count)
        flat_g, treedef = jax.tree_util.tree_flatten(updates)
        flat_f = treedef.flatten_up_to(state.factors)
        dirs, new_f = [], []
        for g, f in zip(flat_g, flat_f, strict=True):
            expert = _expert_sharded(g, mesh)
            spec, fspec, _ = _specs(g.ndim, expert)
            fn = lambda c, gg, ff: _local(c, gg, ff, beta1=beta1, beta2=beta2, eps=eps, norm=norm, root=root)  # noqa: E731
            ins = (_put(g, spec, mesh), OKLSFactors(_put(f.momentum, spec, mesh),
                                                    *(_put(x, fspec, mesh) for x in f[1:])))
            if expert:
                fspecs = OKLSFactors(spec, fspec, fspec, fspec, fspec)
                run = shard_map(fn, mesh=mesh, in_specs=(PartitionSpec(), spec, fspecs),
                                out_specs=(spec, (spec, fspec, fspec, fspec, fspec)), check_vma=False)
                d, st = run(count, *ins)
            else:
                d, st = fn(count, *ins)
            target = getattr(jax.typeof(g), "sharding", None)
            d = d.astype(g.dtype)
            if target is not None and not mesh.empty:
                d = reshard(d, target.spec)
            dirs.append(d)
            new_f.append(OKLSFactors(*st))
        return treedef.unflatten(dirs), OKLSState(count, treedef.unflatten(new_f))

    return optax.GradientTransformation(init, update)


def scale_with_okls_h(*, learning_rate, post_tx: optax.GradientTransformation | None = None,
                      **kw) -> optax.GradientTransformation:
    """OKLS direction + the MuonH Frobenius-sphere step (``_scale_invariant_hyperball_updates``).

    ``post_tx`` (stateless use: a fresh ``init`` each step, so it keeps no state) maps the OKLS directions before the
    sphere step: the stage-1 variant B3 passes Sparrow's transform with momentum 0 (``okls_post="sparrow"``)."""
    from experiments.grug.fast_track.optimizer import _scale_invariant_hyperball_updates

    inner = scale_with_okls(**kw)

    def update(updates, state, params=None):
        if params is None:
            raise ValueError("scale_with_okls_h requires params for norm-preserving updates")
        directions, state = inner.update(updates, state, params)
        if post_tx is not None:
            directions, _ = post_tx.update(directions, post_tx.init(params), params)
        return _scale_invariant_hyperball_updates(params, directions, learning_rate), state

    return optax.GradientTransformation(inner.init, update)


__all__ = ["OKLS_IMPLS", "OKLS_NORMS", "OKLSFactors", "OKLSState", "scale_with_okls", "scale_with_okls_h", "scaled_cans_coupled_ns"]
