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
import numpy as np
import optax
from jax import shard_map
from jax.sharding import PartitionSpec, reshard

from experiments.grug.fast_track.kl_shampoo import _expert_sharded, _put, _specs

OKLS_NORMS = ("sphere", "matrix")
_HI = jax.lax.Precision.HIGHEST

# ──────────── CANS polynomial coefficients (arXiv:2506.10935), as the release ────────────
CANS_COEFFS = [
    (5.182503604966906, -5.178098480082684),
    (2.586120737395915, -0.6479542005271643),
    (2.567364126726186, -0.6454968804392178),
    (2.520560084348265, -0.6393528082067044),
    (2.410759275435182, -0.6248683598710716),
    (2.1883348130094173, -0.5952022073798908),
    (1.8595760874873613, -0.5504490972723968),
    (1.589020160467417, -0.5126569802066718),
    (1.5051653981684994, -0.5007377068751799),
    (1.5, -0.5),
]
_M = 16384.0
_Z_MAX = [1.0, 5.183, 13.403, 34.409, 86.731, 209.09, 457.55, 850.85, 1352.0, 2035.0, 3052.5]
_Y_MAX = [1.0, 1.297, 1.726, 1.473, 1.545, 1.415, 1.273, 1.148, 1.0, 1.0, 1.0]
_P_MAX = [1.0, 3.98, 3.95, 3.88, 3.71, 3.32, 2.60, 1.73, 1.15, 1.008, 1.0]
_S_Z = [_M / z for z in _Z_MAX]
_S_Y = [_M / y for y in _Y_MAX]
_S_P = [_M / p for p in _P_MAX]
_ALPHA_Y_0 = CANS_COEFFS[0][1] * _S_Y[1] / (_S_Y[0] ** 2)
_BETA_Y_0 = CANS_COEFFS[0][0] * _S_Y[1] / _S_Y[0]
_Z_SCALE_0 = CANS_COEFFS[0][1] * _S_Z[1] / _S_Y[0]
_Z_DIAG_ADD_0 = CANS_COEFFS[0][0] * _S_Z[1]
_ALPHA_P, _ALPHA_Y, _BETA_Y, _ALPHA_Z, _BETA_Z = [], [], [], [], []
for _k in range(1, 10):
    _a, _b = CANS_COEFFS[_k]
    _ALPHA_P.append(_S_P[_k] / (_S_Z[_k] * _S_Y[_k]))
    _ALPHA_Y.append(_b * _S_Y[_k + 1] / (_S_Y[_k] * _S_P[_k]))
    _BETA_Y.append(_a * _S_Y[_k + 1] / _S_Y[_k])
    _ALPHA_Z.append(_b * _S_Z[_k + 1] / (_S_Z[_k] * _S_P[_k]))
    _BETA_Z.append(_a * _S_Z[_k + 1] / _S_Z[_k])
_ALPHA_Z[8] /= _S_Z[10]
_BETA_Z[8] /= _S_Z[10]
_F32_MAX = float(np.finfo(np.float32).max)


def _t(x):
    return jnp.swapaxes(x, -1, -2)


def _mm(a, b):
    return jnp.matmul(a, b, precision=_HI)


def _hmm(a, b):
    """fp16 x fp16 GEMM with fp32 accumulation (torch.baddbmm(..., out_dtype=float32))."""
    return jnp.matmul(a, b, preferred_element_type=jnp.float32)


def _diag(x):
    return jnp.diagonal(x, axis1=-2, axis2=-1)


def _add_diag(x, v):
    """x + diag(v) with ``v`` broadcast over the trailing matrix dims."""
    eye = jnp.eye(x.shape[-1], dtype=x.dtype)
    return x + jnp.asarray(v, x.dtype)[..., None, None] * eye if jnp.ndim(v) else x + v * eye


def _estimate_max_eigenvalue(a):
    """Strict upper bound on the largest eigenvalue: min(Wolkowicz-Styan, Minc-Sainte-Marie), as the release."""
    n = a.shape[-1]
    diag = _diag(a)
    c = jnp.maximum(jnp.max(jnp.abs(diag), axis=-1) * (n / math.sqrt(_F32_MAX)), 1e-30)
    c_inv = 1.0 / c
    abs_s = jnp.abs(a * c_inv[..., None, None])
    m_s = jnp.sum(diag, axis=-1) * (c_inv / n)
    f_s_n = jnp.sqrt(jnp.sum(jnp.square(abs_s), axis=(-2, -1))) * (1.0 / math.sqrt(n))
    s_s = jnp.sqrt(jnp.maximum((f_s_n + m_s) * (f_s_n - m_s), 0.0))
    ws = c * (m_s + s_s * math.sqrt(n - 1))
    d_s = jnp.maximum(jnp.sum(abs_s, axis=-1), 1e-12)
    y_s = jnp.einsum("...ij,...j->...i", abs_s, d_s, precision=_HI)
    minc = c * jnp.max(y_s / d_s, axis=-1)
    return jnp.minimum(ws, minc)


def scaled_cans_coupled_ns(s):
    """S^-1/2 of SPD ``s`` (batched): the release's 10-step coupled Newton-Schulz with CANS polynomials."""
    s = s.astype(jnp.float32)
    lmax = _estimate_max_eigenvalue(s) * 1.01
    y = s * (_S_Y[0] / lmax)[..., None, None]
    z = _add_diag(y * _Z_SCALE_0, _Z_DIAG_ADD_0)
    yh = y.astype(jnp.float16)
    y = _BETA_Y_0 * y + _ALPHA_Y_0 * _hmm(yh, yh)
    for k in range(8):
        yh, zh = y.astype(jnp.float16), z.astype(jnp.float16)
        ph = (_ALPHA_P[k] * _hmm(zh, yh)).astype(jnp.float16)
        y, z = _BETA_Y[k] * y + _ALPHA_Y[k] * _hmm(yh, ph), _BETA_Z[k] * z + _ALPHA_Z[k] * _hmm(ph, zh)
    yh, zh = y.astype(jnp.float16), z.astype(jnp.float16)
    ph = (_ALPHA_P[8] * _hmm(zh, yh)).astype(jnp.float16)
    w = (_BETA_Z[8] * z + _ALPHA_Z[8] * _hmm(ph, zh)) * jax.lax.rsqrt(lmax)[..., None, None]
    return 0.5 * (w + _t(w))


def _exact_inv_sqrt(s):
    w, v = jnp.linalg.eigh(0.5 * (s + _t(s)))
    return _mm(v * jax.lax.rsqrt(jnp.maximum(w, 1e-30))[..., None, :], _t(v))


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
    *, beta1: float, beta2: float, eps: float, norm: str, exact_root: bool = False
) -> optax.GradientTransformation:
    """OKLS directions of every 2D/3D/4D leaf (the MuonH matrix groups); see the module docstring.
    ``exact_root`` (tests) takes S^-1/2 by eigh instead of the CANS iteration."""
    if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0 and eps >= 0.0 and norm in OKLS_NORMS):
        raise ValueError(f"bad OKLS settings: beta1={beta1} beta2={beta2} eps={eps} norm={norm!r}")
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


def scale_with_okls_h(*, learning_rate, **kw) -> optax.GradientTransformation:
    """OKLS direction + the MuonH Frobenius-sphere step (``_scale_invariant_hyperball_updates``)."""
    from experiments.grug.fast_track.optimizer import _scale_invariant_hyperball_updates

    inner = scale_with_okls(**kw)

    def update(updates, state, params=None):
        if params is None:
            raise ValueError("scale_with_okls_h requires params for norm-preserving updates")
        directions, state = inner.update(updates, state, params)
        return _scale_invariant_hyperball_updates(params, directions, learning_rate), state

    return optax.GradientTransformation(inner.init, update)


__all__ = ["OKLS_NORMS", "OKLSFactors", "OKLSState", "scale_with_okls", "scale_with_okls_h", "scaled_cans_coupled_ns"]
