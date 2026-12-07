# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inverse square roots of batched SPD matrices for OKLS.

``cans_inv_sqrt``: the tilde-research release's scaled CANS coupled Newton-Schulz iteration (CANS polynomials of
arXiv:2506.10935, 10 steps, fp16 GEMMs with fp32 accumulation, spectrum scaled by a strict upper bound on the largest
eigenvalue: min(Wolkowicz-Styan, Minc-Sainte-Marie)). ``exact_inv_sqrt``: eigh (tests, references).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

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


def cans_inv_sqrt(s):
    """S^-1/2 of SPD ``s`` (batched): the release's 10-step coupled Newton-Schulz with CANS polynomials."""
    s = s.astype(jnp.float32)
    # floored: an all-zero factor (a matrix still waiting for its first nonzero gradient, a padding row) then gives
    # finite roots (eigenvalue 0 is inside the iteration's scaled range) instead of 0/0
    lmax = jnp.maximum(_estimate_max_eigenvalue(s) * 1.01, 1e-30)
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


def exact_inv_sqrt(s):
    w, v = jnp.linalg.eigh(0.5 * (s + _t(s)))
    return _mm(v * jax.lax.rsqrt(jnp.maximum(w, 1e-30))[..., None, :], _t(v))
