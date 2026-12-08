# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inverse square roots of batched symmetric positive semi-definite matrices.

``cans_inv_sqrt(s, delta)`` runs the coupled Newton-Schulz iteration for S^-1/2 with one polynomial per step, in the
spirit of Chebyshev-accelerated Newton-Schulz (CANS, arXiv:2506.10935). With the spectrum scaled into (0, 1] by an
upper bound L on the largest eigenvalue, Y_0 = S / L and Z_0 = I, each step k takes

    X_k = Z_k Y_k,   Y_{k+1} = Y_k p_k(X_k),   Z_{k+1} = p_k(X_k) Z_k,   p_k(x) = a_k + b_k x,

so that Z_k -> (S / L)^-1/2 and the root is Z_K / sqrt(L). On an eigenvalue s every step maps x = s z^2 to
x p(x)^2; ``CANS_SCHEDULES[delta]`` holds greedy minimax schedules: each step's (a, b) minimizes max |1 - x p(x)^2|
over the interval the previous steps leave, starting from [delta, 1], until |x - 1| <= 1e-3. They take 5 steps for
delta = 1e-2, 6 for 1e-3, 7 for 1e-4, 9 for 1e-5 and 10 for 1e-6 (generated offline, 2026-12-06;
``test_cans_schedules_converge`` checks them). Eigenvalues below delta L do not converge: their root stays below a
constant times (delta L)^-1/2, a relative floor.

``gemm="fp16"``: Y and Z are kept in float32 and every GEMM runs on float16 copies with float32 accumulation, each
copy scaled so its largest possible eigenvalue (from the scalar recursion, ``_schedule_bounds``) maps to 2^14, well
inside float16's range. ``gemm="tf32"``: plain float32 matrices with TF32 tensor-core GEMMs (float16's 10-bit
mantissa, float32's range), so no copies and no scales.

``lambda_max_bound`` gives L: the smaller of two classical bounds, Wolkowicz-Styan and the Collatz-Wielandt bound of
|S|. ``exact_inv_sqrt``: eigh, for tests and references.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

_HI = jax.lax.Precision.HIGHEST
_M = 16384.0  # 2^14: the fp16 operands' largest eigenvalue, with 4x headroom below float16's max (65504)

# greedy minimax schedules (see the module docstring); |x - 1| <= 1e-3 on [delta, 1] in exact arithmetic
CANS_SCHEDULES = {
    0.01: ((3.3877380183694608, -3.052016232765291), (2.0689120400931325, -0.8406076014062962), (1.6525360807714766, -0.5843488556710571), (1.508528848339515, -0.5045992603957962), (1.5000252511561312, -0.5000135968359729),),  # 5 steps, |x-1| <= 2.3e-05 on [delta, 1]
    0.001: ((3.60399305583968, -3.4901351563248566), (2.4511493636744133, -1.1345304885135794), (2.1683954655650317, -0.9092976672293511), (1.7303858718457108, -0.629170682590762), (1.5201528292092708, -0.5108895510391877), (1.500141540058896, -0.5000762157502573),),  # 6 steps, |x-1| <= 1.3e-04 on [delta, 1]
    0.0001: ((3.6545984616780394, -3.618056095114746), (2.5595485151765116, -1.2475491551382103), (2.482596424261537, -1.1645000007941673), (2.2500531871738634, -0.9688351033387499), (1.816310424898442, -0.6801377136738535), (1.5397077620090331, -0.5215290198355782), (1.500553229668257, -0.5002979215045669),),  # 7 steps, |x-1| <= 5.1e-04 on [delta, 1]
    1e-05: ((3.6682971880863167, -3.6566971294511252), (2.586903844518464, -1.2829290760427638), (2.5671374914114593, -1.2569062020505126), (2.5066703490047253, -1.1887123023288724), (2.3184248185886243, -1.0214903501243853), (1.9090497035024805, -0.7370620637396085), (1.5701667160768755, -0.5382454953221816), (1.501746637009816, -0.5009407820187161), (1.5000010566355082, -0.5000005689576819),),  # 9 steps, |x-1| <= 9.8e-07 on [delta, 1]
    1e-06: ((3.672384657336441, -3.668712276347803), (2.594650585550202, -1.2939651799648557), (2.5889739801577383, -1.2858237514263906), (2.573118801806323, -1.2645061976971121), (2.5254280880855866, -1.2085425181089533), (2.374944772770683, -1.0675160511065132), (2.00452220046069, -0.7979931115795185), (1.6140275999024076, -0.5626300165211793), (1.5046912315867904, -0.5025281054802442), (1.5000076298851404, -0.5000041084051351),),  # 10 steps, |x-1| <= 7.0e-06 on [delta, 1]
}


def _schedule_bounds(coeffs):
    """Per step k, bounds on the spectra of Y_k, Z_k and X_k = Z_k Y_k over eigenvalues s in [0, 1] (the scalar
    recursion), for the fp16 scales."""
    s = np.concatenate([[0.0], np.logspace(-14, 0, 6001)])
    y, z = s.copy(), np.ones_like(s)
    out = []
    for a, b in coeffs:
        x = z * y
        out.append((float(np.max(np.abs(y))), float(np.max(np.abs(z))), float(np.max(np.abs(x)))))
        y, z = a * y + b * y * x, a * z + b * x * z
    return tuple(out)


_BOUNDS = {d: _schedule_bounds(c) for d, c in CANS_SCHEDULES.items()}
CANS_GEMMS = ("fp16", "tf32")


def _t(x):
    return jnp.swapaxes(x, -1, -2)


def _mm(a, b):
    return jnp.matmul(a, b, precision=_HI)


def _hmm(a, b):
    """fp16 x fp16 GEMM with fp32 accumulation."""
    return jnp.matmul(a, b, preferred_element_type=jnp.float32)


def _tf32(a, b):
    return jnp.matmul(a, b, precision=jax.lax.DotAlgorithmPreset.TF32_TF32_F32, preferred_element_type=jnp.float32)


def _add_diag(x, v):
    """x + diag(v) with ``v`` broadcast over the trailing matrix dims."""
    eye = jnp.eye(x.shape[-1], dtype=x.dtype)
    return x + jnp.asarray(v, x.dtype)[..., None, None] * eye if jnp.ndim(v) else x + v * eye


def lambda_max_bound(a):
    """An upper bound on the largest eigenvalue of each symmetric matrix of the batch ``a`` (n x n): the smaller of

    - Wolkowicz-Styan (1980): m + s sqrt(n - 1), with m = tr(a) / n and s^2 = tr(a^2) / n - m^2;
    - Collatz-Wielandt for the entrywise |a| with the positive vector d = |a| 1: max_i (|a| d)_i / d_i, which bounds
      the spectral radius of |a| and so every eigenvalue of a.

    The matrix is first divided by its largest absolute entry, so the squares and sums stay in float32's range, and
    the bound is multiplied back by the same number. An all-zero matrix gives 0."""
    n = a.shape[-1]
    absmax = jnp.max(jnp.abs(a), axis=(-2, -1))
    # the divisor must equal the multiplier below: flooring only the divisor (max(absmax, 1e-30)) shrank the bound of
    # any matrix whose largest entry is below the floor by the factor absmax / 1e-30
    scale = jnp.where(absmax > 0, absmax, 1.0)
    x = a / scale[..., None, None]
    mean = jnp.trace(x, axis1=-2, axis2=-1) / n
    spread = jnp.sqrt(jnp.maximum(jnp.sum(jnp.square(x), axis=(-2, -1)) / n - jnp.square(mean), 0.0))
    ws = mean + spread * math.sqrt(max(n - 1, 0))
    ax = jnp.abs(x)
    d = jnp.sum(ax, axis=-1)
    ratio = jnp.einsum("...ij,...j->...i", ax, d, precision=_HI) / jnp.maximum(d, 1e-30)
    cw = jnp.max(ratio, axis=-1)
    return scale * jnp.minimum(ws, cw)


def cans_inv_sqrt(s, delta: float = 1e-6, gemm: str = "fp16"):
    """S^-1/2 of the batch ``s`` by the coupled iteration with the ``CANS_SCHEDULES[delta]`` schedule (module
    docstring); ``gemm`` is ``fp16`` or ``tf32``. The result is symmetrized."""
    if delta not in CANS_SCHEDULES or gemm not in CANS_GEMMS:
        raise ValueError(f"cans delta must be one of {sorted(CANS_SCHEDULES)} and gemm one of {CANS_GEMMS}, "
                         f"got {delta!r}, {gemm!r}")
    coeffs, bounds = CANS_SCHEDULES[delta], _BOUNDS[delta]
    s = s.astype(jnp.float32)
    # floored: an all-zero factor (a matrix still waiting for its first nonzero gradient, a padding row) then gets
    # finite roots (eigenvalue 0 is inside the scaled range) instead of 0/0
    lmax = jnp.maximum(lambda_max_bound(s) * 1.01, 1e-30)
    y = s * (1.0 / lmax)[..., None, None]
    z = None  # identity
    last = len(coeffs) - 1
    if gemm == "tf32":
        for k, (a, b) in enumerate(coeffs):
            if z is None:
                z = _add_diag(b * y, a)
                if k < last:
                    y = a * y + b * _tf32(y, y)
                continue
            x = _tf32(z, y)
            if k < last:
                y = a * y + b * _tf32(y, x)
            z = a * z + b * _tf32(x, z)
        w = z * jax.lax.rsqrt(lmax)[..., None, None]
        return 0.5 * (w + _t(w))
    for k, ((a, b), (y_max, z_max, x_max)) in enumerate(zip(coeffs, bounds, strict=True)):
        sy, sx = _M / y_max, _M / x_max
        yh = (y * sy).astype(jnp.float16)
        if z is None:  # Z_0 = I, X_0 = Y_0
            z = _add_diag(b * y, a)
            if k < last:
                y = a * y + (b / (sy * sy)) * _hmm(yh, yh)
            continue
        sz = _M / z_max
        zh = (z * sz).astype(jnp.float16)
        xh = ((sx / (sz * sy)) * _hmm(zh, yh)).astype(jnp.float16)
        if k < last:
            y = a * y + (b / (sy * sx)) * _hmm(yh, xh)
        z = a * z + (b / (sx * sz)) * _hmm(xh, zh)
    w = z * jax.lax.rsqrt(lmax)[..., None, None]
    return 0.5 * (w + _t(w))


def exact_inv_sqrt(s):
    w, v = jnp.linalg.eigh(0.5 * (s + _t(s)))
    return _mm(v * jax.lax.rsqrt(jnp.maximum(w, 1e-30))[..., None, :], _t(v))


__all__ = ["CANS_GEMMS", "CANS_SCHEDULES", "cans_inv_sqrt", "exact_inv_sqrt", "lambda_max_bound"]
