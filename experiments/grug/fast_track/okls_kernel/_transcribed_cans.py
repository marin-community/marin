# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TEMPORARY (lead 10:13, 2026-12-07): the previous ``cans.py``, kept unchanged below only so that
``test_rewrite_parity.py`` can compare the rewritten ``cans.py`` with the code every OKLS read ran on
(r14293, r14358, r14365, r14373). Its ``cans_inv_sqrt`` and tables were transcribed from the unlicensed
tilde-research release, so this module and the parity test are deleted in the next commit.

Inverse square roots of batched SPD matrices for OKLS.

``cans_inv_sqrt``: the tilde-research release's scaled CANS coupled Newton-Schulz iteration (CANS polynomials of
arXiv:2506.10935, 10 steps, fp16 GEMMs with fp32 accumulation, spectrum scaled by a strict upper bound on the largest
eigenvalue: min(Wolkowicz-Styan, Minc-Sainte-Marie)). ``exact_inv_sqrt``: eigh (tests, references).

``cans_inv_sqrt_delta(s, delta)``: the same coupled iteration with a schedule for the spectrum the matrices actually
have. The release's 10 steps are what eigenvalue ratios down to delta = lambda_min / (1.01 x the bound) = 1e-6 need:
in exact arithmetic they reach 3e-5 there and fail below (2e-1 at 1e-7). A narrower spectrum needs fewer steps, and
the fp16 GEMMs cap the root's accuracy at 0.15-0.3% (256-512 dims) anyway, so ``CANS_SCHEDULES`` holds greedy
minimax schedules (each step's p(x) = a + b x minimizes max |1 - x p(x)^2| on the current interval, which reproduces
the release's 10 steps at 1e-6) run to |x - 1| <= 1e-3 on [delta, 1]: 5 steps for delta = 1e-2, 6 for 1e-3, 7 for
1e-4, 9 for 1e-5, 10 for 1e-6. Eigenvalues below delta * bound do not converge: their root stays below
(delta * bound)^-1/2 times a constant, a relative floor like a relative eps.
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


# greedy minimax schedules (see the module docstring), generated offline with scipy (2026-12-06); |x - 1| <= 1e-3 on
# [delta, 1] in exact arithmetic (``test_cans_schedules_converge`` checks this with numpy)
CANS_SCHEDULES = {
    0.01: ((3.3877380183694608, -3.052016232765291), (2.0689120400931325, -0.8406076014062962), (1.6525360807714766, -0.5843488556710571), (1.508528848339515, -0.5045992603957962), (1.5000252511561312, -0.5000135968359729),),  # 5 steps, |x-1| <= 2.3e-05 on [delta, 1]
    0.001: ((3.60399305583968, -3.4901351563248566), (2.4511493636744133, -1.1345304885135794), (2.1683954655650317, -0.9092976672293511), (1.7303858718457108, -0.629170682590762), (1.5201528292092708, -0.5108895510391877), (1.500141540058896, -0.5000762157502573),),  # 6 steps, |x-1| <= 1.3e-04 on [delta, 1]
    0.0001: ((3.6545984616780394, -3.618056095114746), (2.5595485151765116, -1.2475491551382103), (2.482596424261537, -1.1645000007941673), (2.2500531871738634, -0.9688351033387499), (1.816310424898442, -0.6801377136738535), (1.5397077620090331, -0.5215290198355782), (1.500553229668257, -0.5002979215045669),),  # 7 steps, |x-1| <= 5.1e-04 on [delta, 1]
    1e-05: ((3.6682971880863167, -3.6566971294511252), (2.586903844518464, -1.2829290760427638), (2.5671374914114593, -1.2569062020505126), (2.5066703490047253, -1.1887123023288724), (2.3184248185886243, -1.0214903501243853), (1.9090497035024805, -0.7370620637396085), (1.5701667160768755, -0.5382454953221816), (1.501746637009816, -0.5009407820187161), (1.5000010566355082, -0.5000005689576819),),  # 9 steps, |x-1| <= 9.8e-07 on [delta, 1]
    1e-06: ((3.672384657336441, -3.668712276347803), (2.594650585550202, -1.2939651799648557), (2.5889739801577383, -1.2858237514263906), (2.573118801806323, -1.2645061976971121), (2.5254280880855866, -1.2085425181089533), (2.374944772770683, -1.0675160511065132), (2.00452220046069, -0.7979931115795185), (1.6140275999024076, -0.5626300165211793), (1.5046912315867904, -0.5025281054802442), (1.5000076298851404, -0.5000041084051351),),  # 10 steps, |x-1| <= 7.0e-06 on [delta, 1]
}


def _schedule_bounds(coeffs):
    """Per step k, bounds on the spectra of Y_k, Z_k and X_k = Z_k Y_k over eigenvalues s in [0, 1] (scalar
    recursion), for the fp16 scales: each fp16 operand is scaled so its largest eigenvalue maps to _M."""
    s = np.concatenate([[0.0], np.logspace(-14, 0, 6001)])
    y, z = s.copy(), np.ones_like(s)
    out = []
    for a, b in coeffs:
        x = z * y
        out.append((float(np.max(np.abs(y))), float(np.max(np.abs(z))), float(np.max(np.abs(x)))))
        y, z = a * y + b * y * x, a * z + b * x * z
    return tuple(out)


_BOUNDS = {d: _schedule_bounds(c) for d, c in CANS_SCHEDULES.items()}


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


CANS_GEMMS = ("fp16", "tf32")


def _tf32(a, b):
    return jnp.matmul(a, b, precision=jax.lax.DotAlgorithmPreset.TF32_TF32_F32, preferred_element_type=jnp.float32)


def cans_inv_sqrt_delta(s, delta: float, gemm: str = "fp16"):
    """S^-1/2 of SPD ``s`` (batched) by the coupled iteration with the ``CANS_SCHEDULES[delta]`` schedule.

    ``gemm="fp16"``: the release's precision layout (fp32 Y and Z, the identity part of each step in fp32, fp16 GEMM
    operands scaled to the step's spectral bound, fp32 accumulation). ``"tf32"``: the same steps as plain fp32
    matrices with TF32 tensor-core GEMMs (fp16's 10-bit mantissa, fp32's range): no fp16 copies, no scales, so no
    convert passes (5.6 of the fp16 kernel's ~18 ms on GB200, r14190); a numpy emulation at 256 dims gives the fp16
    path's accuracy (5e-4 to 5e-3 for kappa 1e2 to 1e5 at the matching delta)."""
    if delta not in CANS_SCHEDULES or gemm not in CANS_GEMMS:
        raise ValueError(f"cans delta must be one of {sorted(CANS_SCHEDULES)} and gemm one of {CANS_GEMMS}, "
                         f"got {delta!r}, {gemm!r}")
    coeffs, bounds = CANS_SCHEDULES[delta], _BOUNDS[delta]
    s = s.astype(jnp.float32)
    lmax = jnp.maximum(_estimate_max_eigenvalue(s) * 1.01, 1e-30)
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
