# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One OKLS update of a batch of same-shape matrices (B, m, n): the release's ``okls_step`` direction, no sharding.

Per matrix G with momentum M, factors S_a (m x m), S_b (n x n) and their inverse roots P_a, P_b:

    first nonzero gradient:  S_a = sqrt(m / (n |G|^2)) G G^T + (|S_a|_F / sqrt(m) + eps) I  (likewise S_b), P = S^-1/2
    every step:  M <- b1 M + (1 - b1) G;  N = (1 - b1) G + b1 M                                      (Nesterov)
                 S_a <- b2 S_a + (1 - b2)/n (G P_b)(G P_b)^T + eps I
                 S_b <- b2 S_b + (1 - b2)/m (P_a G)^T (P_a G) + eps I                 (previous roots: the KL rule)
                 P_a, P_b <- S_a^-1/2, S_b^-1/2;   D = P_a N P_b

The release warm-starts every matrix at step 0; a matrix whose first gradients are exactly zero (an expert without
tokens) would then start from S = eps I and produce non-finite roots, so here each matrix warm-starts on its first
nonzero gradient and returns D = 0 until then.

Speed knobs (both change no math at their defaults):
- ``mm``: precision of the fp32 GEMMs of the factor update and the direction. ``highest`` (the release's fp32) or
  ``bf16x3`` (three bf16 tensor-core passes, ~fp32 accuracy).
- ``balance`` (stability; off: the release): D = S_a^-1/2 N S_b^-1/2 and the factor updates are exactly invariant
  under S_a -> S_a / c, S_b -> c S_b (the KL rule feeds each side the other's root), and nothing pins that ratio: it
  drifts freely, so one side's eigenvalues can sink toward the absolute eps floor while the other's grow. ``balance``
  rescales each matrix's pair to equal mean eigenvalues (tr S_a / m = tr S_b / n) after every factor update, before
  eps is added; at eps = 0 it changes no direction, and it makes eps act at the same relative level on both sides.
- ``refresh_every`` k > 1: the roots are recomputed on updates t with t mod k == 0 and kept otherwise (the factors
  still update every step), so every root is at most k - 1 steps old and the root cost per step is 1/k on average.
  This changes the algorithm. (A rolling 1/k of the rows per step would smooth the step time, but which rows are
  fresh would then depend on how the rows are split over devices.)
- ``eps_rel`` (stability; 0: the release): every root is taken of S + eps_rel (tr S / d) I, a ridge relative to the
  factor's own mean eigenvalue, instead of relying on the absolute eps alone. Why: under the KL rule the factors
  scale like |G| (S_a ~ G S_b^-1 G^T / n), so the absolute eps floor eps / (1 - b2) is a fixed fraction of the factor
  only while the gradient scale holds still. In the speedrun the factors shrink ~20x over the first 100 steps; at
  eps 1e-7 or 1e-5 (and at b2 .98, whose factors shrink further) the floor ends up holding 70-100% of the mean
  eigenvalue, the preconditioner collapses to a multiple of I (median condition number 10^0.01-10^0.6 vs 10^3.3 at
  the defaults) and OKLS degrades to normalized momentum: the "slow mode" (diagnostics okls-diag4, DECISIONS).
  With eps = 0 and eps_rel > 0 the direction is invariant to the gradient scale, and the condition number of every
  damped factor is at most 1 + (lambda_max / mean) / eps_rel. eps_rel > 0 turns ``balance`` on: without an absolute
  eps nothing pins the S_a / S_b gauge, and at b2 .98 the pair drifted apart by ~1.5 decades per 200 steps (log10
  scales -9.5 / -3.9 at step 800, okls-diag5), toward float32 underflow over a full run; the ridge is relative per
  factor, so balancing still changes no direction.
- ``warm_ridge`` (1: the release): the warm start's isotropic term is warm_ridge |S_0|_F / sqrt(d) I. It is set by
  the first gradient's scale and decays only as b2^t while the gradients shrink ~100x, so at b2 .98 it holds the
  preconditioner near I for ~300 steps. With eps_rel > 0 the root-time ridge already damps, and warm_ridge = 0 keeps
  only gradient statistics in the state.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

MM_MODES = ("highest", "bf16x3", "tf32")


class Factors(NamedTuple):
    s_a: jax.Array
    s_b: jax.Array
    p_a: jax.Array
    p_b: jax.Array


def t(x):
    return jnp.swapaxes(x, -1, -2)


def matmul_fn(mode: str):
    if mode == "highest":
        precision = jax.lax.Precision.HIGHEST
    elif mode == "bf16x3":
        precision = jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3
    elif mode == "tf32":
        precision = jax.lax.DotAlgorithmPreset.TF32_TF32_F32
    else:
        raise ValueError(f"mm must be one of {MM_MODES}, got {mode!r}")
    return lambda a, b: jnp.matmul(a, b, precision=precision, preferred_element_type=jnp.float32)


def add_diag(x, v):
    eye = jnp.eye(x.shape[-1], dtype=x.dtype)
    return x + jnp.asarray(v, x.dtype)[..., None, None] * eye if jnp.ndim(v) else x + v * eye


def warm_start(g, eps: float, root, mm, ridge: float = 1.0):
    m, n = g.shape[-2:]
    frob_sq = jnp.sum(jnp.square(g), axis=(-2, -1))[..., None, None]
    out = []
    for gram, d, other in ((mm(g, t(g)), m, n), (mm(t(g), g), n, m)):
        s = jnp.sqrt(d / (other * frob_sq + eps)) * gram
        s = 0.5 * (s + t(s))
        k = jnp.sqrt(jnp.sum(jnp.square(s), axis=(-2, -1))) / math.sqrt(d)
        out.append(add_diag(s, ridge * k + eps))
    s_a, s_b = out
    return Factors(s_a, s_b, root(s_a), root(s_b))


def relative_ridge(root, eps_rel: float):
    """``root`` taken of S + eps_rel (tr S / d) I (``eps_rel`` in the module docstring); ``root`` itself at 0. A zero
    S (a matrix waiting for its first gradient, a padding row) gets no ridge and stays zero."""
    if eps_rel == 0:
        return root

    def damped(s):
        mean = jnp.trace(s, axis1=-2, axis2=-1) / s.shape[-1]
        return root(add_diag(s, eps_rel * mean))

    return damped


def balance_factors(s_a, s_b):
    """(S_a / c, c S_b, c) with c = sqrt((tr S_a / m) / (tr S_b / n)) per matrix (c = 1 where either trace is 0):
    equal mean eigenvalues, the same directions (see ``balance`` in the module docstring)."""
    m, n = s_a.shape[-1], s_b.shape[-1]
    ta = jnp.trace(s_a, axis1=-2, axis2=-1) / m
    tb = jnp.trace(s_b, axis1=-2, axis2=-1) / n
    ok = (ta > 0) & (tb > 0)
    c = jnp.where(ok, jnp.sqrt(jnp.where(ok, ta, 1.0) / jnp.where(ok, tb, 1.0)), 1.0)[..., None, None]
    return s_a / c, s_b * c, c


ABLATIONS = ("warm", "ema", "root", "dir")


# The update in phases (``okls_directions`` runs each phase for every bucket and puts the two conds, warm start and
# refresh, around all buckets at once: on GPU each cond's predicate is read by the host, a full pipeline stall).

def start_rows(g, s_a):
    """(B, 1, 1) bool: matrices that warm-start now (factors still 0, gradient nonzero)."""
    unset = jnp.sum(jnp.square(s_a), axis=(-2, -1), keepdims=True) == 0
    return unset & (jnp.sum(jnp.square(g.astype(jnp.float32)), axis=(-2, -1), keepdims=True) > 0)


def warm_rows(g, f: Factors, start, *, eps: float, root, mm: str = "highest", ridge: float = 1.0) -> Factors:
    """``f`` with the ``start`` rows replaced by their warm start (``ridge``: ``warm_ridge``)."""
    fresh = warm_start(g.astype(jnp.float32), eps, root, matmul_fn(mm), ridge)
    return Factors(*(jnp.where(start, a, b) for a, b in zip(fresh, f, strict=True)))


def factor_update(g, mom, f: Factors, *, beta1: float, beta2: float, eps: float, mm: str = "highest",
                  balance: bool = False, ablate: tuple = ()):
    """(new momentum, Nesterov direction input, S_a, S_b, P_a, P_b): the momentum and factor updates with the
    previous roots (after any warm start). The returned roots are the previous ones (under ``balance``, rescaled to
    the new gauge), for ``refresh_every`` to keep.

    A matrix still waiting for its first nonzero gradient (and a padding row) keeps S = 0 without any masking pass:
    its eps term is dropped (``live``: S_a nonzero), its G P_b terms are 0, its roots are finite (``cans_inv_sqrt``
    floors the scale), and its D = P_a 0 P_b = 0."""
    dot = matmul_fn(mm)
    g = g.astype(jnp.float32)
    m, n = g.shape[-2:]
    live = (jnp.sum(jnp.square(f.s_a), axis=(-2, -1)) > 0).astype(jnp.float32)
    mom = beta1 * mom.astype(jnp.float32) + (1.0 - beta1) * g
    nest = (1.0 - beta1) * g + beta1 * mom
    if "ema" in ablate:
        return mom, nest, f.s_a, f.s_b, f.p_a, f.p_b
    with jax.named_scope("okls_ema"):
        gpb, pag = dot(g, f.p_b), dot(f.p_a, g)
        s_a = beta2 * f.s_a + (1.0 - beta2) / n * dot(gpb, t(gpb))
        s_b = beta2 * f.s_b + (1.0 - beta2) / m * dot(t(pag), pag)
        s_a, s_b = 0.5 * (s_a + t(s_a)), 0.5 * (s_b + t(s_b))
        p_a, p_b = f.p_a, f.p_b
        if balance:
            s_a, s_b, c = balance_factors(s_a, s_b)
            # roots kept by refresh_every follow the gauge: (S / c)^-1/2 = sqrt(c) S^-1/2
            p_a, p_b = p_a * jnp.sqrt(c), p_b / jnp.sqrt(c)
        s_a = add_diag(s_a, eps * live)
        s_b = add_diag(s_b, eps * live)
    return mom, nest, s_a, s_b, p_a, p_b


def roots(s_a, s_b, root):
    with jax.named_scope("okls_root"):
        return root(s_a), root(s_b)


def direction(p_a, nest, p_b, mm: str = "highest", ablate: tuple = ()):
    if "dir" in ablate:
        return nest
    dot = matmul_fn(mm)
    with jax.named_scope("okls_dir"):
        return dot(dot(p_a, nest), p_b)


def newton_schulz(d, coeffs, eps: float = 1e-8):
    """Muon's orthogonalization of a batch of wide matrices (m <= n): Frobenius start, then per (a, b, c) step
    X <- a X + (b A + c A^2) X with A = X X^T, in bf16 (as Muon). ``okls_directions(post="ns")`` applies it to the OKLS
    direction (the stage-1 variant B2: OKLS's preconditioned momentum, orthogonalized). Zero rows stay zero."""
    x = d.astype(jnp.bfloat16)
    x = x / (jnp.sqrt(jnp.sum(jnp.square(x.astype(jnp.float32)), axis=(-2, -1), keepdims=True)) + eps).astype(x.dtype)
    for a, b, c in coeffs:
        gram = jnp.matmul(x, t(x))
        x = a * x + jnp.matmul(b * gram + c * jnp.matmul(gram, gram), x)
    return x.astype(jnp.float32)


def okls_update(count, g, mom, f: Factors, *, beta1: float, beta2: float, eps: float, root, mm: str = "highest",
                refresh_every: int = 1, balance: bool = False, eps_rel: float = 0.0, warm_ridge: float = 1.0,
                ablate: tuple = ()):
    """(direction D, new momentum, new factors) for a batch ``g`` of shape (B, m, n); everything float32. The phases
    above in one place, with this batch's own conds (``okls_directions`` hoists them over all buckets).

    ``ablate`` (benchmarks only; wrong results): skip a part to time it: ``warm`` the warm-start branch, ``ema`` the
    factor update, ``root`` the roots, ``dir`` the direction GEMMs."""
    check_ablate(ablate)
    if g.ndim != 3:
        raise ValueError(f"okls_update takes a (B, m, n) batch, got {g.shape}")
    g = g.astype(jnp.float32)
    root = relative_ridge(root, eps_rel)
    balance = balance or eps_rel > 0  # the gauge pin (module docstring, eps_rel)
    if "warm" not in ablate:
        start = start_rows(g, f.s_a)
        with jax.named_scope("okls_warm"):
            f = jax.lax.cond(jnp.any(start), lambda: warm_rows(g, f, start, eps=eps, root=root, mm=mm,
                                                                         ridge=warm_ridge), lambda: f)
    mom, nest, s_a, s_b, p_a, p_b = factor_update(g, mom, f, beta1=beta1, beta2=beta2, eps=eps, mm=mm,
                                                  balance=balance, ablate=ablate)
    if "root" in ablate:
        pass
    elif refresh_every == 1:
        p_a, p_b = roots(s_a, s_b, root)
    else:
        # a matrix that warm-started this step keeps its warm-start roots (of S_0) until the next refresh
        p_a, p_b = jax.lax.cond(count % refresh_every == 0, lambda: roots(s_a, s_b, root), lambda: (p_a, p_b))
    return direction(p_a, nest, p_b, mm, ablate), mom, Factors(s_a, s_b, p_a, p_b)


def check_ablate(ablate):
    if any(a not in ABLATIONS for a in ablate):
        raise ValueError(f"ablate must be in {ABLATIONS}, got {ablate}")


__all__ = ["ABLATIONS", "MM_MODES", "Factors", "add_diag", "balance_factors", "check_ablate", "direction",
           "newton_schulz",
           "factor_update", "roots", "start_rows", "warm_rows", "matmul_fn", "okls_update", "warm_start"]
