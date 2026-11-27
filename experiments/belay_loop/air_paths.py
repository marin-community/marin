# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node air (the person's AIR ruling, 2026-11-26): AIR (Yu, Ma, Bin, He, arXiv 2610.40362) applied to the
Muon matrices' angular step the way the paper compares schedules: the same warmup, the same terminal value and the
same cumulative value (the sum over every update, warmup included) as the WN recipe control, with the peak p solved
from that sum. numpy only (the arm's parent computes the path without touching JAX).

Paper form over the K post-warmup steps (sections/3_wn_schedule.tex):
    q(k) = (1 + k / alpha) ** -0.5,  f(k) = (q(k) - q(K)) / (1 - q(K)),  eta(k) = eta_min + (p - eta_min) f(k),
    alpha = K / 8.
Discretisation used here: the run's updates t = 0..N-1; the recipe's warmup is updates t < w (w = int(0.01 N)); the
post-warmup updates are k = t - w = 0..K with K = N - 1 - w, so k = 0 (first post-warmup update) is the peak p and
k = K (the run's last update) is eta_min exactly. eta_min = the control's own last-update angle (the recipe's terminal:
tl-d's late anneal takes the power-0.7 base b to b(t)^2 / b(start), about 0.0129 of the peak at d512).

Cells:
  ``air``      the whole post-warmup path is eta(k) (the paper replaces the whole schedule after warmup).
  ``air-tld``  AIR's base a(k) = m + (p - m) f(k) up to tl-d's anneal start (round(0.7937 N)), then tl-d's continuous
               late anneal on it, a(t)^2 / a(start); (m, p) are solved together so the last update equals the
               control's terminal and the cumulative angle equals the control's.
Every path is a list of fractions of the recipe peak (the table format of node elt's ``elr_table``). The warmup
entries are the control's own; the optimizer keeps its own float32 warmup values and, with ``recipe_last``, its own
float32 last value, so warmup and terminal are bitwise the recipe's."""

from __future__ import annotations

import numpy as np

AIR_ALPHA_DIV = 8.0  # alpha = K / 8 (the paper's default; this node does not scan it)
AIR_KINDS = ("air", "air-tld")


def air_f(n_post: int, alpha_div: float = AIR_ALPHA_DIV) -> tuple[np.ndarray, float, int]:
    """f(k) for k = 0..K (K = n_post - 1), alpha and K. f(0) = 1, f(K) = 0 exactly."""
    if n_post < 3:
        raise ValueError(f"AIR needs at least 3 post-warmup updates, got {n_post}")
    big_k = n_post - 1
    alpha = big_k / alpha_div
    k = np.arange(n_post, dtype=np.float64)
    q = (1.0 + k / alpha) ** -0.5
    q_end = (1.0 + big_k / alpha) ** -0.5
    f = (q - q_end) / (1.0 - q_end)
    f[-1] = 0.0  # (q(K) - q(K)) is 0 already; set it so the terminal never depends on rounding
    return f, alpha, big_k


def air_path(
    ctrl_angle, warm: int, alpha_div: float = AIR_ALPHA_DIV, cumulative_mult: float = 1.0
) -> tuple[list[float], dict]:
    """The ``air`` cell: (per-update path as fractions of peak, info). ``ctrl_angle``: the WN recipe control's
    per-update angle fractions (speedrun_arm.elr_knob_paths({}, N)["angle"]), ``warm`` its warmup updates."""
    ctrl = np.asarray(ctrl_angle, np.float64)
    post = ctrl[warm:]
    n = len(post)
    if not np.isfinite(alpha_div) or alpha_div <= 0 or not np.isfinite(cumulative_mult) or cumulative_mult <= 0:
        raise ValueError("AIR shape and cumulative multiplier must be finite and positive")
    f, alpha, big_k = air_f(n, alpha_div)
    eta_min = float(post[-1])
    target = float(post.sum()) if cumulative_mult == 1.0 else float(ctrl.sum()) * cumulative_mult - float(ctrl[:warm].sum())
    p = eta_min + (target - n * eta_min) / float(f.sum())
    if p <= eta_min:
        raise ValueError("AIR cumulative target is too small for fixed warmup and terminal")
    eta = eta_min + (p - eta_min) * f
    eta[-1] = eta_min
    path = np.concatenate([ctrl[:warm], eta])
    info = _info("air", ctrl, path, warm, p, eta_min, alpha, big_k)
    info.update(air_alpha_div=alpha_div, air_cumulative_mult=cumulative_mult)
    return [float(x) for x in path], info


def _tld_build(f: np.ndarray, s: int, m: float, p: float) -> np.ndarray:
    a = m + (p - m) * f
    out = a.copy()
    out[s:] = a[s:] * (a[s:] / a[s])  # tl-d's continuous s^2 rule: b * (b / b(start)), as elr_knob_paths
    return out


def air_tld_path(ctrl_angle, warm: int, start: int) -> tuple[list[float], dict]:
    """The ``air-tld`` cell: AIR's base with tl-d's late anneal from update ``start`` (speedrun_arm.tld_start(N)),
    (m, p) solved by nested bisection so that the last update is the control's terminal and the sum is the control's."""
    ctrl = np.asarray(ctrl_angle, np.float64)
    post = ctrl[warm:]
    n = len(post)
    f, alpha, big_k = air_f(n)
    s = start - warm
    if not 0 < s < n - 1:
        raise ValueError(f"anneal start {start} outside the post-warmup updates ({warm}..{warm + n - 1})")
    e_end, target = float(post[-1]), float(post.sum())

    def p_for(m: float) -> float:
        lo, hi = m, 50.0
        if not _tld_build(f, s, m, lo).sum() < target < _tld_build(f, s, m, hi).sum():
            raise ValueError(f"air-tld: no peak in [{lo}, {hi}] matches the control sum at base floor {m}")
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if _tld_build(f, s, m, mid).sum() < target else (lo, mid)
        return 0.5 * (lo + hi)

    def end_gap(m: float) -> float:
        return float(_tld_build(f, s, m, p_for(m))[-1]) - e_end

    lo, hi = 1e-6, 0.9 * target / n  # a base floor at the control's mean would leave no room for any peak
    if not end_gap(lo) < 0.0 < end_gap(hi):
        raise ValueError("air-tld: the terminal match has no root in the base floor bracket")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if end_gap(mid) < 0.0 else (lo, mid)
    m = 0.5 * (lo + hi)
    p = p_for(m)
    eta = _tld_build(f, s, m, p)
    eta[-1] = e_end  # the solved end equals it to bisection precision; the optimizer keeps the recipe's own value
    path = np.concatenate([ctrl[:warm], eta])
    info = _info("air-tld", ctrl, path, warm, p, e_end, alpha, big_k)
    info.update(air_base_floor=m, air_anneal_start=float(start), air_base_at_start=float(m + (p - m) * f[s]))
    return [float(x) for x in path], info


def _info(kind, ctrl, path, warm, p, eta_min, alpha, big_k) -> dict:
    return {
        "air_kind": kind,
        "air_p_over_peak": float(p),
        "air_eta_min": float(eta_min),
        "air_alpha": float(alpha),
        "air_K": float(big_k),
        "air_alpha_div": AIR_ALPHA_DIV,
        "air_cum_ctrl": float(ctrl.sum()),
        "air_cum_path": float(path.sum()),
        "air_cum_rel_diff": float(abs(path.sum() - ctrl.sum()) / ctrl.sum()),
        "air_post_warmup_mean": float(path[warm:].mean()),
        "air_warmup_steps": float(warm),
    }


def air_entry(
    kind: str, ctrl_angle, warm: int, start: int, alpha_div: float = AIR_ALPHA_DIV, cumulative_mult: float = 1.0
) -> dict:
    """An ``elr_table`` sequence entry (node elt's format): the matrix path, the recipe's own last value, the info."""
    if kind == "air":
        path, info = air_path(ctrl_angle, warm, alpha_div, cumulative_mult)
    elif kind == "air-tld":
        if alpha_div != AIR_ALPHA_DIV or cumulative_mult != 1.0:
            raise ValueError("Tuned parameters currently apply to the whole AIR path only")
        path, info = air_tld_path(ctrl_angle, warm, start)
    else:
        raise ValueError(f"AIR kind must be one of {AIR_KINDS}, got {kind!r}")
    return {"matrix": path, "recipe_last": True, "air": info}
