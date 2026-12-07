# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node hlw (the person's 2026-11-20 10:00 ruling): the WN head's logit multiplier c in closed form, from
quantities known before training. Pure Python (no JAX), so a GPU arm's parent can evaluate it before its child trains.

Notation. Logits z = c x W_head^T (g * n(h)), n(h) the final RMSNorm's output (RMS 1), g its learned gain (init 1),
W_head the head (init element RMS sigma0 = initializer_std x TRUNC_STD, initializer_std = 0.5/sqrt(d)). The
effective logit scale is E = c |W_head|_F |g|_2 (tdg/lgs's proxy); at init E0 = sigma0 sqrt(dV) sqrt(d). For random
alignment the per-token logit standard deviation is sigma_z = E / sqrt(dV), so E/E0 = sigma_z / (sigma0 sqrt(d)).

(1) E*, the loss side [derived]. A softmax over V outputs whose logits have spread sigma has entropy
    H = ln V - sigma^2 / 2 (Gaussian logits, valid while sigma < sqrt(2 ln V)). The logit spread that matches the data's
    conditional entropy H is sigma* = sqrt(2 (ln V - H)), so K = E*/E0 = sqrt(2 (ln V - H)) / (sigma0 sqrt(d)). With
    sigma0 = 0.5 TRUNC_STD / sqrt(d), K does not depend on width. H is the train cross-entropy the runs reach
    (H_REF, a pre-existing record: lgl's MuonC d512 train loss, 1.82; K moves by under 0.03 in log for H +/- 0.5).
    MuonC's AdamW head moves eta_h/sigma0 ~ 1 relative per step, so it reaches E* within ~100 steps and stays (r2623):
    E_MuonC(T) = K E0.
(2) E_WN(T), the gain side [derived, a-priori]. The WN head's norm is fixed, so only g moves; Adam moves each element
    by u eta_A(t) per step, u the drift fraction (mean update / RMS). With noise-dominated gradients Adam's update RMS
    is sqrt((1 - beta1)/(1 + beta1)) = 0.229 (beta1 0.9); taking that as the drift gives G = |g_T|/|g_0| =
    min(K, 1 + u S_A), S_A = sum_t eta_A(t) the Adam group's cumulative LR (known from the recipe's MoeHeuristic and
    its cosine schedule).
(3) c = E*/E_WN(T) = K / G, the WN end deficit at c = 1. Checks (not fits): the measured deficits MEASURED_DEFICIT.
    The plan's failure rule: off by more than 0.25 in |log c| at two or more of the five settings.
(4) Fallback, labelled fitted: log G = a + b log S_A, least squares on the four settings other than the held-out d768,
    with K from (1); evaluated at d768 only as a held-out prediction.

``training_c(setting)`` is the derived c if the derived law passes its checks, else the fitted fallback's c.
"""

from __future__ import annotations

import functools
import math

V = 16384
SEQ_LEN = 4096
TRUNC_STD = 0.9865796  # std of a standard normal truncated at +/-3 (model._init_weight)
H_REF = 1.82  # train CE the runs reach: lgl mc1 d512 (paloma 2.8540, train - paloma -1.0341; r2720)
BETA1 = 0.9
# MoeHeuristic (experiments/grug/fast_track/heuristic.py), copied so the parent of a GPU arm needs no JAX import;
# hlw.py's CPU law arm checks these against the launcher's built configs.
LR_COEFF, LR_TOKENS_EXP, LR_DIM_EXP, MAX_LR = 0.087571, -0.3461, -0.3448, 0.05
MIN_LR_RATIO, WARMUP = 0.05, 0.01
# setting -> (rung, hidden d, global batch, steps). The speedrun is the d512 rung at 3,030 steps.
SETTINGS: dict[str, tuple[str, int, int, int]] = {
    "speedrun": ("d512", 512, 128, 3030),
    "d512": ("d512", 512, 128, 10767),
    "d768": ("d768", 768, 128, 30389),
    "d1024": ("d1024", 1024, 256, 39210),
    "d1280": ("d1280", 1280, 1024, 20023),
}
# Measured MuonC / WN (c = 1) end logit-scale ratios (L170; speedrun tdg r2275 dlog_eff_end -0.79043).
MEASURED_DEFICIT = {
    "speedrun": math.exp(0.7904257112575501),
    "d512": 1.58,
    "d768": 1.36,
    "d1024": 1.30,
    "d1280": 1.67,
}
# Measured MuonC end E / E0 (checks of (1)): lgd r2784 mc2_k0 9.34770, lgl r2720 mc1 9.38678; log E0 = 7.26252.
MEASURED_MUONC_LOG_E_END = {"speedrun": 9.347697354543582, "d512": 9.386776500082714}
HELD_OUT = "d768"
FAIL_LOGC = 0.25
FAIL_COUNT = 2


def adam_lr(d: int, batch: int, steps: int) -> float:
    tpb = batch * SEQ_LEN
    return min(MAX_LR, LR_COEFF * float(steps * tpb) ** LR_TOKENS_EXP * d**LR_DIM_EXP * math.sqrt(tpb))


def schedule_sum(peak: float, steps: int) -> float:
    """sum_t eta(t) of levanter's cosine schedule: linear warmup over int(WARMUP T) steps, cosine to MIN_LR_RATIO."""
    warm = int(WARMUP * steps)
    total = 0.0
    for t in range(steps):
        if t < warm:
            total += peak * t / warm
        else:
            p = (t - warm) / (steps - warm)
            total += peak * (MIN_LR_RATIO + (1 - MIN_LR_RATIO) * 0.5 * (1 + math.cos(math.pi * p)))
    return total


@functools.lru_cache(maxsize=None)
def quantities(setting: str) -> dict:
    rung, d, batch, steps = SETTINGS[setting]
    return _quantities(rung, d, batch, steps)


@functools.lru_cache(maxsize=None)
def _quantities(rung: str, d: int, batch: int, steps: int) -> dict:
    lr = adam_lr(d, batch, steps)
    sigma0 = 0.5 / math.sqrt(d) * TRUNC_STD
    k = math.sqrt(2 * (math.log(V) - H_REF)) / (sigma0 * math.sqrt(d))
    log_e0 = math.log(sigma0 * math.sqrt(d * V) * math.sqrt(d))
    return {"rung": rung, "d": d, "batch": batch, "steps": steps, "adam_lr": lr, "S_A": schedule_sum(lr, steps),
            "sigma0": sigma0, "K": k, "log_E0": log_e0}  # fmt: skip


U_NOISE = math.sqrt((1 - BETA1) / (1 + BETA1))


def derived_c(setting: str) -> float:
    q = quantities(setting)
    return q["K"] / min(q["K"], 1 + U_NOISE * q["S_A"])


def fit_params(exclude: str = HELD_OUT) -> tuple[float, float]:
    """(a, b) of log G = a + b log S_A over the measured settings other than ``exclude``."""
    pts = []
    for s in SETTINGS:
        if s == exclude:
            continue
        q = quantities(s)
        pts.append((math.log(q["S_A"]), math.log(q["K"] / MEASURED_DEFICIT[s])))
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    return my - b * mx, b


def fitted_c(setting: str) -> float:
    a, b = fit_params()
    q = quantities(setting)
    return q["K"] / min(q["K"], math.exp(a) * q["S_A"] ** b)


def derived_errors() -> dict[str, float]:
    return {s: abs(math.log(derived_c(s) / MEASURED_DEFICIT[s])) for s in SETTINGS}


def derived_passes() -> bool:
    return sum(1 for e in derived_errors().values() if e > FAIL_LOGC) < FAIL_COUNT


def training_c(setting: str) -> float:
    """The c a law-c arm trains with: the derived law's if it passes its checks, else the fitted fallback's."""
    return derived_c(setting) if derived_passes() else fitted_c(setting)


def training_c_at(setting: str, steps: int) -> float:
    """``training_c`` for ``setting``'s width and batch at a horizon of ``steps`` updates (operator-optimizer,
    2026-12-06: an equal-wall-clock arm runs fewer steps with the whole recipe refitted to them, and the recipe's
    head constant is this closed form of the run's own summed Adam LR). The rule that picks derived vs fitted and the
    fit itself stay on the five registered settings; at the setting's own steps this is ``training_c(setting)``."""
    rung, d, batch, own = SETTINGS[setting]
    if int(steps) == own:
        return training_c(setting)
    if int(steps) < 1:
        raise ValueError(f"steps must be positive, got {steps}")
    q = _quantities(rung, d, batch, int(steps))
    if derived_passes():
        return q["K"] / min(q["K"], 1 + U_NOISE * q["S_A"])
    a, b = fit_params()
    return q["K"] / min(q["K"], math.exp(a) * q["S_A"] ** b)


def registration() -> dict:
    """Every prediction and check, as registered before any law-c arm trains."""
    a, b = fit_params()
    errs = derived_errors()
    out: dict = {"H_REF": H_REF, "U_NOISE": U_NOISE, "fit_a": a, "fit_b": b, "held_out": HELD_OUT,
                 "derived_passes": float(derived_passes()), "training_c_source": 0.0 if derived_passes() else 1.0,
                 "hlw_law_logc_abs_err_max_over_5": max(errs.values()),
                 "hlw_law_settings_over_0.25": float(sum(1 for e in errs.values() if e > FAIL_LOGC))}  # fmt: skip
    for s in SETTINGS:
        q = quantities(s)
        for k in ("adam_lr", "S_A", "K", "log_E0", "sigma0"):
            out[f"{s}/{k}"] = q[k]
        out[f"{s}/c_derived"] = derived_c(s)
        out[f"{s}/c_fitted"] = fitted_c(s)
        out[f"{s}/c_measured_deficit"] = MEASURED_DEFICIT[s]
        out[f"{s}/logc_err_derived"] = errs[s]
        out[f"{s}/logc_err_fitted"] = abs(math.log(fitted_c(s) / MEASURED_DEFICIT[s]))
        out[f"{s}/training_c"] = training_c(s)
        if s in MEASURED_MUONC_LOG_E_END:
            out[f"{s}/estar_log_err_vs_muonc_end"] = math.log(q["K"]) - (MEASURED_MUONC_LOG_E_END[s] - q["log_E0"])
    out["hlw_fitted_heldout_d768_logc_err"] = out[f"{HELD_OUT}/logc_err_fitted"]
    return out
