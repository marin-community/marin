# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read of belay-wn node gapr: the WN control minus frozen MuonC bar gap, pooled across blocks, at each setting, its
heterogeneity across blocks / hardware / commits, and the two-stage bar estimate of each measured candidate.

Input: ``gapr_ledger.jsonl`` beside this file, a snapshot of the ledger's ladder rows (gapr_snapshot.py), or the path
in GAPR_LEDGER. No store reads, no JAX: standard library only.

Roles (parsed from each row's command; flags/env that only add logging are ignored):
  control  nonsi-tld, --r0-mult x2.83, no other knob or ELR_* env (c = 1, recipe schedule)
  bar      muonc-tld, LR x1, aux decay 0.05, the rung's frozen matrix decay (FROZEN_BAR_WD), --mc-init-mult x2.83
  bar_x1   the same with the x1 start (labelled only; never pooled)
  other    every other WN-side row; its signature (variant + knobs) names a candidate
A setting is (rung, horizon N). A row counts only when it is complete: validation_loss present, its logged step count
equals any requested --num-steps, its eval read step is within 10 steps of N, and it is no smoke (--stop-after).

Pairs: same node (block), same setting, same seed, control and bar both present. When either side has rows on more
than one hardware, both sides are restricted to the common hardware (if any; else the pair is tagged mixed). Rows
duplicated across nodes (index reuse returns the same entry; TPU reruns are bitwise) are identified by (role,
setting, seed, loss to 1e-7); pairs that share a run are merged into one (their mean), so every pooled pair is an
independent seed draw.

Per setting: pooled mean, SD, naive SE and cluster-robust SE by block; one-way heterogeneity by block, hardware,
commit and grad-accum (Q with the pooled within-group variance, its F and chi^2 p, I^2); a DerSimonian-Laird
random-effects mean with tau, its DL and Hartung-Knapp SEs (the pooled SE used below is the larger of the two);
leave-one-block-out random-effects means.

Two-stage, per candidate (WN*, hlw, fh0.2, hyb-an, and every other WN signature with >= 2 in-block pairs): in-block
candidate minus WN control (hardware matched, per block and over all blocks) + the setting's random-effects gap;
SE = sqrt(SE_in^2 + SE_pool^2), the upper bound uses t with the in-block df. Beside it, the direct paired candidate
minus bar in the same cells. The planner's conditions (rules.md, two-stage judgement) are evaluated per block:
(2) setting heterogeneity p >= 0.05, (3) >= 4 in-block pairs, (4) estimate <= -0.002 with upper 95% < 0,
(5) the direct paired 95% CI contains the estimate and its mean is negative. A version with the pooled gap taken
without the candidate's own block (independent terms) is reported too.

    env JAX_PLATFORMS=cpu ARM_MODULE=experiments.belay_loop.gapr_read bash experiments/belay_loop/arm.sh cpu
"""

from __future__ import annotations

import json
import math
import os
import shlex
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
X283 = 2.8284271247461903
FROZEN_BAR_WD = {"d512": 0.2, "d768": 0.1, "d1024": 0.1, "d1280": 0.1}
WIN = -0.002
# env keys / values that only add logging or name the store
LOG_ENV = {"LAD_INDEX", "PSN_SLICE_NORMS", "KEEP_TRAIN_LOSS", "SOURCE_COMMIT", "LOOP_SPECTRUM_EVERY", "PSS_SLICE_STATS",
           "LOOP_PEX_STATS", "LOOP_HIDDEN_NORM_EVERY", "LOOP_ANGLE_EVERY", "LOOP_PROFILE_STEPS", "LOOP_PROFILE_START",
           "LOOP_KEEP_EVERY", "PSS_WAIT_H", "JAX_PLATFORMS"}  # fmt: skip
LOG_ENV_VALUES = {("ANGLE_PATH", "log")}
DIAG_ENV = {"LOOP_SPECTRUM_EVERY", "PSS_SLICE_STATS", "LOOP_PEX_STATS", "LOOP_PROFILE_STEPS", "LOOP_PROFILE_START",
            "LOOP_HIDDEN_NORM_EVERY", "LOOP_ANGLE_EVERY", "ANGLE_PATH"}  # fmt: skip
# flags that only add logging, or set where/how the run is placed, not what it trains
LOG_FLAGS = {"--dir-stats", "--step-stats", "--twin", "--max-step-s"}
DIAG_FLAGS = {"--dir-stats", "--step-stats"}
PLACEMENT_FLAGS = {"--rung", "--seed", "--num-steps", "--grad-accum"}
NAMED = ("wn_star", "hlw", "fh02", "hyb_an")


# ----------------------------------------------------------------------------------------------- special functions
def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-14:
            break
    return h


def betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def gammq(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x)."""
    if x <= 0.0:
        return 1.0
    if x < a + 1.0:
        s, term, n = 1.0 / a, 1.0 / a, a
        for _ in range(1000):
            n += 1.0
            term *= x / n
            s += term
            if abs(term) < abs(s) * 1e-15:
                break
        return 1.0 - s * math.exp(-x + a * math.log(x) - math.lgamma(a))
    tiny = 1e-300
    b = x + 1.0 - a
    c, d = 1.0 / tiny, 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = b + an / c
        c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_sf(x: float, k: float) -> float:
    return gammq(k / 2.0, x / 2.0)


def f_sf(f: float, d1: float, d2: float) -> float:
    if f <= 0:
        return 1.0
    return betai(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * f))


def t_two_sided_p(t: float, df: float) -> float:
    return betai(df / 2.0, 0.5, df / (df + t * t))


def t_q975(df: float) -> float:
    """Two-sided 95% t quantile by bisection."""
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_two_sided_p(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def self_check() -> dict:
    """Known values; raises if the special functions are wrong."""
    checks = {
        "chi2_sf(5,2)=exp(-2.5)": (chi2_sf(5.0, 2), math.exp(-2.5)),
        "chi2_sf(21.0261,12)=0.05": (chi2_sf(21.0261, 12), 0.05),
        "chi2_sf(3.8415,1)=0.05": (chi2_sf(3.8415, 1), 0.05),
        "t975(3)=3.18245": (t_q975(3), 3.18245),
        "t975(12)=2.17881": (t_q975(12), 2.17881),
        "t975(1e6)=1.95996": (t_q975(1e6), 1.95996),
        "F(t^2;1,7)=t_p": (f_sf(2.5**2, 1, 7), t_two_sided_p(2.5, 7)),
        "F_sf(2.7109,5,20)=0.05": (f_sf(2.7109, 5, 20), 0.05),
        "chi2_q(0.025,13)=5.0088": (chi2_quantile(0.025, 13), 5.0088),
        "chi2_q(0.975,4)=11.1433": (chi2_quantile(0.975, 4), 11.1433),
    }
    out = {}
    for name, (got, want) in checks.items():
        ok = abs(got - want) <= 2e-4 * max(1.0, abs(want))
        out[name] = {"got": got, "want": want, "ok": ok}
        if not ok:
            raise SystemExit(f"[gapr] special-function self-check failed: {name}: {got} vs {want}")
    try:  # cross-check against scipy when the venv has it (log only)
        from scipy import stats as ss  # type: ignore

        out["scipy_chi2_sf(11.3,12)"] = {"got": chi2_sf(11.3, 12), "want": float(ss.chi2.sf(11.3, 12))}
        out["scipy_f_sf(1.3,12,38)"] = {"got": f_sf(1.3, 12, 38), "want": float(ss.f.sf(1.3, 12, 38))}
    except Exception as e:  # noqa: BLE001
        out["scipy"] = f"not available: {type(e).__name__}"
    return out


# ------------------------------------------------------------------------------------------------- row parsing
def parse_command(cmd: str) -> dict | None:
    try:
        t = shlex.split(cmd)
    except ValueError:
        return None
    if "ladder" not in t or "bash" not in t:
        return None
    env = {}
    for x in t[: t.index("bash")]:
        if "=" in x and not x.startswith("-"):
            k, v = x.split("=", 1)
            env[k] = v
    flags: dict = {}
    rest = t[t.index("ladder") + 1 :]
    i = 0
    while i < len(rest):
        x = rest[i]
        if x.startswith("--") and len(x) > 2:
            if i + 1 < len(rest) and not rest[i + 1].startswith("--"):
                flags[x] = rest[i + 1]
                i += 2
                continue
            flags[x] = True
        i += 1
    return {"env": env, "flags": flags, "mode": t[t.index("ladder") - 1]}


def _f(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _close(a, b, tol=1e-6) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def classify(row: dict) -> dict:
    """-> {"ok": bool, "why": str, ...}: role, setting, seed, loss, hardware, signature."""
    p = parse_command(row.get("command") or "")
    if p is None:
        return {"ok": False, "why": "not a ladder command"}
    env, flags, m = p["env"], p["flags"], row.get("metrics") or {}
    rung, variant = flags.get("--rung"), flags.get("--variant")
    if not isinstance(rung, str) or not isinstance(variant, str):
        return {"ok": False, "why": "no rung/variant"}
    if "--stop-after" in flags or "--smoke-eval" in flags:
        return {"ok": False, "why": "smoke"}
    loss = _f(m.get("validation_loss"))
    steps = _f(m.get("steps"))
    if loss is None or not math.isfinite(loss):
        return {"ok": False, "why": "no validation_loss"}
    if steps is None:
        return {"ok": False, "why": "no logged steps"}
    if "--num-steps" in flags and _f(flags["--num-steps"]) != steps:
        return {"ok": False, "why": "steps differ from requested"}
    rs = _f(m.get("effective_logit_scale_read_step"))
    if rs is not None and rs < steps - 10:
        return {"ok": False, "why": "read step short of N"}
    seed = _f(flags.get("--seed", m.get("seed")))
    if seed is None:
        return {"ok": False, "why": "no seed"}
    ga = int(_f(flags.get("--grad-accum")) or _f(m.get("grad_accum_microbatches")) or 1)
    knob_env = {k: v for k, v in env.items() if k not in LOG_ENV and (k, v) not in LOG_ENV_VALUES}
    diag = any(k in DIAG_ENV for k in env) or any(f in DIAG_FLAGS for f in flags)
    knobs = {k: v for k, v in flags.items() if k not in PLACEMENT_FLAGS and k not in LOG_FLAGS and k != "--variant"}
    # neutral settings of knobs
    for k in ("--lr-mult", "--radial-lr-mult", "--rho-lr-mult"):
        if k in knobs and _close(_f(knobs[k]), 1.0):
            knobs.pop(k)
    base = {"ok": True, "setting": f"{rung}_n{int(steps)}", "rung": rung, "steps": int(steps), "seed": int(seed),
            "loss": loss, "hw": str(row.get("hardware") or row.get("pool") or "?"), "commit": (row.get("commit") or "")[:9],
            "ga": ga, "diag": diag, "node": row.get("node"), "id": row.get("id"),
            "first_copy": m.get("first_copy_in_index"), "flags": row.get("flags") or [],
            "tps": _f(m.get("tokens_per_second")), "radius_ratio": _f(m.get("radius_ratio")),
            "hidden_norm_total": _f(m.get("hidden_norm_total"))}  # fmt: skip
    if variant == "muonc-tld":
        init = _f(knobs.pop("--mc-init-mult", None))
        if init is None:
            init = _f(m.get("mc_init_mult")) or 1.0
        wd, aux = _f(knobs.pop("--matrix-wd", None)), _f(knobs.pop("--aux-wd", None))
        lr_ok = "--lr-mult" not in knobs
        frozen = (not knob_env and not knobs and lr_ok and _close(wd, FROZEN_BAR_WD.get(rung, -1))
                  and _close(aux, 0.05))  # fmt: skip
        if frozen and _close(init, X283):
            return {**base, "role": "bar"}
        if frozen and _close(init, 1.0):
            return {**base, "role": "bar_x1"}
        return {"ok": False, "why": "other MuonC"}
    if not (variant.startswith("nonsi") or variant.startswith("hyb")):
        return {"ok": False, "why": "other optimizer"}
    r0 = _f(knobs.pop("--r0-mult", None))
    if not _close(r0, X283):
        return {"ok": False, "why": "WN start not x2.83"}
    if variant.startswith("hyb") and _close(_f(knobs.get("--aux-wd")), 0.05):
        knobs.pop("--aux-wd")
    if variant == "nonsi-tld" and not knobs and not knob_env:
        return {**base, "role": "control"}
    sig = " ".join([variant] + [f"{k}={v}" for k, v in sorted(knob_env.items())]
                   + [f"{k}={v}" if v is not True else k for k, v in sorted(knobs.items())])  # fmt: skip
    name = None
    if not knobs:
        if variant.startswith("nonsi-tld-hlw-") and knob_env == {"ELR_FH": "0.2"}:
            name = "wn_star"
        elif variant.startswith("nonsi-tld-hlw-") and not knob_env:
            name = "hlw"
        elif variant == "nonsi-tld" and knob_env == {"ELR_FH": "0.2"}:
            name = "fh02"
        elif variant == "hyb-an" and not knob_env:
            name = "hyb_an"
    return {**base, "role": "other", "sig": sig, "name": name}


# ------------------------------------------------------------------------------------------------- statistics
def describe(x: list[float]) -> dict:
    out: dict = {"n": len(x)}
    if x:
        out["mean"] = statistics.fmean(x)
    if len(x) > 1:
        sd = statistics.stdev(x)
        se = sd / math.sqrt(len(x))
        h = t_q975(len(x) - 1) * se
        out.update(sd=sd, se=se, lo95=out["mean"] - h, hi95=out["mean"] + h, wins=sum(v < 0 for v in x))
    return out


def cluster_se(vals: list[float], groups: list[str]) -> float | None:
    """CR1 cluster-robust SE of the mean."""
    n, g = len(vals), len(set(groups))
    if g < 2:
        return None
    mu = statistics.fmean(vals)
    s: dict = defaultdict(float)
    for v, k in zip(vals, groups):
        s[k] += v - mu
    return math.sqrt(sum(x * x for x in s.values()) * g / (g - 1)) / n


def heterogeneity(vals: list[float], groups: list[str]) -> dict:
    by: dict = defaultdict(list)
    for v, k in zip(vals, groups):
        by[k].append(v)
    k, n = len(by), len(vals)
    out: dict = {"groups": k, "n": n,
                 "group_means": {g: {"n": len(v), "mean": statistics.fmean(v)} for g, v in sorted(by.items())}}  # fmt: skip
    if k < 2:
        return out
    mu = statistics.fmean(vals)
    ssw = sum((x - statistics.fmean(v)) ** 2 for v in by.values() for x in v)
    dfw = n - k
    out["df"] = k - 1
    out["df_within"] = dfw
    if dfw <= 0 or ssw <= 0:
        return out
    s2 = ssw / dfw
    q = sum(len(v) * (statistics.fmean(v) - mu) ** 2 for v in by.values()) / s2
    f = q / (k - 1)
    out.update(s_within=math.sqrt(s2), Q=q, F=f, p_F=f_sf(f, k - 1, dfw), p_chi2=chi2_sf(q, k - 1),
               I2=max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0)  # fmt: skip
    # j13106's convention: the variance from all pairs' SD
    s2t = statistics.variance(vals)
    qt = sum(len(v) * (statistics.fmean(v) - mu) ** 2 for v in by.values()) / s2t
    out.update(Q_total_sd=qt, p_chi2_total_sd=chi2_sf(qt, k - 1))
    # DerSimonian-Laird random effects on group means, within variance s2 / n_g
    w = {g: len(v) / s2 for g, v in by.items()}
    m = {g: statistics.fmean(v) for g, v in by.items()}
    sw, sw2 = sum(w.values()), sum(x * x for x in w.values())
    tau2 = max(0.0, (q - (k - 1)) / (sw - sw2 / sw))
    ws = {g: 1.0 / (1.0 / w[g] + tau2) for g in by}
    mu_re = sum(ws[g] * m[g] for g in by) / sum(ws.values())
    se_dl = math.sqrt(1.0 / sum(ws.values()))
    se_hk = math.sqrt(sum(ws[g] * (m[g] - mu_re) ** 2 for g in by) / ((k - 1) * sum(ws.values())))
    se = max(se_dl, se_hk)
    h = t_q975(k - 1) * se
    out.update(tau=math.sqrt(tau2), re_mean=mu_re, re_se_dl=se_dl, re_se_hk=se_hk, re_se=se, re_lo95=mu_re - h,
               re_hi95=mu_re + h)  # fmt: skip
    return out


def chi2_quantile(q: float, k: float) -> float:
    """x with P(chi2_k <= x) = q, by bisection."""
    lo, hi = 0.0, 10.0 * k + 100.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 1.0 - chi2_sf(mid, k) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def q_gen(m: list[float], v: list[float], tau2: float) -> float:
    w = [1.0 / (vi + tau2) for vi in v]
    mu = sum(wi * mi for wi, mi in zip(w, m)) / sum(w)
    return sum(wi * (mi - mu) ** 2 for wi, mi in zip(w, m))


def q_profile_tau(vals: list[float], groups: list[str]) -> dict:
    """Q-profile 95% CI for tau (Viechtbauer 2007) on block means, block variance = pooled within var / n_b."""
    h = heterogeneity(vals, groups)
    if "s_within" not in h:
        return {}
    s2 = h["s_within"] ** 2
    m = [g["mean"] for g in h["group_means"].values()]
    v = [s2 / g["n"] for g in h["group_means"].values()]
    k = len(m)

    def solve(target: float) -> float:
        if q_gen(m, v, 0.0) <= target:
            return 0.0
        lo, hi = 0.0, 1.0
        while q_gen(m, v, hi) > target:
            hi *= 4.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if q_gen(m, v, mid) > target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    return {"tau_lo95": math.sqrt(solve(chi2_quantile(0.975, k - 1))),
            "tau_hi95": math.sqrt(solve(chi2_quantile(0.025, k - 1))), "k": k}


def loo_prediction_check(vals: list[float], groups: list[str]) -> dict:
    """REV j13142 (b)-(c): per block, the RE gap without that block and the 95% prediction interval for that block's
    observed mean: mu_-b +- t_{k-2} sqrt(tau_-b^2 + SE_-b^2 + s_w^2 / n_b)."""
    h = heterogeneity(vals, groups)
    if "s_within" not in h or h["groups"] < 3:
        return {}
    s2 = h["s_within"] ** 2
    out = {}
    for b, g in h["group_means"].items():
        rv = [x for x, gg in zip(vals, groups) if gg != b]
        rg = [gg for gg in groups if gg != b]
        hb = heterogeneity(rv, rg)
        if "re_mean" not in hb:
            continue
        k = hb["groups"]
        half = t_q975(max(k - 2, 1)) * math.sqrt(hb["tau"] ** 2 + hb["re_se"] ** 2 + s2 / g["n"])
        out[b] = {"n": g["n"], "block_mean": g["mean"], "loo_re_mean": hb["re_mean"], "loo_tau": hb["tau"],
                  "pi_lo": hb["re_mean"] - half, "pi_hi": hb["re_mean"] + half,
                  "inside": hb["re_mean"] - half <= g["mean"] <= hb["re_mean"] + half}  # fmt: skip
    return out


def re_mean(vals: list[float], groups: list[str]) -> tuple[float, float] | None:
    """Random-effects (mean, SE); with one block or no within df, the plain mean and SE."""
    h = heterogeneity(vals, groups)
    if "re_mean" in h:
        return h["re_mean"], h["re_se"]
    d = describe(vals)
    return (d["mean"], d["se"]) if "se" in d else None


# ------------------------------------------------------------------------------------------------- pairing
def ident(c: dict, role: str) -> tuple:
    return (role, c["setting"], c["seed"], round(c["loss"], 7))


def matched(a: list[dict], b: list[dict]) -> tuple[list[dict], list[dict], str]:
    common = sorted({x["hw"] for x in a} & {x["hw"] for x in b})
    if common:
        return [x for x in a if x["hw"] in common], [x for x in b if x["hw"] in common], "+".join(common)
    return a, b, "mixed:" + "/".join(sorted({x["hw"] for x in a})) + "|" + "/".join(sorted({x["hw"] for x in b}))


def make_pair(cell_a: list[dict], cell_b: list[dict], role_a: str, role_b: str) -> dict:
    a, b, hw = matched(cell_a, cell_b)
    ca, cb = {x["commit"] for x in a}, {x["commit"] for x in b}
    return {"node": a[0]["node"], "setting": a[0]["setting"], "seed": a[0]["seed"],
            "diff": statistics.fmean(x["loss"] for x in a) - statistics.fmean(x["loss"] for x in b),
            "a_loss": statistics.fmean(x["loss"] for x in a), "b_loss": statistics.fmean(x["loss"] for x in b),
            "hw": hw, "ga": "+".join(sorted({str(x["ga"]) for x in a + b})),
            "commit": next(iter(ca)) if ca == cb and len(ca) == 1 else "mixed",
            "diag": any(x["diag"] for x in a + b), "ids": sorted(x["id"] for x in a + b),
            "idents": {ident(x, role_a) for x in a} | {ident(x, role_b) for x in b},
            "ledger_flags": sorted({str(f) for x in a + b for f in x["flags"]})}  # fmt: skip


def merge_shared(pairs: list[dict]) -> list[dict]:
    """Union pairs that share a run (same identity); each component becomes one pair (mean diff)."""
    parent = list(range(len(pairs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict = {}
    for i, p in enumerate(pairs):
        for k in p["idents"]:
            if k in owner:
                parent[find(i)] = find(owner[k])
            else:
                owner[k] = i
    comp: dict = defaultdict(list)
    for i in range(len(pairs)):
        comp[find(i)].append(pairs[i])
    out = []
    for members in comp.values():
        members.sort(key=lambda p: p["ids"][0])
        first = members[0]
        merged = {**first, "diff": statistics.fmean(p["diff"] for p in members), "merged": len(members),
                  "merged_nodes": sorted({p["node"] for p in members}),
                  "ids": sorted({i for p in members for i in p["ids"]})}  # fmt: skip
        if len({p["hw"] for p in members}) > 1:
            merged["hw"] = "mixed:" + "/".join(sorted({p["hw"] for p in members}))
        if len({p["commit"] for p in members}) > 1:
            merged["commit"] = "mixed"
        out.append(merged)
    return sorted(out, key=lambda p: (p["setting"], p["node"], p["seed"]))


def cross_pairs(s: str, cells: dict, ra: str, rb: str, used: set) -> list[dict]:
    """Same-seed, same-hardware pairs across nodes, from rows not used in any same-node pair (labelled)."""
    a: dict = defaultdict(list)
    b: dict = defaultdict(list)
    for k, v in cells.items():
        if k[0] != s:
            continue
        for x in v.get(ra, []):
            if x["id"] not in used:
                a[(x["seed"], x["hw"])].append(x)
        for x in v.get(rb, []):
            if x["id"] not in used:
                b[(x["seed"], x["hw"])].append(x)
    out = []
    for key in sorted(a.keys() & b.keys()):
        p = make_pair(a[key], b[key], ra, rb)
        p["node"] = ("x:" + "+".join(sorted({x["node"] for x in a[key]})) + "|"
                     + "+".join(sorted({x["node"] for x in b[key]})))  # fmt: skip
        p["xnode"] = True
        out.append(p)
    return out


def setting_read(pairs: list[dict]) -> dict:
    vals = [p["diff"] for p in pairs]
    blocks = [p["node"] for p in pairs]
    out = {"pooled": describe(vals), "cluster_se_by_block": cluster_se(vals, blocks),
           "blocks": sorted(set(blocks)),
           "by_block": heterogeneity(vals, blocks),
           "by_hardware": heterogeneity(vals, [p["hw"] for p in pairs]),
           "by_commit": heterogeneity(vals, [p["commit"] for p in pairs]),
           "by_grad_accum": heterogeneity(vals, [p["ga"] for p in pairs])}  # fmt: skip
    clean = [p for p in pairs if not p["diag"] and not p["hw"].startswith("mixed")]
    out["clean_no_diag_no_mixed"] = {"pooled": describe([p["diff"] for p in clean]),
                                     "by_block": heterogeneity([p["diff"] for p in clean], [p["node"] for p in clean])}
    out["tau_q_profile"] = q_profile_tau(vals, blocks)
    out["loo_prediction"] = loo_prediction_check(vals, blocks)
    out["tau_q_profile_by_hardware"] = q_profile_tau(vals, [p["hw"] for p in pairs])
    loo = {}
    if len(set(blocks)) > 2:
        full = out["by_block"].get("re_mean", out["pooled"].get("mean"))
        for b in sorted(set(blocks)):
            r = re_mean([v for v, g in zip(vals, blocks) if g != b], [g for g in blocks if g != b])
            if r:
                loo[b] = {"re_mean": r[0], "shift": r[0] - full}
        out["leave_one_block_out"] = loo
        out["loo_max_abs_shift"] = max((abs(v["shift"]) for v in loo.values()), default=None)
    return out


def two_stage(cand_cells: dict, ctrl_cells: dict, bar_cells: dict, setting: str, gap_pairs: list[dict],
              het_p: float | None, cross_c: list[dict] = (), cross_b: list[dict] = (),
              gap_pairs_combined: list[dict] = (), het_p_combined: float | None = None) -> dict:
    """cand_cells / ctrl_cells / bar_cells: (node, seed) -> rows at this setting. cross_c / cross_b: the candidate's
    cross-node pairs against controls / bars (labelled 'with_cross_node' estimates only)."""
    pairs_c = merge_shared([make_pair(cand_cells[k], ctrl_cells[k], "cand", "control")
                            for k in sorted(cand_cells) if k in ctrl_cells])
    pairs_b = {k: make_pair(cand_cells[k], bar_cells[k], "cand", "bar") for k in sorted(cand_cells) if k in bar_cells}
    if not pairs_c and not cross_c:
        return {}
    gvals, gblocks = [p["diff"] for p in gap_pairs], [p["node"] for p in gap_pairs]
    pool = re_mean(gvals, gblocks) if gap_pairs else None
    out: dict = {"blocks": {}, "pooled_gap": {"mean": pool[0], "se": pool[1]} if pool else None}

    def assess(d_in: dict, direct: dict, pool_ms: tuple[float, float] | None, het: float | None = het_p) -> dict:
        if pool_ms is None or "se" not in d_in:
            return {}
        est = d_in["mean"] + pool_ms[0]
        se = math.sqrt(d_in["se"] ** 2 + pool_ms[1] ** 2)
        hi = est + t_q975(d_in["n"] - 1) * se
        res = {"estimate": est, "se": se, "hi95": hi, "lo95": est - t_q975(d_in["n"] - 1) * se}
        res["cond2_heterogeneity_p_ge_0.05"] = het is not None and het >= 0.05
        res["cond3_ge4_inblock"] = d_in["n"] >= 4
        res["cond4_est_le_-0.002_hi_lt_0"] = est <= WIN + 1e-12 and hi < 0
        res["cond5_direct_ci_contains_and_negative"] = ("lo95" in direct and direct["lo95"] <= est <= direct["hi95"]
                                                        and direct["mean"] < 0)  # fmt: skip
        res["counts"] = all(res[k] for k in res if k.startswith("cond"))
        return res

    by_block: dict = defaultdict(list)
    for p in pairs_c:
        by_block[p["node"]].append(p)
    for b, ps in sorted(by_block.items()):
        d_in = describe([p["diff"] for p in ps])
        direct = describe([pairs_b[(b, p["seed"])]["diff"] for p in ps if (b, p["seed"]) in pairs_b])
        rest = [p for p in gap_pairs if p["node"] != b]
        pool_x = re_mean([p["diff"] for p in rest], [p["node"] for p in rest]) if rest else None
        out["blocks"][b] = {"seeds": [p["seed"] for p in ps], "hw": sorted({p["hw"] for p in ps}),
                            "commits": sorted({p["commit"] for p in ps}), "minus_control": d_in,
                            "direct_minus_bar": direct,
                            "has_own_gap_pairs": any(p["node"] == b for p in gap_pairs),
                            "two_stage": assess(d_in, direct, pool),
                            "two_stage_pool_without_block": assess(d_in, direct, pool_x)}  # fmt: skip
    vals = [p["diff"] for p in pairs_c]
    d_all = describe(vals)
    cse = cluster_se(vals, [p["node"] for p in pairs_c])
    if cse is not None and "se" in d_all:
        d_all["se"] = max(d_all["se"], cse)
    direct_all = describe([pb["diff"] for pb in pairs_b.values()])
    out["all_blocks"] = {"minus_control": d_all, "direct_minus_bar": direct_all, "two_stage": assess(d_all, direct_all, pool)}
    if cross_c or cross_b:  # labelled: same-node pairs plus cross-node same-seed same-hardware pairs
        pc = merge_shared(list(pairs_c) + list(cross_c))
        v = [p["diff"] for p in pc]
        d_x = describe(v)
        cse = cluster_se(v, [p["node"] for p in pc])
        if cse is not None and "se" in d_x:
            d_x["se"] = max(d_x["se"], cse)
        dir_x = describe([pb["diff"] for pb in list(pairs_b.values()) + list(cross_b)])
        gc = list(gap_pairs_combined)
        pool_c = re_mean([p["diff"] for p in gc], [p["node"] for p in gc]) if gc else None
        out["all_blocks_with_cross_node"] = {"minus_control": d_x, "direct_minus_bar": dir_x,
                                             "pooled_gap_combined": {"mean": pool_c[0], "se": pool_c[1]} if pool_c else None,
                                             "two_stage": assess(d_x, dir_x, pool_c, het_p_combined),
                                             "cross_node_pairs": [{k: p[k] for k in ("node", "seed", "diff", "hw", "ids")}
                                                                  for p in list(cross_c) + list(cross_b)]}  # fmt: skip
    return out


# ------------------------------------------------------------------------------------------------- main
def progress(frac: float, metrics: dict) -> None:
    rd = os.environ.get("LOOP_RUN_DIR")
    if rd:
        with open(os.path.join(rd, "progress.jsonl"), "a") as f:
            f.write(json.dumps({"fraction": frac, "metrics": metrics}) + "\n")


def main() -> None:
    path = os.environ.get("GAPR_LEDGER", os.path.join(HERE, "gapr_ledger.jsonl"))
    rows = [json.loads(line) for line in open(path)]
    meta_path = path.replace(".jsonl", ".meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    checks = self_check()
    print(f"[gapr] {len(rows)} snapshot rows from {path} ({meta.get('taken_at_utc')}); self-check ok", flush=True)
    progress(0.1, {"rows": len(rows)})
    excluded: dict = defaultdict(int)
    cls = []
    pending: dict = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r.get("status") != "done":
            c = classify({**r, "metrics": {**(r.get("metrics") or {}), "validation_loss": 0.0, "steps": _flag_steps(r)}})
            if c.get("ok") and c["role"] in ("control", "bar"):
                pending[c["setting"]][f"{r.get('node')}:{c['role']}"] += 1
            continue
        c = classify(r)
        if not c["ok"]:
            excluded[c["why"]] += 1
            continue
        cls.append(c)
    cells: dict = defaultdict(lambda: defaultdict(list))  # (setting, node, seed) -> role/sig -> rows
    for c in cls:
        key = c["role"] if c["role"] != "other" else "other:" + c["sig"]
        cells[(c["setting"], c["node"], c["seed"])][key].append(c)
    settings = sorted({k[0] for k in cells})
    report: dict = {"snapshot": meta, "self_check": checks, "excluded": dict(excluded), "settings": {},
                    "pending_control_bar_rows": {s: dict(v) for s, v in pending.items()}}  # fmt: skip
    metrics: dict = {}
    state: dict = {}
    for s in settings:
        raw = [make_pair(v["control"], v["bar"], "control", "bar") for k, v in sorted(cells.items())
               if k[0] == s and "control" in v and "bar" in v]  # fmt: skip
        raw_x1 = [make_pair(v["control"], v["bar_x1"], "control", "bar_x1") for k, v in sorted(cells.items())
                  if k[0] == s and "control" in v and "bar_x1" in v]  # fmt: skip
        used = {i for p in raw for i in p["ids"]}
        xraw = cross_pairs(s, cells, "control", "bar", used)
        if not raw and not raw_x1 and not xraw:
            continue
        pairs = merge_shared(raw)
        sr: dict = {"raw_pairs": len(raw), "independent_pairs": len(pairs)}
        combined: list[dict] = []
        het_p_comb = None
        if xraw:  # labelled: same-seed same-hardware control/bar pairs across nodes, from runs no same-node pair used
            xp = merge_shared(xraw)
            combined = merge_shared(raw + xraw)
            cr = setting_read(combined)
            het_p_comb = cr["by_block"].get("p_F")
            sr["cross_node"] = {"pairs": [{k: p[k] for k in ("node", "seed", "diff", "a_loss", "b_loss", "hw", "commit", "ids")}
                                          for p in xp],
                                "pooled": describe([p["diff"] for p in xp]),
                                "combined_with_same_node": {k: cr[k] for k in ("pooled", "cluster_se_by_block", "blocks",
                                                                              "by_block", "by_hardware", "by_commit")}}  # fmt: skip
        if pairs:
            sr.update(setting_read(pairs))
            sr["pairs"] = [{k: p[k] for k in ("node", "seed", "diff", "a_loss", "b_loss", "hw", "ga", "commit", "diag",
                                              "ids", "merged", "ledger_flags")} for p in pairs]  # fmt: skip
        if raw_x1:
            px1 = merge_shared(raw_x1)
            sr["labelled_bar_x1"] = {"pooled": describe([p["diff"] for p in px1]),
                                     "by_block": heterogeneity([p["diff"] for p in px1], [p["node"] for p in px1])}
        het_p = sr.get("by_block", {}).get("p_F")
        # candidates
        cand: dict = {}
        ctrl_cells = {(k[1], k[2]): v["control"] for k, v in cells.items() if k[0] == s and "control" in v}
        bar_cells = {(k[1], k[2]): v["bar"] for k, v in cells.items() if k[0] == s and "bar" in v}
        sigs = sorted({key for k, v in cells.items() if k[0] == s for key in v if key.startswith("other:")})
        for sig in sigs:
            cc = {(k[1], k[2]): v[sig] for k, v in cells.items() if k[0] == s and sig in v}
            cand_used = {x["id"] for k, v in cc.items() if k in ctrl_cells for x in v} | {
                x["id"] for k, v in ctrl_cells.items() if k in cc for x in v}
            xc = cross_pairs(s, cells, sig, "control", cand_used)
            cand_used_b = {x["id"] for k, v in cc.items() if k in bar_cells for x in v} | {
                x["id"] for k, v in bar_cells.items() if k in cc for x in v}
            xb = cross_pairs(s, cells, sig, "bar", cand_used_b)
            ts = two_stage(cc, ctrl_cells, bar_cells, s, pairs, het_p, xc, xb, combined or pairs,
                           het_p_comb if combined else het_p)
            n_x = ts.get("all_blocks_with_cross_node", {}).get("minus_control", {}).get("n", 0) if ts else 0
            if not ts or max(ts["all_blocks"]["minus_control"]["n"], n_x) < 2:
                continue
            name = next(iter(cc.values()))[0]["name"]
            ts["name"] = name
            cand[sig[len("other:"):]] = ts
        sr["candidates"] = cand
        report["settings"][s] = sr
        # metrics
        pre = s
        if pairs:
            bb = sr["by_block"]
            for k in ("mean", "sd", "se", "n"):
                if k in sr["pooled"]:
                    metrics[f"{pre}_gap_{k}"] = float(sr["pooled"][k])
            if sr["cluster_se_by_block"] is not None:
                metrics[f"{pre}_gap_cluster_se"] = sr["cluster_se_by_block"]
            metrics[f"{pre}_gap_blocks"] = float(bb["groups"])
            for k, name in (("re_mean", "gap_re_mean"), ("re_se", "gap_re_se"), ("tau", "gap_tau"), ("Q", "gap_Q"),
                            ("I2", "gap_I2"), ("p_F", "gap_heterogeneity_p"), ("p_chi2", "gap_heterogeneity_p_chi2"),
                            ("p_chi2_total_sd", "gap_heterogeneity_p_chi2_total_sd")):  # fmt: skip
                if k in bb:
                    metrics[f"{pre}_{name}"] = float(bb[k])
            for grp in ("by_hardware", "by_commit", "by_grad_accum"):
                if "p_F" in sr[grp]:
                    metrics[f"{pre}_gap_{grp}_p"] = float(sr[grp]["p_F"])
                    metrics[f"{pre}_gap_{grp}_groups"] = float(sr[grp]["groups"])
            tq = sr.get("tau_q_profile") or {}
            if "tau_hi95" in tq:
                metrics[f"{pre}_gap_tau_hi95_qprofile"] = tq["tau_hi95"]
                metrics[f"{pre}_gap_tau_lo95_qprofile"] = tq["tau_lo95"]
            th = sr.get("tau_q_profile_by_hardware") or {}
            if "tau_hi95" in th:
                metrics[f"{pre}_gap_tau_hi95_qprofile_by_hardware"] = th["tau_hi95"]
            lp = sr.get("loo_prediction") or {}
            if lp:
                metrics[f"{pre}_gap_blocks_outside_loo_pi"] = float(sum(not x["inside"] for x in lp.values()))
                metrics[f"{pre}_gap_blocks_checked_loo_pi"] = float(len(lp))
            if "tau_hi95" in tq and lp:
                metrics[f"{pre}_gap_usable_two_stage_rev_j13142"] = float(
                    tq["tau_hi95"] <= 0.001 and all(x["inside"] for x in lp.values()))
            if sr.get("loo_max_abs_shift") is not None:
                metrics[f"{pre}_gap_loo_max_shift"] = float(sr["loo_max_abs_shift"])
            state[f"{pre}"] = {
                "control_tokens_per_second_mean": _mean([c["tps"] for c in cls if c["setting"] == s and c["role"] == "control"]),
                "bar_tokens_per_second_mean": _mean([c["tps"] for c in cls if c["setting"] == s and c["role"] == "bar"]),
                "control_radius_ratio_mean": _mean([c["radius_ratio"] for c in cls if c["setting"] == s and c["role"] == "control"]),
                "control_hidden_norm_total_mean": _mean([c["hidden_norm_total"] for c in cls if c["setting"] == s and c["role"] == "control"]),
                "bar_hidden_norm_total_mean": _mean([c["hidden_norm_total"] for c in cls if c["setting"] == s and c["role"] == "bar"]),
            }  # fmt: skip
        if "cross_node" in sr:
            xn = sr["cross_node"]
            metrics[f"{pre}_xnode_gap_n"] = float(xn["pooled"]["n"])
            if "mean" in xn["pooled"]:
                metrics[f"{pre}_xnode_gap_mean"] = xn["pooled"]["mean"]
            cb = xn["combined_with_same_node"]
            metrics[f"{pre}_combined_gap_n"] = float(cb["pooled"]["n"])
            if "mean" in cb["pooled"]:
                metrics[f"{pre}_combined_gap_mean"] = cb["pooled"]["mean"]
            for k, name in (("re_mean", "combined_gap_re_mean"), ("re_se", "combined_gap_re_se"), ("tau", "combined_gap_tau"),
                            ("p_F", "combined_gap_heterogeneity_p"), ("groups", "combined_gap_blocks")):  # fmt: skip
                if k in cb["by_block"]:
                    metrics[f"{pre}_{name}"] = float(cb["by_block"][k])
        for sig, ts in cand.items():
            if ts["name"] not in NAMED:
                continue
            ax = ts.get("all_blocks_with_cross_node")
            if ax and ax["two_stage"]:
                metrics[f"{pre}_{ts['name']}_xnode_two_stage"] = ax["two_stage"]["estimate"]
                metrics[f"{pre}_{ts['name']}_xnode_two_stage_hi95"] = ax["two_stage"]["hi95"]
            if ax and "mean" in ax["direct_minus_bar"]:
                metrics[f"{pre}_{ts['name']}_xnode_direct_minus_bar_mean"] = ax["direct_minus_bar"]["mean"]
                metrics[f"{pre}_{ts['name']}_xnode_direct_minus_bar_n"] = float(ax["direct_minus_bar"]["n"])
            a = ts["all_blocks"]
            nm = f"{pre}_{ts['name']}"
            if "mean" in a["minus_control"]:
                metrics[f"{nm}_minus_control_mean"] = a["minus_control"]["mean"]
                metrics[f"{nm}_minus_control_n"] = float(a["minus_control"]["n"])
            if "mean" in a["direct_minus_bar"]:
                metrics[f"{nm}_direct_minus_bar_mean"] = a["direct_minus_bar"]["mean"]
                metrics[f"{nm}_direct_minus_bar_n"] = float(a["direct_minus_bar"]["n"])
            if a["two_stage"]:
                metrics[f"{nm}_two_stage"] = a["two_stage"]["estimate"]
                metrics[f"{nm}_two_stage_hi95"] = a["two_stage"]["hi95"]
                metrics[f"{nm}_two_stage_counts_any_block"] = float(any(
                    b["two_stage"].get("counts") for b in ts["blocks"].values()))  # fmt: skip
    progress(0.9, {"settings": len(report["settings"])})
    # the node's prediction metric: the d512 ladder rung at its default horizon
    if "d512_n10767_gap_heterogeneity_p" not in metrics:
        print("[gapr] no d512 N=10767 heterogeneity test (too few blocks or pairs)", file=sys.stderr)
        _write(report, metrics, state)
        sys.exit(3)
    metrics["d512_gap_heterogeneity_p"] = metrics["d512_n10767_gap_heterogeneity_p"]
    if "d512_n3030_gap_heterogeneity_p" in metrics:
        metrics["speedrun_gap_heterogeneity_p"] = metrics["d512_n3030_gap_heterogeneity_p"]
    if "d768_n30389_gap_heterogeneity_p" in metrics:
        metrics["d768_gap_heterogeneity_p"] = metrics["d768_n30389_gap_heterogeneity_p"]
    _write(report, metrics, state)
    _print_summary(report)


def _flag_steps(r: dict):
    p = parse_command(r.get("command") or "")
    if p and "--num-steps" in p["flags"]:
        return _f(p["flags"]["--num-steps"])
    tag = r.get("run_tag") or ""
    for part in tag.split("-"):
        if part.startswith("n") and part[1:].isdigit():
            return float(part[1:])
    return {"d512": 10767.0, "d768": 30389.0, "d1024": 39210.0, "d1280": 20023.0}.get((p or {}).get("flags", {}).get("--rung"))


def _mean(x):
    x = [v for v in x if v is not None and math.isfinite(v)]
    return statistics.fmean(x) if x else None


def _write(report: dict, metrics: dict, state: dict) -> None:
    rd = os.environ.get("LOOP_RUN_DIR", ".")
    with open(os.path.join(rd, "gapr_report.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    with open(os.path.join(rd, "result.json"), "w") as f:
        json.dump({"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": ""}, f, indent=1, default=str)


def _fmt(x, nd=4):
    return "-" if x is None else f"{x:+.{nd}f}"


def _print_summary(report: dict) -> None:
    print(f"[gapr] excluded rows: {report['excluded']}")
    for s, sr in report["settings"].items():
        p, bb = sr.get("pooled", {}), sr.get("by_block", {})
        print(f"\n== {s}: {sr['raw_pairs']} raw pairs -> {sr['independent_pairs']} independent, blocks {bb.get('groups')}")
        if p:
            print(f"  pooled {_fmt(p.get('mean'))} SD {p.get('sd', float('nan')):.4f} SE {p.get('se', float('nan')):.4f}"
                  f" cluster SE {sr.get('cluster_se_by_block')}")  # fmt: skip
            print(f"  RE {_fmt(bb.get('re_mean'))} SE {bb.get('re_se')} tau {bb.get('tau')} Q {bb.get('Q')} df {bb.get('df')}"
                  f" p_F {bb.get('p_F')} I2 {bb.get('I2')}")  # fmt: skip
            for g in ("by_hardware", "by_commit", "by_grad_accum"):
                h = sr[g]
                print(f"  {g}: groups {h.get('groups')} p_F {h.get('p_F')} I2 {h.get('I2')}"
                      f" means {{{', '.join(f'{k}: {v['mean']:+.4f} (n={v['n']})' for k, v in h['group_means'].items())}}}")
            print(f"  LOO max shift {sr.get('loo_max_abs_shift')}")
            print(f"  tau Q-profile 95% CI by block {sr.get('tau_q_profile')}; by hardware {sr.get('tau_q_profile_by_hardware')}")
            for b, x in (sr.get("loo_prediction") or {}).items():
                print(f"    LOO-PI {b}: block {x['block_mean']:+.4f} (n={x['n']}) PI [{x['pi_lo']:+.4f}, {x['pi_hi']:+.4f}]"
                      f" inside={x['inside']}")
        if "cross_node" in sr:
            xn = sr["cross_node"]
            cb = xn["combined_with_same_node"]
            print(f"  [labelled] cross-node pairs: {xn['pooled']}; combined RE {_fmt(cb['by_block'].get('re_mean'))}"
                  f" SE {cb['by_block'].get('re_se')} p_F {cb['by_block'].get('p_F')} blocks {cb['by_block'].get('groups')}")
        if "labelled_bar_x1" in sr:
            print(f"  [labelled] control minus x1-start bar: {sr['labelled_bar_x1']['pooled']}")
        for sig, ts in sr.get("candidates", {}).items():
            a = ts["all_blocks"]
            t = a["two_stage"]
            print(f"  cand {ts.get('name') or ''} [{sig}]: minus control {_fmt(a['minus_control'].get('mean'))}"
                  f" (n={a['minus_control']['n']}); direct minus bar {_fmt(a['direct_minus_bar'].get('mean'))}"
                  f" (n={a['direct_minus_bar']['n']}); two-stage {_fmt(t.get('estimate'))} hi95 {_fmt(t.get('hi95'))}")
            ax = ts.get("all_blocks_with_cross_node")
            if ax:
                print(f"     +cross-node: minus control {_fmt(ax['minus_control'].get('mean'))} (n={ax['minus_control']['n']});"
                      f" direct minus bar {_fmt(ax['direct_minus_bar'].get('mean'))} (n={ax['direct_minus_bar']['n']});"
                      f" two-stage {_fmt(ax['two_stage'].get('estimate'))} hi95 {_fmt(ax['two_stage'].get('hi95'))}")
    print(f"\n[gapr] pending control/bar rows: {report['pending_control_bar_rows']}")


if __name__ == "__main__":
    main()
