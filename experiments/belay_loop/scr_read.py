# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node scr read (CPU): softcap radial MuonH as a carrier at every Belay ladder rung (d512, d768, d1024,
d1280) on each rung's recipe schedule (tl-d, x2.83 start; no schedule change). How much does softcap's bounded
log-radius gain over nonsi's free one, with and without hlw's head constant, and does a tighter bound move it?

Cells per rung, one seed (SCR_SEED, default 440; the person's 2026-11-26 one-seed ruling), all in ``$LAD_INDEX``, one
hardware (GB200; d1280 on a 16-GPU gang at grad-accum 1):
  ctl      nonsi-tld-m1-r1-i2.82843                    WN recipe control (free learned radius, recipe head)
  ctlh     nonsi-tld-hlw-<r>-m1-r1-i2.82843            the control + hlw's head constant (the 2x2's fourth corner)
  sc       tld-m1-r1-i2.82843                          softcap (bound c = 2) + tl-d, recipe head
  sch      softcap-tld-hlw-<r>-m1-r1-i2.82843          softcap + tl-d + hlw
  sch-c1   ... -c1      (d512, d768 only)              sch with the log-radius bound c = 1
  sch-c0.5 ... -c0.5                                   sch with c = 0.5
  sch-c0.25 ... -c0.25                                 sch with c = 0.25
softcap's barrier scales an outward log-radius step by 1 - (s/c)^2; finished x2.83 runs move |s| about 0.05-0.3, so
c = 2 barely acts and c = 0.5 / 0.25 bind. hlw's c at d1024 / d1280 is in-sample for the fitted fallback.

Inference (the one-seed ruling): each contrast d = cell - ctl (same seed, same batches) has a prior N(0, PRIOR_SD^2)
and a measured noise model N(d_true, PAIR_SD^2) (default 0.003: GB200 held-out rerun SD 0.002-0.003 per run, same-seed
pairs). Per rung the posterior is conjugate normal. Pooled over rungs: d(r) = a + b log2(width/512), a ~ N(0, PRIOR_SD^2),
b ~ N(0, SLOPE_SD^2), the same noise; posterior mean/sd of a, b and of each rung's fitted d. P(d < 0) is reported.
Against the frozen bar: GAPB_JSON (optional, {"<rung>": {"mean": g, "sd": s}}: the control's gap ctl - bar from node
gapb) gives cell - bar = d + g with variance post_var + s^2; without it the read reports in-block results only.

Prediction scrp1: ``sc_minus_ctl_d1280`` (raw one-seed difference).

    READ_NOW=1 JAX_PLATFORMS=cpu LAD_INDEX=... python -m experiments.belay_loop.scr_read
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

from experiments.belay_loop.speedrun_arm import LAD_INDEX, log, progress, read_json, run_dir

R0 = 2.8284271247461903
RUNGS = ("d512", "d768", "d1024", "d1280")
WIDTH = {"d512": 512, "d768": 768, "d1024": 1024, "d1280": 1280}
SEED = int(os.environ.get("SCR_SEED", "440"))
CAPS = {"d512": (1.0, 0.5, 0.25), "d768": (1.0, 0.5, 0.25), "d1024": (0.5, 0.25), "d1280": (0.5, 0.25)}
PRIOR_SD = float(os.environ.get("SCR_PRIOR_SD", "0.005"))
SLOPE_SD = float(os.environ.get("SCR_SLOPE_SD", "0.003"))
PAIR_SD = float(os.environ.get("SCR_PAIR_SD", "0.003"))
MARKS = (0.1, 0.3, 0.5, 0.7937, 1.0)
CONTRASTS = (("sc", "ctl"), ("sch", "ctl"), ("ctlh", "ctl"), ("sch", "sc"), ("sch", "ctlh"))


def cap_cell(cap: float) -> str:
    return f"sch-c{cap:g}"


def cells(rung: str) -> tuple[str, ...]:
    return ("ctl", "ctlh", "sc", "sch", *(cap_cell(c) for c in CAPS[rung]))


def label(cell: str, rung: str) -> str:
    base = {
        "ctl": "nonsi-tld-m1-r1-i2.82843",
        "ctlh": f"nonsi-tld-hlw-{rung}-m1-r1-i2.82843",
        "sc": "tld-m1-r1-i2.82843",
        "sch": f"softcap-tld-hlw-{rung}-m1-r1-i2.82843",
    }
    if cell in base:
        return base[cell]
    return f"{base['sch']}-c{cell.removeprefix('sch-c')}"


def want_cap(cell: str) -> float:
    """The log-radius bound each cell trains with: 0 (nonsi, unbounded), 2 (softcap's recipe) or the cell's c."""
    if cell in ("ctl", "ctlh"):
        return 0.0
    return 2.0 if cell in ("sc", "sch") else float(cell.removeprefix("sch-c"))


def want() -> list[tuple[str, str]]:
    return [(r, c) for r in RUNGS for c in cells(r)]


def entry(rung: str, cell: str):
    url = f"{LAD_INDEX}/{rung}-{label(cell, rung)}-s{SEED}.json"
    try:
        return read_json(url)
    except Exception as exc:  # noqa: BLE001
        log(f"unreadable {url}: {exc!r}")
        return None


def look() -> dict:
    found = {}
    for r, c in want():
        e = entry(r, c)
        if e and e.get("paloma_macro_loss"):
            found[(r, c)] = e
    return found


def wait_for_entries() -> dict:
    items = want()
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "40")) * 3600
    while True:
        found = look()
        progress(len(found) / len(items), entries_found=len(found))
        if len(found) == len(items) or time.time() > deadline or os.environ.get("READ_NOW") == "1":
            return found
        log(f"{len(found)} of {len(items)} scr index entries present; next look in 15 min")
        time.sleep(900)


def normal_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def posterior_one(d: float, prior_sd: float = PRIOR_SD, noise_sd: float = PAIR_SD) -> tuple[float, float]:
    """Conjugate normal: prior N(0, prior_sd^2), one observation d ~ N(theta, noise_sd^2)."""
    pv, nv = prior_sd**2, noise_sd**2
    var = pv * nv / (pv + nv)
    return d * pv / (pv + nv), math.sqrt(var)


def posterior_line(xs: list[float], ds: list[float]) -> tuple[list[float], list[list[float]]]:
    """Bayesian linear regression d = a + b x, prior diag(PRIOR_SD^2, SLOPE_SD^2), noise PAIR_SD^2 (2x2, closed form)."""
    p00, p11 = 1 / PRIOR_SD**2, 1 / SLOPE_SD**2
    nv = PAIR_SD**2
    a00 = p00 + sum(1 for _ in xs) / nv
    a01 = sum(xs) / nv
    a11 = p11 + sum(x * x for x in xs) / nv
    det = a00 * a11 - a01 * a01
    cov = [[a11 / det, -a01 / det], [-a01 / det, a00 / det]]
    r0, r1 = sum(ds) / nv, sum(x * d for x, d in zip(xs, ds)) / nv
    return [cov[0][0] * r0 + cov[0][1] * r1, cov[1][0] * r0 + cov[1][1] * r1], cov


def family_paths(e: dict) -> dict[str, list[tuple[int, float]]]:
    paths = (e.get("hidden_series") or {}).get("paths") or {}
    return {k.removeprefix("hidden/norm/"): [(int(s), float(v)) for s, v in rows]
            for k, rows in paths.items() if k.startswith("hidden/norm/") and rows}  # fmt: skip


def at(rows: list[tuple[int, float]], step: float) -> float:
    return min(rows, key=lambda r: abs(r[0] - step))[1]


def gapb() -> dict:
    raw = os.environ.get("GAPB_JSON")
    return json.loads(raw) if raw else {}


def summarize(found: dict) -> tuple[dict, dict, list[str]]:
    from experiments.belay_loop import hlw_law
    from experiments.belay_loop.lgs import eff_series

    metrics: dict = {}
    state: dict = {"lad_index": LAD_INDEX, "seed": SEED, "prior_sd": PRIOR_SD, "slope_sd": SLOPE_SD, "pair_sd": PAIR_SD,
                   "labels": {r: {c: label(c, r) for c in cells(r)} for r in RUNGS},
                   "hlw_c": {r: hlw_law.training_c(r) for r in RUNGS},
                   "hlw_c_in_sample": {"d512": True, "d768": False, "d1024": True, "d1280": True}}  # fmt: skip
    loss = {(r, c): found[(r, c)]["paloma_macro_loss"] for (r, c) in found}
    state["loss"] = {f"{r}/{c}": v for (r, c), v in sorted(loss.items())}
    for key in ("loop_run_id", "hardware", "resumed", "tracking_url", "logit_mult", "grad_accum_microbatches",
                "tokens_per_second"):
        state[key] = {f"{r}/{c}": e.get(key) for (r, c), e in sorted(found.items())}
    state["radial_muonh_cap"] = {f"{r}/{c}": (e.get("optimizer") or {}).get("radial_muonh_cap")
                                 for (r, c), e in sorted(found.items())}  # fmt: skip
    ok_cap = [abs(float((e.get("optimizer") or {}).get("radial_muonh_cap") or 0.0) - want_cap(c)) < 1e-12
              for (r, c), e in found.items()]  # fmt: skip
    metrics["radial_cap_ok"] = float(bool(ok_cap) and all(ok_cap))
    metrics["entries_found"] = float(len(found))
    metrics["entries_off_gb200"] = float(sum(e.get("hardware") != "GB200" for e in found.values()))
    ok_c = [abs(float(e.get("logit_mult") or 1.0) - (hlw_law.training_c(r) if c not in ("ctl", "sc") else 1.0)) < 1e-9
            for (r, c), e in found.items()]  # fmt: skip
    metrics["logit_mult_ok"] = float(bool(ok_c) and all(ok_c))
    gaps = gapb()
    for (r, c), v in loss.items():
        metrics[f"{r}_{c}_validation_loss"] = v
    contrasts = [*CONTRASTS, *((cap_cell(k), "sch") for k in (1.0, 0.5, 0.25)), *((cap_cell(k), "ctl") for k in (1.0, 0.5, 0.25))]
    for a, b in contrasts:
        xs, ds = [], []
        for r in RUNGS:
            if (r, a) not in loss or (r, b) not in loss:
                continue
            d = loss[(r, a)] - loss[(r, b)]
            name = f"{a.replace('-', '_').replace('.', 'p')}_minus_{b}_{r}"
            metrics[name] = d
            mean, sd = posterior_one(d)
            metrics[f"{name}_post_mean"] = mean
            metrics[f"{name}_post_sd"] = sd
            metrics[f"{name}_p_below_0"] = normal_cdf(-mean / sd)
            if b == "ctl" and r in gaps:
                g = gaps[r]
                m_bar, sd_bar = mean + float(g["mean"]), math.sqrt(sd**2 + float(g["sd"]) ** 2)
                metrics[f"{a.replace('-', '_').replace('.', 'p')}_minus_bar_{r}_post_mean"] = m_bar
                metrics[f"{a.replace('-', '_').replace('.', 'p')}_minus_bar_{r}_p_below_0"] = normal_cdf(-m_bar / sd_bar)
            xs.append(math.log2(WIDTH[r] / 512))
            ds.append(d)
        if len(xs) >= 2:
            (pa, pb), cov = posterior_line(xs, ds)
            base = f"{a.replace('-', '_').replace('.', 'p')}_minus_{b}_pooled"
            metrics[f"{base}_a_mean"], metrics[f"{base}_a_sd"] = pa, math.sqrt(cov[0][0])
            metrics[f"{base}_slope_per_log2_width_mean"], metrics[f"{base}_slope_sd"] = pb, math.sqrt(cov[1][1])
            metrics[f"{base}_p_slope_above_0"] = normal_cdf(pb / math.sqrt(cov[1][1]))
            for r in RUNGS:
                x = math.log2(WIDTH[r] / 512)
                m = pa + pb * x
                v = cov[0][0] + 2 * x * cov[0][1] + x * x * cov[1][1]
                metrics[f"{base}_{r}_mean"] = m
                metrics[f"{base}_{r}_p_below_0"] = normal_cdf(-m / math.sqrt(v))
    # Outcome: softcap beats nonsi by 0.002 or more at every rung (raw one-seed differences; posterior beside it).
    sc = [metrics.get(f"sc_minus_ctl_{r}") for r in RUNGS]
    if all(v is not None for v in sc):
        metrics["sc_minus_ctl_max_over_rungs"] = max(sc)
        metrics["softcap_beats_nonsi_every_rung"] = float(max(sc) <= -0.002)
    # Best cap per rung (raw).
    for r in RUNGS:
        caps = {2.0: loss.get((r, "sch")), **{k: loss.get((r, cap_cell(k))) for k in CAPS[r]}}
        caps = {k: v for k, v in caps.items() if v is not None}
        if caps:
            metrics[f"{r}_best_cap"] = min(caps, key=caps.get)
            metrics[f"{r}_best_softcap_hlw_loss"] = min(caps.values())
    cand = [v for (r, c), v in loss.items() if c != "ctl"]
    if cand:
        metrics["validation_loss"] = min(cand)
    # State: per-family |W| over step 0 (radius paths: rfd/rfr), hidden-norm totals, effective logit scale.
    for (r, c), e in sorted(found.items()):
        steps = e.get("last_step") or e.get("rung_steps") or e.get("num_steps")
        eff = eff_series(e)
        if eff and steps:
            for u in MARKS:
                st = min(eff, key=lambda k: abs(k - u * steps))
                if eff[st] > 0:
                    metrics[f"{r}_{c}_log_effective_logit_scale_u{u:g}"] = math.log(eff[st])
        hs = e.get("hidden_series") or {}
        for frac, row in (hs.get("marks") or {}).items():
            if "hidden/norm_total" in row:
                state[f"{r}/{c}/hidden_norm_total_at_{frac}"] = row["hidden/norm_total"]
        grow = {}
        for fam, rows in family_paths(e).items():
            w0 = at(rows, 0)
            if w0 and w0 > 0 and steps:
                for u in MARKS:
                    g = at(rows, u * steps) / w0
                    grow.setdefault(u, []).append(g)
                    state[f"{r}/{c}/weight_matrix_norm_over_step0/{fam}/u{u:g}"] = g
                late = at(rows, steps) / max(at(rows, 0.8 * steps), 1e-30)
                state[f"{r}/{c}/log_growth_u0.8_to_1/{fam}"] = math.log(late) if late > 0 else None
        for u, vs in grow.items():
            metrics[f"{r}_{c}_weight_matrix_norm_over_step0_max_u{u:g}"] = max(vs)
            metrics[f"{r}_{c}_weight_matrix_norm_over_step0_median_u{u:g}"] = statistics.median(vs)
        for k, v in (e.get("family_radius_ratio") or {}).items():
            state[f"{r}/{c}/radius_ratio/{k}"] = v
    state["note"] = ("One seed per cell (2026-11-26 ruling); posteriors use prior sd and pair sd above. "
                     "weight_matrix_norm: family Frobenius totals from hidden_series; per-slice norms in W&B "
                     "(PSN_SLICE_NORMS=1); effective_angular_step in the angle .jsonl (LOOP_ANGLE_EVERY=10). "
                     "hlw c is in-sample for the fitted fallback at d512, d1024, d1280.")  # fmt: skip
    missing = [f"{r}/{c}" for r, c in want() if (r, c) not in found]
    return metrics, state, missing


def main() -> None:
    found = wait_for_entries()
    if not found:
        log("no scr index entries found")
        sys.exit(2)
    metrics, state, missing = summarize(found)
    metrics["read_complete"] = float(not missing)
    urls = [u for u in state["tracking_url"].values() if u]
    result = {"metrics": metrics, "state": state, "cost": 0.0, "missing": missing,
              "tracking_url": urls[0] if urls else ""}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    print(json.dumps(metrics, indent=1, sort_keys=True))
    for r in RUNGS:
        for a, b in CONTRASTS:
            k = f"{a}_minus_{b}_{r}"
            if k in metrics:
                log(f"scr {r}: {a} - {b} {metrics[k]:+.5f} (posterior {metrics[k + '_post_mean']:+.5f}, "
                    f"P<0 {metrics[k + '_p_below_0']:.2f})")  # fmt: skip
    if missing:
        log(f"incomplete: missing {missing}")
        sys.exit(3)


if __name__ == "__main__":
    main()
