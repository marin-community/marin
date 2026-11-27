# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read of belay-wn node air (the person's AIR ruling, 2026-11-26): does WN + paper-matched AIR beat the frozen MuonC
bar at the d512 ladder (N = 10767) and at the speedrun (d512, N = 3030)?

One block per setting (one commit, one index ``index-air-j13304``, H100 x8, batch 128, fresh seeds 350-361):
  control-tld  nonsi-tld x2.83, the recipe path (the WN recipe control)
  bar          muonc-tld LR x1, decay 0.2, aux 0.05, x2.83 start (the frozen MuonC + tl-d bar)
  wn-air       nonsi-tld x2.83 + ELR_AIR=air      (AIR alpha = K/8, warmup, terminal and cumulative angle matched)
  wn-air-tld   nonsi-tld x2.83 + ELR_AIR=air-tld  (AIR's base + tl-d's late anneal, matched the same way)
  c-air        muonc-tld bar + ELR_AIR=air        (labelled side cell: decides nothing)
Decision per setting: a WN AIR cell counts when its paired mean minus the bar is -0.002 or less and its one-sided
t-test p (mean < 0) is below 0.025 after Holm's adjustment over the two WN AIR cells (equivalently, the upper end of
its t-based 95% interval, at the Holm-adjusted level, is below 0). Also reported: each cell minus control-tld, c-air
minus bar beside wn-air minus control-tld (MuonC's own gain from AIR against WN's), the controls against their known
levels, p / peak of every AIR path, and step time. Exits non-zero unless both settings have at least 10 complete
bar pairs for both WN AIR cells.

    env JAX_PLATFORMS=cpu LAD_WAIT_H=2 ARM_MODULE=experiments.belay_loop.air_read bash experiments/belay_loop/arm.sh cpu
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

from experiments.belay_loop import speedrun_arm as sa

ROOT = "s3://marin-us-east-04a/kaiyuew/research-loop"
INDEX = os.environ.get("AIR_INDEX", "index-air-j13304")
SEEDS = tuple(range(350, 362))
R0 = 2.8284271247461903
SETTINGS = {"d512": 10767, "speedrun": 3030}
RUNG_STEPS = 10767  # the d512 rung's default: other step counts carry -n<steps> in the tag
WN_CELLS = ("wn-air", "wn-air-tld")
CELLS = ("control-tld", "bar", *WN_CELLS, "c-air")
WIN = -0.002
ALPHA = 0.025  # one-sided (the upper end of a two-sided 95% interval below 0)
MIN_PAIRS = 10
# H100 levels of the same recipes (ledger, done arms): d512 control 2.8525 (sd 0.0019, 34 runs), bar 2.8504
# (sd 0.0036, 44); speedrun control 3.0290 (sd 0.0025, 44), bar 3.0256 (sd 0.0074, 9; v4-512 3.0247, 26).
KNOWN = {"d512": {"control-tld": (2.8525, 0.006), "bar": (2.8504, 0.008)},
         "speedrun": {"control-tld": (3.0290, 0.0075), "bar": (3.0252, 0.012)}}  # fmt: skip


def log(msg: str) -> None:
    print(f"[air_read {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def labels(steps: int) -> dict[str, str]:
    ctrl, extra_c = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, steps, r0_mult=R0)
    bar, extra_b = sa.ladder_label("muonc-tld", 1.0, 0.2, 0.05, steps, mc_init_mult=R0)
    sfx = {k: sa.elt_table_extras(extra_c, sa.air_table(k, steps), steps)[1] for k in ("air", "air-tld")}
    return {"control-tld": ctrl, "bar": bar, "wn-air": ctrl + sfx["air"], "wn-air-tld": ctrl + sfx["air-tld"],
            "c-air": bar + sfx["air"]}  # fmt: skip


def ls_index() -> dict[str, dict[str, dict[int, dict]]]:
    """setting -> label -> seed -> index entry (full-length runs only)."""
    from rigging.filesystem.storage_path import StoragePath

    out: dict = {s: {} for s in SETTINGS}
    try:
        paths = [p for p in StoragePath(f"{ROOT}/{INDEX}").ls() if str(p).endswith(".json")]
    except FileNotFoundError:
        log(f"{INDEX}: not found")
        return out
    for p in paths:
        tag = str(p).rsplit("/", 1)[-1][: -len(".json")]
        if not tag.startswith("d512-"):
            continue
        body = tag.removeprefix("d512-")
        for setting, steps in SETTINGS.items():
            nsfx = "" if steps == RUNG_STEPS else f"-n{steps}"
            if nsfx and not body.endswith(nsfx):
                continue
            if not nsfx and body.rsplit("-s", 1)[-1].count("-n"):
                continue
            label, seed = body[: len(body) - len(nsfx)].rsplit("-s", 1)
            if not seed.isdigit():
                continue
            e = json.loads(p.read_bytes())
            if int(e.get("num_steps", steps)) != steps or e.get("paloma_macro_loss") is None:
                log(f"skipping {tag}: num_steps {e.get('num_steps')} or no loss")
                continue
            out[setting].setdefault(label, {})[int(seed)] = e
            break
    return out


def t_sf(t: float, df: int) -> float:
    from scipy import stats as st

    return float(st.t.sf(t, df))


def t_q(p: float, df: int) -> float:
    from scipy import stats as st

    return float(st.t.ppf(p, df))


def paired(a: dict[int, dict], b: dict[int, dict]) -> dict:
    d = {s: float(a[s]["paloma_macro_loss"]) - float(b[s]["paloma_macro_loss"]) for s in SEEDS if s in a and s in b}
    out: dict = {"n": len(d), "per_seed": {str(s): v for s, v in d.items()}}
    if d:
        out["mean"] = statistics.fmean(d.values())
        out["wins"] = sum(v < 0 for v in d.values())
    if len(d) > 1:
        sd = statistics.stdev(d.values())
        se = sd / math.sqrt(len(d))
        half = t_q(0.975, len(d) - 1) * se
        out.update(sd=sd, se=se, lo95=out["mean"] - half, hi95=out["mean"] + half)
        out["p_one_sided"] = t_sf(-out["mean"] / se, len(d) - 1) if se > 0 else float(out["mean"] >= 0)
    return out


def holm(ps: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (step-down, monotone)."""
    order = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out


def read_setting(setting: str, steps: int, rows: dict) -> tuple[dict, dict]:
    lab = labels(steps)
    got = {c: rows.get(lab[c], {}) for c in CELLS}
    res: dict = {"labels": lab, "cells": {}}
    m: dict = {}
    for c in CELLS:
        losses = {s: float(e["paloma_macro_loss"]) for s, e in got[c].items() if s in SEEDS}
        hw = sorted({str(e.get("hardware")) for e in got[c].values()})
        res["cells"][c] = {
            "n": len(losses), "mean_loss": statistics.fmean(losses.values()) if losses else None,
            "loss": {str(s): v for s, v in sorted(losses.items())}, "hardware": hw,
            "step_time_s": statistics.fmean([float(e["step_time_s"]) for e in got[c].values() if e.get("step_time_s")] or [math.nan]),
            "tokens_per_second": statistics.fmean([float(e["tokens_per_second"]) for e in got[c].values() if e.get("tokens_per_second")] or [math.nan]),
            "vs_bar": paired(got[c], got["bar"]), "vs_control": paired(got[c], got["control-tld"]),
        }  # fmt: skip
        if losses:
            m[f"{setting}/{c}/mean_loss"] = res["cells"][c]["mean_loss"]
            m[f"{setting}/{c}/n"] = float(len(losses))
    ps = {c: res["cells"][c]["vs_bar"].get("p_one_sided", 1.0) for c in WN_CELLS}
    adj = holm(ps)
    counts = {}
    for c in WN_CELLS:
        vb, vc = res["cells"][c]["vs_bar"], res["cells"][c]["vs_control"]
        vb["p_holm"] = adj[c]
        counts[c] = bool(vb.get("n", 0) >= MIN_PAIRS and vb.get("mean", 1.0) <= WIN + 1e-12 and adj[c] < ALPHA)
        for k, v in (("minus_bar", vb.get("mean")), ("minus_bar_hi95", vb.get("hi95")), ("minus_bar_p_holm", adj[c]),
                     ("minus_bar_n", vb.get("n")), ("minus_control", vc.get("mean")),
                     ("minus_control_hi95", vc.get("hi95")), ("minus_control_lo95", vc.get("lo95"))):  # fmt: skip
            if v is not None:
                m[f"{setting}/{c}/{k}"] = float(v)
        m[f"{setting}/{c}/counts"] = float(counts[c])
    for c in ("control-tld", "c-air"):
        vb = res["cells"][c]["vs_bar"]
        if "mean" in vb:
            m[f"{setting}/{c}/minus_bar"] = vb["mean"]
            if "hi95" in vb:
                m[f"{setting}/{c}/minus_bar_lo95"], m[f"{setting}/{c}/minus_bar_hi95"] = vb["lo95"], vb["hi95"]
    # MuonC's own gain from AIR (c-air - bar) beside WN's (wn-air - control-tld), per seed
    g_c, g_w = res["cells"]["c-air"]["vs_bar"]["per_seed"], res["cells"]["wn-air"]["vs_control"]["per_seed"]
    both = sorted(set(g_c) & set(g_w))
    if both:
        m[f"{setting}/c_air_gain_minus_wn_air_gain"] = statistics.fmean(g_c[s] - g_w[s] for s in both)
    best = [m.get(f"{setting}/{c}/minus_bar") for c in WN_CELLS if m.get(f"{setting}/{c}/minus_bar") is not None]
    if best:
        m[f"best_wnair_minus_bar_{setting}"] = min(best)
    # controls at their known levels (a block whose controls are off is not science)
    ok = True
    for c, (ref, tol) in KNOWN[setting].items():
        mean = res["cells"][c]["mean_loss"]
        good = mean is not None and abs(mean - ref) <= tol
        m[f"{setting}/{c}/known_level_ok"] = float(good)
        ok &= good
    m[f"{setting}/controls_ok"] = float(ok)
    m[f"{setting}/counts"] = float(any(counts.values()) and ok)
    hws = {h for c in CELLS for h in res["cells"][c]["hardware"]}
    m[f"{setting}/one_hardware"] = float(len(hws) <= 1)
    for k in ("air", "air-tld"):
        info = sa.air_table(k, steps)["entry"]["air"]
        m[f"{setting}/{k}/p_over_peak"] = info["air_p_over_peak"]
        if "air_base_floor" in info:
            m[f"{setting}/{k}/base_floor"] = info["air_base_floor"]
    res["counts"], res["holm"], res["hardware"] = counts, adj, sorted(hws)
    return res, m


def main() -> None:
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "0")) * 3600
    while True:
        got = ls_index()
        missing = []
        for setting, steps in SETTINGS.items():
            lab = labels(steps)
            missing += [(setting, c, s) for c in CELLS for s in SEEDS if s not in got[setting].get(lab[c], {})]
        if not missing or time.time() > deadline:
            break
        log(f"waiting for {len(missing)} entries, e.g. {missing[:4]}")
        time.sleep(600)
    if missing:
        log(f"{len(missing)} entries missing at the deadline: {missing}")
    tables, metrics = {}, {"missing_entries": float(len(missing))}
    for setting, steps in SETTINGS.items():
        tables[setting], m = read_setting(setting, steps, got[setting])
        metrics.update(m)
    metrics["counts_any_setting"] = float(any(metrics.get(f"{s}/counts", 0.0) for s in SETTINGS))
    state = {k: v for k, v in metrics.items() if k.endswith(("/mean_loss", "/p_over_peak", "/base_floor"))}
    for setting in SETTINGS:
        for c in CELLS:
            state[f"{setting}/{c}/tokens_per_second"] = tables[setting]["cells"][c]["tokens_per_second"]
    run_dir = os.environ.get("LOOP_RUN_DIR", ".")
    with open(os.path.join(run_dir, "tables.json"), "w") as f:
        json.dump(tables, f, indent=1, default=str)
    with open(os.path.join(run_dir, "result.json"), "w") as f:
        json.dump({"metrics": metrics, "state": state, "cost": 0.0}, f, indent=1, default=str)
    for setting in SETTINGS:
        for c in CELLS:
            r = tables[setting]["cells"][c]
            log(f"{setting} {c}: n {r['n']} mean {r['mean_loss']} vs bar {r['vs_bar'].get('mean')} "
                f"(hi95 {r['vs_bar'].get('hi95')}, p {r['vs_bar'].get('p_one_sided')}) vs control "
                f"{r['vs_control'].get('mean')} hw {r['hardware']}")
        log(f"{setting}: counts {tables[setting]['counts']} controls_ok {metrics[f'{setting}/controls_ok']}")
    short = [s for s in SETTINGS for c in WN_CELLS if tables[s]["cells"][c]["vs_bar"]["n"] < MIN_PAIRS]
    if short:
        log(f"settings with fewer than {MIN_PAIRS} bar pairs for a WN AIR cell: {sorted(set(short))}")
        sys.exit(1)


if __name__ == "__main__":
    main()
