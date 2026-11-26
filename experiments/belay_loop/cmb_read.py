# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read of belay-wn node cmb: at the d512 ladder rung, does the combined WN carrier (nonsi-tld x2.83 + the hlw
closed-form head + fh0.2's area-matched front-heavy angle path) beat the frozen MuonC + tl-d bar, and are the two
pieces additive?

One block (one commit, index ``index-cmb-j12864``, H100 x8, 10767 steps, seeds 3-6):
  control-tld   nonsi-tld x2.83 (c = 1), the recipe ELR path
  wn-hlw        nonsi-tld-hlw-d512 x2.83: logit_mult = hlw_law.training_c('d512') = 1.6955, recipe path
  wn-fh0.2      nonsi-tld x2.83, ELR_FH=0.2 (hold the peak angle to u = 0.2, q solved for the recipe's area)
  wn-hlw-fh0.2  nonsi-tld-hlw-d512 x2.83 with ELR_FH=0.2
  control-bar   muonc-tld LR x1, decay 0.2, aux 0.05, x2.83 start (r3331's command)

Per cell: paired differences vs control-tld, vs the per-seed pooled control (every full-length nonsi-tld x2.83 control
at that seed in POOL_INDEXES, q0315) and vs control-bar; the 4-seed mean, 95% t interval and count lower.
Additivity: interaction = (wn-hlw-fh0.2 - wn-fh0.2) - (wn-hlw - control-tld) per seed (0 = additive).
Outcome (plan): 1 = wn-hlw-fh0.2 minus the bar <= -0.002 on the 4-seed mean, lower on >= 3 of 4; 2 = otherwise.
q0315 flags (both controls <= -0.002, >= 3 of 4 lower each) are reported for every WN cell. Labelled context, not
paired: node hlw's d512 cells (index-hlw-h100, ee2c5340f, seeds 3-6). Exits non-zero when the combined cell, either
control or the bar lacks a complete 4-seed pair.

    env JAX_PLATFORMS=cpu LAD_WAIT_H=6 ARM_MODULE=experiments.belay_loop.cmb_read bash experiments/belay_loop/arm.sh cpu
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time

from experiments.belay_loop.d5f_read import POOL_INDEXES as D5F_POOL
from experiments.belay_loop.d5f_read import pooled_controls
from experiments.belay_loop.d5s_read import BAR_LABEL, CTRL_LABEL, R0, by_label, loss, ls_index, stats
from experiments.belay_loop.speedrun_arm import elr_knob_metrics, ladder_label, log

STEPS = 10767
INDEX = "index-cmb-j12864"
SEEDS = (3, 4, 5, 6)
HLW_VARIANT = "nonsi-tld-hlw-d512"
HLW_LABEL = ladder_label(HLW_VARIANT, 1.0, 0.1, 0.1, STEPS, r0_mult=R0)[0]  # nonsi-tld-hlw-d512-m1-r1-i2.82843
HLW_CONTEXT_INDEX = "index-hlw-h100"  # node hlw's d512 hlw cells (ee2c5340f), context only
POOL_INDEXES = tuple(dict.fromkeys((*D5F_POOL, "index-fhas-j12716", "index-d5a", "index-fh-h100-j12777", INDEX)))
LABELS = {"control-tld": CTRL_LABEL, "wn-hlw": HLW_LABEL, "wn-fh0.2": CTRL_LABEL + "-fh0.2",
          "wn-hlw-fh0.2": HLW_LABEL + "-fh0.2", "control-bar": BAR_LABEL}  # fmt: skip
WN_CELLS = ("wn-hlw", "wn-fh0.2", "wn-hlw-fh0.2")
COMBINED = "wn-hlw-fh0.2"
WIN, MIN_WINS = -0.002, 3
STATE_KEYS = ("effective_logit_scale_end", "effective_logit_scale_start", "elr_fh_power",
              "elr_matrix_post_warmup_mean_factor", "hidden_norm_total", "radius_ratio")  # fmt: skip


def key(c: str) -> str:
    return c.replace("-", "_").replace(".", "")


def read(rows: dict, pool: dict[int, dict]) -> tuple[dict, dict]:
    """rows: label -> seed -> entry of the block's index; pool: pooled_controls(...)."""
    out: dict = {"cells": {}}
    metrics: dict = {}
    ctrl, bar = rows.get(CTRL_LABEL, {}), rows.get(BAR_LABEL, {})
    for c, lab in LABELS.items():
        mine = rows.get(lab, {})
        vc = {s: loss(mine[s]) - loss(ctrl[s]) for s in SEEDS if s in mine and s in ctrl}
        vp = {s: loss(mine[s]) - pool[s]["mean"] for s in SEEDS if s in mine and s in pool}
        vb = {s: loss(mine[s]) - loss(bar[s]) for s in SEEDS if s in mine and s in bar}
        cell = {"vs_control": stats(vc), "vs_pooled": stats(vp), "vs_bar": stats(vb),
                "loss": {str(s): loss(mine[s]) for s in SEEDS if s in mine},
                "hardware": sorted({str(mine[s].get("hardware")) for s in SEEDS if s in mine}),
                "state": {k: {str(s): mine[s].get(k) for s in SEEDS if s in mine and k in mine[s]}
                          for k in STATE_KEYS}}  # fmt: skip
        out["cells"][c] = cell
        for ref in ("control", "pooled", "bar"):
            if (c, ref) in (("control-tld", "control"), ("control-bar", "bar")):
                continue
            for f in ("mean", "n", "wins", "lo95", "hi95", "sd"):
                if f in cell[f"vs_{ref}"]:
                    metrics[f"{key(c)}_minus_{ref}_{f}"] = float(cell[f"vs_{ref}"][f])
        if cell["loss"]:
            metrics[f"{key(c)}_mean_loss"] = statistics.fmean(cell["loss"].values())
        for k, v in cell["state"].items():
            vals = [x for x in v.values() if isinstance(x, (int, float))]
            if vals:
                metrics[f"state/{key(c)}/{k}"] = statistics.fmean(vals)
    for c in WN_CELLS:
        cell = out["cells"][c]
        meets = all(cell[r].get("n", 0) == len(SEEDS) and cell[r]["mean"] <= WIN + 1e-12
                    and cell[r]["wins"] >= MIN_WINS for r in ("vs_control", "vs_pooled"))  # fmt: skip
        vb = cell["vs_bar"]
        beats_bar = vb.get("n", 0) == len(SEEDS) and vb["mean"] <= WIN + 1e-12 and vb["wins"] >= MIN_WINS
        metrics[f"{key(c)}_meets_q0315"] = float(meets)
        metrics[f"{key(c)}_beats_bar"] = float(beats_bar)
        cell.update(meets_q0315=meets, beats_bar=beats_bar)
    g = {c: rows.get(lab, {}) for c, lab in LABELS.items()}
    inter = {s: (loss(g["wn-hlw-fh0.2"][s]) - loss(g["wn-fh0.2"][s])) - (loss(g["wn-hlw"][s]) - loss(g["control-tld"][s]))
             for s in SEEDS if all(s in g[c] for c in ("wn-hlw-fh0.2", "wn-fh0.2", "wn-hlw", "control-tld"))}
    out["interaction"] = stats(inter)
    hlw_on_fh = {s: loss(g["wn-hlw-fh0.2"][s]) - loss(g["wn-fh0.2"][s])
                 for s in SEEDS if s in g["wn-hlw-fh0.2"] and s in g["wn-fh0.2"]}  # fmt: skip
    out["hlw_gain_on_fh"] = stats(hlw_on_fh)
    for name, st in (("interaction", out["interaction"]), ("hlw_on_fh", out["hlw_gain_on_fh"])):
        for f in ("mean", "n", "wins", "lo95", "hi95", "sd"):
            if f in st:
                metrics[f"{name}_{f}"] = float(st[f])
    comb = out["cells"][COMBINED]
    if "mean" in comb["vs_bar"]:
        metrics["hlw_fh_minus_bar"] = comb["vs_bar"]["mean"]
    if "mean" in comb["vs_control"]:
        metrics["hlw_fh_minus_control"] = comb["vs_control"]["mean"]
    if "mean" in out["cells"]["control-tld"]["vs_bar"]:
        metrics["control_minus_bar"] = out["cells"]["control-tld"]["vs_bar"]["mean"]
    out["designed_path"] = {"control-tld": elr_knob_metrics({}, STEPS), "fh0.2": elr_knob_metrics({}, STEPS, 0.2)}
    for c, m in out["designed_path"].items():
        metrics[f"path/{key(c)}_area"] = m["elr_matrix_post_warmup_mean_factor"]
        metrics[f"path/{key(c)}_q"] = m["elr_fh_power"]
    return out, metrics


def complete(out: dict) -> bool:
    cells = out["cells"]
    return (cells[COMBINED]["vs_bar"].get("n", 0) == len(SEEDS)
            and cells[COMBINED]["vs_control"].get("n", 0) == len(SEEDS)
            and cells["control-tld"]["vs_bar"].get("n", 0) == len(SEEDS))  # fmt: skip


def decide(out: dict, metrics: dict) -> tuple[int, str]:
    if not complete(out):
        return 0, "incomplete: the combined cell, control-tld or the bar lacks a 4-seed pair (not a result)"
    comb = out["cells"][COMBINED]
    hlw = out["cells"]["wn-hlw"]["vs_control"]
    inter = out["interaction"]
    pieces = (f"hlw alone vs control {hlw.get('mean', float('nan')):+.4f} ({hlw.get('wins')} of {hlw.get('n')} lower); "
              f"interaction {inter.get('mean', float('nan')):+.4f} (0 = additive)")
    if comb["beats_bar"]:
        return 1, (f"wn-hlw-fh0.2 beats the bar: {comb['vs_bar']['mean']:+.4f}, {comb['vs_bar']['wins']} of 4 lower; "
                   + pieces)
    return 2, (f"wn-hlw-fh0.2 does not clear the bar: {comb['vs_bar']['mean']:+.4f}, {comb['vs_bar']['wins']} of 4 "
               "lower; " + pieces)


def wait_for(deadline: float) -> dict:
    want = {(c, s) for c in LABELS for s in SEEDS}
    while True:
        rows = by_label(ls_index(INDEX))
        missing = sorted((c, s) for c, s in want if s not in rows.get(LABELS[c], {}))
        if not missing or time.time() > deadline:
            if missing:
                log(f"cmb entries still missing at the deadline: {missing}")
            return rows
        log(f"waiting for {len(missing)} cmb entries, e.g. {missing[:4]}")
        time.sleep(600)


def main() -> None:
    run_dir = os.environ.get("LOOP_RUN_DIR", ".")
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "6")) * 3600
    rows = wait_for(deadline)
    pool_rows = {i: by_label(ls_index(i)) for i in POOL_INDEXES if i != INDEX}
    pool_rows[INDEX] = rows
    pool = pooled_controls(pool_rows)
    out, metrics = read(rows, pool)
    ctx = by_label(ls_index(HLW_CONTEXT_INDEX)).get(HLW_LABEL, {})
    out["context_hlw_ee2c5340f"] = {str(s): loss(e) for s, e in ctx.items()}
    outcome, text = decide(out, metrics)
    metrics.update(outcome=float(outcome), own_complete=float(complete(out)))
    state = {"read": out, "pooled_controls": {str(s): v for s, v in pool.items()}, "decision": text,
             "labels": LABELS, "seeds": list(SEEDS)}  # fmt: skip
    with open(os.path.join(run_dir, "result.json"), "w") as f:
        json.dump({"metrics": metrics, "state": state, "cost": 0.0}, f, indent=1, default=str)
    log(text)
    for c in LABELS:
        p = out["cells"][c]
        log(f"{c:13s} vs ctrl {p['vs_control'].get('mean', float('nan')):+.4f} (wins={p['vs_control'].get('wins')}) "
            f"vs pooled {p['vs_pooled'].get('mean', float('nan')):+.4f} (wins={p['vs_pooled'].get('wins')}) "
            f"vs bar {p['vs_bar'].get('mean', float('nan')):+.4f} (wins={p['vs_bar'].get('wins')}, "
            f"n={p['vs_bar'].get('n', 0)})")
    if not outcome:
        sys.exit(3)


if __name__ == "__main__":
    main()
