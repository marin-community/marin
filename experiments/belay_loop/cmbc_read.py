# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read of belay-wn node cmbc (q0335 / w0017): beside cmb at d512, does MuonC given the same fh0.2 schedule (and the
same fixed head constant) match WN's combined carrier?

MuonC cells (this node, index ``index-cmbc-j12950``, cmb's code a44080505 plus the muonc-tld-hlw-<rung> variant,
H100 x8, 10767 steps, seeds 3-6):
  c-fh0.2        muonc-tld LR x1, decay 0.2, aux 0.05, x2.83 start (the frozen d512 bar) + ELR_FH=0.2 (d5t's side
                 cell: the same held matrix path and q as WN's fh0.2)
  c-fh0.2-hlwc   the same with logit_mult = hlw_law.training_c('d512') = 1.6955 (WN hlw's fixed head constant)
  c-hlwc         the bar with that logit_mult, recipe path (extension: C's 2x2 mirrors cmb's WN 2x2)
WN cells and the bar come from cmb's block (``index-cmb-j12864``, same commit lineage, seeds and hardware).

Per seed paired differences (4-seed mean, 95% t interval, count lower):
  wn_hlw_fh_minus_c_fh        wn-hlw-fh0.2 - c-fh0.2          (prediction cmbcp1)
  wn_hlw_fh_minus_c_fh_hlwc   wn-hlw-fh0.2 - c-fh0.2-hlwc
  wn_fh_minus_c_fh            wn-fh0.2 - c-fh0.2
  wn_hlw_minus_c_hlwc         wn-hlw - c-hlwc
  c_fh_minus_bar, c_hlwc_minus_bar, c_fh_hlwc_minus_c_fh, c_fh_hlwc_minus_bar   (MuonC's own gains)
  wn_fh_gain_minus_c_fh_gain  (wn-fh0.2 - control-tld) - (c-fh0.2 - bar)
Outcome (plan, w0017): 1 = wn-hlw-fh0.2 beats BOTH c-fh0.2 and c-fh0.2-hlwc by <= -0.002 on the 4-seed mean with
>= 3 of 4 lower; 2 = otherwise. Exits non-zero when wn-hlw-fh0.2, c-fh0.2 or c-fh0.2-hlwc lacks a complete 4-seed set.

    env JAX_PLATFORMS=cpu LAD_WAIT_H=8 ARM_MODULE=experiments.belay_loop.cmbc_read bash experiments/belay_loop/arm.sh cpu
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time

from experiments.belay_loop.cmb_read import INDEX as CMB_INDEX
from experiments.belay_loop.cmb_read import LABELS as CMB_LABELS
from experiments.belay_loop.cmb_read import STATE_KEYS
from experiments.belay_loop.d5s_read import BAR_LABEL, R0, by_label, loss, ls_index, stats
from experiments.belay_loop.speedrun_arm import ladder_label, log

STEPS = 10767
INDEX = "index-cmbc-j12950"
SEEDS = (3, 4, 5, 6)
HLWC_VARIANT = "muonc-tld-hlw-d512"
HLWC_LABEL = ladder_label(HLWC_VARIANT, 1.0, 0.2, 0.05, STEPS, mc_init_mult=R0)[0]  # muonc-tld-hlw-d512-m1-w0.2-a0.05-x2.83
C_LABELS = {"c-fh0.2": BAR_LABEL + "-fh0.2", "c-fh0.2-hlwc": HLWC_LABEL + "-fh0.2", "c-hlwc": HLWC_LABEL}
REQUIRED = ("wn-hlw-fh0.2", "c-fh0.2", "c-fh0.2-hlwc")
WIN, MIN_WINS = -0.002, 3
# name -> (a, b): per-seed loss(a) - loss(b)
PAIRS = {
    "wn_hlw_fh_minus_c_fh": ("wn-hlw-fh0.2", "c-fh0.2"),
    "wn_hlw_fh_minus_c_fh_hlwc": ("wn-hlw-fh0.2", "c-fh0.2-hlwc"),
    "wn_fh_minus_c_fh": ("wn-fh0.2", "c-fh0.2"),
    "wn_hlw_minus_c_hlwc": ("wn-hlw", "c-hlwc"),
    "wn_hlw_fh_minus_bar": ("wn-hlw-fh0.2", "control-bar"),
    "c_fh_minus_bar": ("c-fh0.2", "control-bar"),
    "c_hlwc_minus_bar": ("c-hlwc", "control-bar"),
    "c_fh_hlwc_minus_c_fh": ("c-fh0.2-hlwc", "c-fh0.2"),
    "c_fh_hlwc_minus_bar": ("c-fh0.2-hlwc", "control-bar"),
    "wn_fh_minus_control": ("wn-fh0.2", "control-tld"),
}


def cell_rows(cmb_rows: dict, own_rows: dict) -> dict[str, dict[int, dict]]:
    g = {c: cmb_rows.get(lab, {}) for c, lab in CMB_LABELS.items()}
    g.update({c: own_rows.get(lab, {}) for c, lab in C_LABELS.items()})
    return g


def read(g: dict[str, dict[int, dict]]) -> tuple[dict, dict]:
    out: dict = {"pairs": {}, "cells": {}}
    metrics: dict = {}
    for name, (a, b) in PAIRS.items():
        st = stats({s: loss(g[a][s]) - loss(g[b][s]) for s in SEEDS if s in g[a] and s in g[b]})
        out["pairs"][name] = st
        for f in ("mean", "n", "wins", "lo95", "hi95", "sd"):
            if f in st:
                metrics[name if f == "mean" else f"{name}_{f}"] = float(st[f])
    # w0017: how much of WN's fh gain MuonC gets from the same path (positive = WN gains less than C).
    inter = {s: (loss(g["wn-fh0.2"][s]) - loss(g["control-tld"][s])) - (loss(g["c-fh0.2"][s]) - loss(g["control-bar"][s]))
             for s in SEEDS if all(s in g[c] for c in ("wn-fh0.2", "control-tld", "c-fh0.2", "control-bar"))}
    out["pairs"]["wn_fh_gain_minus_c_fh_gain"] = st = stats(inter)
    for f in ("mean", "n", "wins", "lo95", "hi95", "sd"):
        if f in st:
            metrics["wn_fh_gain_minus_c_fh_gain" + ("" if f == "mean" else f"_{f}")] = float(st[f])
    for c, rows in g.items():
        cell = {"loss": {str(s): loss(rows[s]) for s in SEEDS if s in rows},
                "hardware": sorted({str(rows[s].get("hardware")) for s in SEEDS if s in rows}),
                "state": {k: {str(s): rows[s].get(k) for s in SEEDS if s in rows and k in rows[s]} for k in STATE_KEYS}}
        out["cells"][c] = cell
        k = c.replace("-", "_").replace(".", "")
        if cell["loss"]:
            metrics[f"{k}_mean_loss"] = statistics.fmean(cell["loss"].values())
            metrics[f"{k}_n"] = float(len(cell["loss"]))
        for sk, v in cell["state"].items():
            vals = [x for x in v.values() if isinstance(x, (int, float))]
            if vals:
                metrics[f"state/{k}/{sk}"] = statistics.fmean(vals)
    beats = {}
    for name in ("wn_hlw_fh_minus_c_fh", "wn_hlw_fh_minus_c_fh_hlwc"):
        st = out["pairs"][name]
        beats[name] = st.get("n", 0) == len(SEEDS) and st["mean"] <= WIN + 1e-12 and st["wins"] >= MIN_WINS
        metrics[f"{name}_beats"] = float(beats[name])
    out["wn_specific_margin"] = all(beats.values())
    metrics["wn_specific_margin"] = float(out["wn_specific_margin"])
    return out, metrics


def complete(g: dict) -> bool:
    return all(all(s in g[c] for s in SEEDS) for c in REQUIRED)


def decide(out: dict) -> tuple[int, str]:
    p = out["pairs"]

    def fmt(n: str) -> str:
        st = p[n]
        return f"{n} {st.get('mean', float('nan')):+.4f} ({st.get('wins')} of {st.get('n')} lower)"

    body = "; ".join(fmt(n) for n in ("wn_hlw_fh_minus_c_fh", "wn_hlw_fh_minus_c_fh_hlwc", "wn_fh_minus_c_fh",
                                       "c_fh_minus_bar", "c_fh_hlwc_minus_c_fh", "wn_fh_gain_minus_c_fh_gain"))
    if out["wn_specific_margin"]:
        return 1, "WN-specific d512 margin: wn-hlw-fh0.2 beats both C+fh0.2 cells; " + body
    return 2, "no WN-specific d512 margin over C given the same schedule and head constant; " + body


def wait_for(deadline: float) -> dict:
    while True:
        g = cell_rows(by_label(ls_index(CMB_INDEX)), by_label(ls_index(INDEX)))
        missing = sorted((c, s) for c in g for s in SEEDS if s not in g[c])
        if not missing or time.time() > deadline:
            if missing:
                log(f"cmbc/cmb entries still missing at the deadline: {missing}")
            return g
        log(f"waiting for {len(missing)} entries, e.g. {missing[:4]}")
        time.sleep(600)


def main() -> None:
    run_dir = os.environ.get("LOOP_RUN_DIR", ".")
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "8")) * 3600
    g = wait_for(deadline)
    out, metrics = read(g)
    ok = complete(g)
    outcome, text = decide(out) if ok else (0, "incomplete: wn-hlw-fh0.2, c-fh0.2 or c-fh0.2-hlwc lacks 4 seeds")
    metrics.update(outcome=float(outcome), own_complete=float(ok))
    labels = {**CMB_LABELS, **C_LABELS}
    state = {"read": out, "decision": text, "labels": labels, "indexes": {"cmb": CMB_INDEX, "cmbc": INDEX},
             "seeds": list(SEEDS)}
    with open(os.path.join(run_dir, "result.json"), "w") as f:
        json.dump({"metrics": metrics, "state": state, "cost": 0.0}, f, indent=1, default=str)
    log(text)
    for c, cell in out["cells"].items():
        log(f"{c:14s} n={len(cell['loss'])} losses {cell['loss']}")
    if not outcome:
        sys.exit(3)


if __name__ == "__main__":
    main()
