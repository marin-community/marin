# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read of belay-wn node fh: at the d512 ladder rung, does an area-matched front-heavy angle path beat the WN control
(nonsi-tld x2.83, the recipe path) and the frozen MuonC + tl-d bar?

Cells (one commit, one index ``index-fh-j12468``, GB200 x4, 10767 steps):
  control-tld (nonsi-tld x2.83), control-bar (muonc-tld LR x1, decay 0.2, aux 0.05, x2.83 start: r3331's command),
  fh0.1 / fh0.2 (the plan's cells), fh0.05 (an added smaller hold): ELR_FH=u_h holds the matrices' angle at the peak to
  post-warmup progress u_h, then floor + (peak - floor)(1 - x**q), x = (u - u_h)/(1 - u_h), tl-d's anneal on top, q
  solved so the annealed angle's area is the control's (0.43362 at d512; recipe 0.43357).
Pre-registered seeds 3-6 (the decision); seeds 7-8 were added on idle GB200 and are reported as the 6-seed pool.

Decision (plan): an fh cell with paired mean vs control-tld <= -0.002 on seeds 3-6 and lower on >= 3 of 4 goes to d5t.
Exits non-zero when control-tld, control-bar, fh0.1 or fh0.2 has no complete 4-seed pair.

    env LAD_WAIT_H=12 ARM_MODULE=experiments.belay_loop.fh_read bash experiments/belay_loop/arm.sh cpu
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time

from experiments.belay_loop.d5s_read import BAR_LABEL, CTRL_LABEL, by_label, loss, ls_index, stats
from experiments.belay_loop.speedrun_arm import elr_knob_metrics, log

STEPS = 10767
INDEX = "index-fh-j12468"
FLAT_INDEX = "index-flat-j12414"  # j12414's flat0.03 / flat0.3 (the other side of the area-matched allocation)
HOLDS = {"fh0.05": 0.05, "fh0.1": 0.1, "fh0.2": 0.2}
LABELS = {"control-tld": CTRL_LABEL, "control-bar": BAR_LABEL, **{c: f"{CTRL_LABEL}-fh{h:g}" for c, h in HOLDS.items()}}
PRE_SEEDS = (3, 4, 5, 6)
ALL_SEEDS = (3, 4, 5, 6, 7, 8)
REQUIRED = ("control-tld", "control-bar", "fh0.1", "fh0.2")
PLAN_CELLS = ("fh0.1", "fh0.2")  # the plan's cells: best_fh_minus_control and the decision use these only
WIN, MIN_WINS = -0.002, 3


def pairs(rows: dict, cell: str, ref: str, seeds) -> dict:
    mine, other = rows.get(LABELS[cell], {}), rows.get(LABELS[ref], {})
    return {s: loss(mine[s]) - loss(other[s]) for s in seeds if s in mine and s in other}


def own_read(rows: dict) -> tuple[dict, dict]:
    """rows: label -> seed -> index entry. Paired diffs on the pre-registered seeds and on all seeds."""
    out: dict = {"pre": {}, "all": {}}
    metrics: dict = {}
    for key, seeds in (("pre", PRE_SEEDS), ("all", ALL_SEEDS)):
        for c in LABELS:
            mine = rows.get(LABELS[c], {})
            out[key][c] = {"vs_control": stats(pairs(rows, c, "control-tld", seeds)),
                           "vs_bar": stats(pairs(rows, c, "control-bar", seeds)),
                           "loss": {str(s): loss(mine[s]) for s in seeds if s in mine},
                           "hardware": sorted({str(mine[s].get("hardware")) for s in seeds if s in mine})}  # fmt: skip
            for ref, st in (("control", out[key][c]["vs_control"]), ("bar", out[key][c]["vs_bar"])):
                for f in ("mean", "n", "wins", "lo95", "hi95", "sd"):
                    if f in st and not (c == "control-tld" and ref == "control") and not (c == "control-bar" and ref == "bar"):
                        metrics[f"{key}/{c}_minus_{ref}_{f}"] = float(st[f])
            if out[key][c]["loss"]:
                metrics[f"{key}/{c}_mean_loss"] = statistics.fmean(out[key][c]["loss"].values())
    pre = out["pre"]
    for c in HOLDS:
        if "mean" in pre[c]["vs_control"]:
            metrics[f"{c.replace('.', '')}_minus_control"] = pre[c]["vs_control"]["mean"]
    have = {c: pre[c]["vs_control"]["mean"] for c in PLAN_CELLS if "mean" in pre[c]["vs_control"]}
    if have:
        best = min(have, key=have.get)
        out["best_fh"] = best
        metrics["best_fh_minus_control"] = have[best]
    if "mean" in pre["control-tld"]["vs_bar"]:
        metrics["control_minus_bar"] = pre["control-tld"]["vs_bar"]["mean"]
    meets = {c: pre[c]["vs_control"].get("n", 0) == len(PRE_SEEDS) and pre[c]["vs_control"]["mean"] <= WIN + 1e-12
             and pre[c]["vs_control"]["wins"] >= MIN_WINS for c in HOLDS}  # fmt: skip
    out["decision_cells"] = [c for c in PLAN_CELLS if meets[c]]
    out["extra_cells_meeting_rule"] = [c for c in HOLDS if c not in PLAN_CELLS and meets[c]]
    for c in HOLDS:
        metrics[f"{c.replace('.', '')}_meets_rule"] = float(meets[c])
    out["designed_path"] = {c: elr_knob_metrics({}, STEPS, HOLDS.get(c)) for c in LABELS if c != "control-bar"}
    return out, metrics


def wait_for(deadline: float) -> dict:
    want = {(c, s) for c in LABELS for s in ALL_SEEDS}
    need = {(c, s) for c in REQUIRED for s in PRE_SEEDS}
    while True:
        rows = by_label(ls_index(INDEX))
        missing = sorted((c, s) for c, s in want if s not in rows.get(LABELS[c], {}))
        if not missing or time.time() > deadline:
            if missing:
                log(f"fh entries still missing at the deadline: {missing}")
            return rows
        log(f"waiting for {len(missing)} fh entries ({len([m for m in missing if m in need])} pre-registered), "
            f"e.g. {missing[:4]}")
        time.sleep(600)


def flat_context() -> dict:
    """j12414's flat cells vs their same-index control (the flat side of the area-matched allocation)."""
    rows = by_label(ls_index(FLAT_INDEX))
    ctrl = rows.get(CTRL_LABEL, {})
    out = {}
    for lab, entries in rows.items():
        if lab.startswith(CTRL_LABEL + "-"):
            out[lab.removeprefix(CTRL_LABEL + "-")] = stats({s: loss(e) - loss(ctrl[s]) for s, e in entries.items()
                                                             if s in ctrl})  # fmt: skip
    return out


def angles(rows: dict) -> dict:
    from experiments.belay_loop.elrs_read import measured_angles

    entries = {(c, s): e for c, lab in LABELS.items() for s, e in rows.get(lab, {}).items()}
    out, errors = measured_angles(entries)
    ctrl = out.get("control-tld", {})
    for v in out.values():
        if ctrl.get("hidden_median_mean") and v.get("hidden_median_mean"):
            v["hidden_mean_ratio_vs_control"] = v["hidden_median_mean"] / ctrl["hidden_median_mean"]
    return {"cells": out, "errors": errors}


def main() -> None:
    run_dir = os.environ.get("LOOP_RUN_DIR", ".")
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "12")) * 3600
    rows = wait_for(deadline)
    own, metrics = own_read(rows)
    complete = all(own["pre"][c]["vs_control" if c != "control-tld" else "vs_bar"].get("n", 0) == len(PRE_SEEDS)
                   for c in REQUIRED)  # fmt: skip
    flat = flat_context()
    ang = angles(rows)
    for c, v in ang["cells"].items():
        for k in ("hidden_median_mean", "head_mean", "hidden_mean_ratio_vs_control"):
            if v.get(k) is not None:
                metrics[f"angle/{c}/{k}"] = v[k]
    for c, st in flat.items():
        if "mean" in st:
            metrics[f"flat_context/{c}_minus_control"] = st["mean"]
    metrics.update(own_complete=float(complete), n_decision_cells=float(len(own["decision_cells"])),
                   angle_read_errors=float(len(ang["errors"])))  # fmt: skip
    if own["decision_cells"]:
        decision = "d5t gets " + ", ".join(own["decision_cells"])
    elif own["extra_cells_meeting_rule"]:
        decision = ("neither plan cell (fh0.1, fh0.2) beats control-tld by 0.002; the added cell(s) "
                    + ", ".join(own["extra_cells_meeting_rule"]) + " meet the rule (not pre-registered: confirm first)")
    else:
        decision = ("no front-heavy cell beats control-tld by 0.002 on seeds 3-6 (3 of 4 lower): with j12414's flat "
                    "cells, the recipe sits at the area-matched optimum from both sides")
    state = {"own": own, "flat_context": flat, "angles": ang, "decision": decision, "labels": LABELS,
             "pre_seeds": list(PRE_SEEDS), "all_seeds": list(ALL_SEEDS)}  # fmt: skip
    with open(os.path.join(run_dir, "result.json"), "w") as f:
        json.dump({"metrics": metrics, "state": state, "cost": 0.0}, f, indent=1, default=str)
    log(decision)
    for key in ("pre", "all"):
        for c in LABELS:
            p = own[key][c]
            log(f"[{key}] {c:12s} vs ctrl {p['vs_control'].get('mean', float('nan')):+.4f} "
                f"(n={p['vs_control'].get('n', 0)}, wins={p['vs_control'].get('wins')}) vs bar "
                f"{p['vs_bar'].get('mean', float('nan')):+.4f} (n={p['vs_bar'].get('n', 0)})")
    if not complete:
        log("fh's pre-registered cells are incomplete (a required cell has no 4-seed pair): not a result")
        sys.exit(3)


if __name__ == "__main__":
    main()
