# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read of belay-wn node d5f: around fh's d512 gain (hold the peak to u_h at the recipe's area), does a longer hold
(fh0.3, fh0.4) or the hold combined with an earlier tl-d anneal start (fh0.2 + as0.6) beat the WN control by more,
and the frozen MuonC + tl-d bar by 0.002?

Cells (one commit, index ``index-d5f-j12727``, GB200 x4, 10767 steps, seeds 9-12 as one block):
  control-tld (nonsi-tld x2.83), control-bar (muonc-tld LR x1, decay 0.2, aux 0.05, x2.83 start: r3331's command),
  fh0.2 (repeat of fh's cell), fh0.3, fh0.4 (ELR_FH=u_h, q solved so the annealed angle's area is the control's),
  fh0.2+as0.6 (ELR_FH=0.2 ELR_AS=0.6: fh0.2's own q, the anneal from 0.6 N on top; area 0.4192 vs 0.4336) -- the
  plan's cells; added: fh0.2+as0.6m (ELR_FH_MATCH=own: q re-solved under the 0.6 N anneal, area 0.4336) and
  control-tld-rep (a second control on the same seeds in ``index-d5f-j12727-rep``, so the per-seed pooled control
  has two members at seeds 9-12 and the same-block rerun spread is measured).

q0315 promotion rule: paired mean <= -0.002 against BOTH the same-block control-tld and the per-seed pooled control
(every full-length nonsi-tld x2.83 control at that seed in POOL_INDEXES), lower on >= 3 of 4 seeds against each.
best = the plan cell with the lowest max(mean vs same, mean vs pooled); best_minus_control is its mean vs the
same-block control, best_minus_bar its mean vs control-bar. A cell 0.002 or more below the bar on >= 3 of 4 seeds is
flagged as d5t's lead candidate. Exits non-zero when a plan cell or either control lacks a complete 4-seed pair.

    env LAD_WAIT_H=12 ARM_MODULE=experiments.belay_loop.d5f_read bash experiments/belay_loop/arm.sh cpu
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
INDEX = "index-d5f-j12727"
REP_INDEX = "index-d5f-j12727-rep"  # the replicate control (same tag, so it needs its own index)
SEEDS = (9, 10, 11, 12)
# Every index that may hold a full-length d512 nonsi-tld x2.83 control (CTRL_LABEL); the pooled control at a seed is
# the mean of all such entries at that seed (at seeds 9-12, in practice this block's control and its replicate).
POOL_INDEXES = (INDEX, REP_INDEX, "index-fh-j12468", "index-d5s-a", "index-d5s-b", "index-flat-j12414",
                "index-elr-j12412", "index-elr-j12165", "index-mas-j12241", "index-dith-j12274", "index-sigb-j12274")
CELLS = {  # cell -> (label, env of its arm: ELR_FH, ELR_AS, ELR_FH_MATCH)
    "fh0.2": (f"{CTRL_LABEL}-fh0.2", {"ELR_FH": "0.2"}),
    "fh0.3": (f"{CTRL_LABEL}-fh0.3", {"ELR_FH": "0.3"}),
    "fh0.4": (f"{CTRL_LABEL}-fh0.4", {"ELR_FH": "0.4"}),
    "fh0.2+as0.6": (f"{CTRL_LABEL}-as0.6-fh0.2", {"ELR_FH": "0.2", "ELR_AS": "0.6"}),
    "fh0.2+as0.6m": (f"{CTRL_LABEL}-as0.6-fh0.2m", {"ELR_FH": "0.2", "ELR_AS": "0.6", "ELR_FH_MATCH": "own"}),
}
PLAN_CELLS = ("fh0.2", "fh0.3", "fh0.4", "fh0.2+as0.6")
LABELS = {"control-tld": CTRL_LABEL, "control-bar": BAR_LABEL, **{c: lab for c, (lab, _) in CELLS.items()}}
WIN, MIN_WINS = -0.002, 3


def key(c: str) -> str:
    return c.replace(".", "").replace("+", "_")


def pooled_controls(pool_rows: dict[str, dict]) -> dict[int, dict]:
    """pool_rows: index -> label -> seed -> entry. Per seed: the mean control loss and its members."""
    out: dict = {}
    for index, rows in pool_rows.items():
        for s, e in rows.get(CTRL_LABEL, {}).items():
            out.setdefault(s, {"members": {}})["members"][index] = loss(e)
    for v in out.values():
        v["mean"] = statistics.fmean(v["members"].values())
        v["n"] = len(v["members"])
    return out


def own_read(rows: dict, pool: dict[int, dict]) -> tuple[dict, dict]:
    """rows: label -> seed -> entry of the node's own index; pool: pooled_controls(...)."""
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
                "seeds_002_below_bar": sum(v <= WIN + 1e-12 for v in vb.values()),
                "hardware": sorted({str(mine[s].get("hardware")) for s in SEEDS if s in mine})}  # fmt: skip
        out["cells"][c] = cell
        for ref in ("control", "pooled", "bar"):
            st = cell[f"vs_{ref}"]
            if (c, ref) in (("control-tld", "control"), ("control-bar", "bar")):
                continue
            for f in ("mean", "n", "wins", "lo95", "hi95", "sd"):
                if f in st:
                    metrics[f"{key(c)}_minus_{ref}_{f}"] = float(st[f])
        if cell["loss"]:
            metrics[f"{key(c)}_mean_loss"] = statistics.fmean(cell["loss"].values())
    meets, lead = {}, {}
    for c in CELLS:
        cell = out["cells"][c]
        meets[c] = all(cell[r].get("n", 0) == len(SEEDS) and cell[r]["mean"] <= WIN + 1e-12
                       and cell[r]["wins"] >= MIN_WINS for r in ("vs_control", "vs_pooled"))  # fmt: skip
        lead[c] = cell["vs_bar"].get("n", 0) == len(SEEDS) and cell["seeds_002_below_bar"] >= MIN_WINS
        metrics[f"{key(c)}_meets_rule"] = float(meets[c])
        metrics[f"{key(c)}_lead_vs_bar"] = float(lead[c])
    score = {c: max(out["cells"][c]["vs_control"]["mean"], out["cells"][c]["vs_pooled"]["mean"])
             for c in PLAN_CELLS if "mean" in out["cells"][c]["vs_control"] and "mean" in out["cells"][c]["vs_pooled"]}
    if score:
        best = min(score, key=score.get)
        out["best"] = best
        metrics["best_minus_control"] = out["cells"][best]["vs_control"]["mean"]
        metrics["best_minus_pooled"] = out["cells"][best]["vs_pooled"]["mean"]
        if "mean" in out["cells"][best]["vs_bar"]:
            metrics["best_minus_bar"] = out["cells"][best]["vs_bar"]["mean"]
    if "mean" in out["cells"]["control-tld"]["vs_bar"]:
        metrics["control_minus_bar"] = out["cells"]["control-tld"]["vs_bar"]["mean"]
    out["candidates"] = [c for c in PLAN_CELLS if meets[c]]
    out["lead_candidates"] = [c for c in PLAN_CELLS if meets[c] and lead[c]]
    out["added_cells_meeting_rule"] = [c for c in CELLS if c not in PLAN_CELLS and meets[c]]
    out["designed_path"] = {}
    for c, (_, env) in CELLS.items():
        knobs = {"wu": None, "as": float(env["ELR_AS"]) if "ELR_AS" in env else None, "fl": None}
        out["designed_path"][c] = elr_knob_metrics(knobs, STEPS, float(env["ELR_FH"]), env.get("ELR_FH_MATCH") == "own")
    out["designed_path"]["control-tld"] = elr_knob_metrics({}, STEPS)
    for c, m in out["designed_path"].items():
        metrics[f"path/{key(c)}_area"] = m["elr_matrix_post_warmup_mean_factor"]
        metrics[f"path/{key(c)}_q"] = m["elr_fh_power"]
    metrics.update(n_candidates=float(len(out["candidates"])), n_lead_candidates=float(len(out["lead_candidates"])))
    return out, metrics


def rerun_spread(rows: dict, rep_rows: dict) -> dict:
    """The same-block same-seed control rerun: control-tld-rep minus control-tld per seed."""
    a, b = rows.get(CTRL_LABEL, {}), rep_rows.get(CTRL_LABEL, {})
    return stats({s: loss(b[s]) - loss(a[s]) for s in SEEDS if s in a and s in b})


def wait_for(deadline: float) -> tuple[dict, dict]:
    want = {(c, s) for c in LABELS for s in SEEDS}
    while True:
        rows, rep = by_label(ls_index(INDEX)), by_label(ls_index(REP_INDEX))
        missing = sorted((c, s) for c, s in want if s not in rows.get(LABELS[c], {}))
        missing += sorted(("control-tld-rep", s) for s in SEEDS if s not in rep.get(CTRL_LABEL, {}))
        if not missing or time.time() > deadline:
            if missing:
                log(f"d5f entries still missing at the deadline: {missing}")
            return rows, rep
        log(f"waiting for {len(missing)} d5f entries, e.g. {missing[:4]}")
        time.sleep(600)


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
    rows, rep = wait_for(deadline)
    pool_rows = {i: by_label(ls_index(i)) for i in POOL_INDEXES if i not in (INDEX, REP_INDEX)}
    pool_rows.update({INDEX: rows, REP_INDEX: rep})
    pool = pooled_controls(pool_rows)
    own, metrics = own_read(rows, pool)
    spread = rerun_spread(rows, rep)
    for f in ("mean", "n", "sd"):
        if f in spread:
            metrics[f"control_rep_minus_control_{f}"] = float(spread[f])
    if spread.get("n"):
        metrics["control_rep_minus_control_max_abs"] = max(abs(v) for v in spread["per_seed"].values())
    complete = all(own["cells"][c]["vs_control" if c != "control-tld" else "vs_bar"].get("n", 0) == len(SEEDS)
                   for c in ("control-tld", *PLAN_CELLS)) and all(  # fmt: skip
        own["cells"][c]["vs_pooled"].get("n", 0) == len(SEEDS) for c in PLAN_CELLS)
    ang = angles(rows)
    for c, v in ang["cells"].items():
        for k in ("hidden_median_mean", "head_mean", "hidden_mean_ratio_vs_control"):
            if v.get(k) is not None:
                metrics[f"angle/{key(c)}/{k}"] = v[k]
    metrics.update(own_complete=float(complete), angle_read_errors=float(len(ang["errors"])))
    if own["candidates"]:
        decision = "d5t candidates (q0315, both controls): " + ", ".join(own["candidates"])
        if own["lead_candidates"]:
            decision += "; 0.002 below the bar on >= 3 of 4 seeds (d5t lead): " + ", ".join(own["lead_candidates"])
    else:
        decision = ("no plan cell beats control-tld by 0.002 against both controls on 3 of 4 seeds: longer holds and "
                    "the combination add nothing beyond fh0.1/fh0.2")
    if own["added_cells_meeting_rule"]:
        decision += "; added cell(s) meeting the rule (not pre-registered): " + ", ".join(own["added_cells_meeting_rule"])
    state = {"own": own, "pooled_controls": {str(s): v for s, v in pool.items()}, "control_rerun": spread,
             "angles": ang, "decision": decision, "labels": LABELS, "seeds": list(SEEDS)}  # fmt: skip
    with open(os.path.join(run_dir, "result.json"), "w") as f:
        json.dump({"metrics": metrics, "state": state, "cost": 0.0}, f, indent=1, default=str)
    log(decision)
    for c in LABELS:
        p = own["cells"][c]
        log(f"{c:14s} vs ctrl {p['vs_control'].get('mean', float('nan')):+.4f} (wins={p['vs_control'].get('wins')}) "
            f"vs pooled {p['vs_pooled'].get('mean', float('nan')):+.4f} (wins={p['vs_pooled'].get('wins')}) "
            f"vs bar {p['vs_bar'].get('mean', float('nan')):+.4f} (n={p['vs_bar'].get('n', 0)})")
    log(f"control rerun spread (rep - ctrl): {spread}")
    if not complete:
        log("d5f's plan cells are incomplete (a required cell has no 4-seed pair): not a result")
        sys.exit(3)


if __name__ == "__main__":
    main()
