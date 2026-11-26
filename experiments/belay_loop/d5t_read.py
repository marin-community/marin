# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read of belay-wn node d5t (ruling 2026-11-25, step 2): does the best d512 ELR schedule survive 6 fresh paired seeds
(120-125, reserved) against the same-commit WN control and the frozen MuonC + tl-d bar?

Fresh block (one commit, index ``index-d5t-j12758``, H100 x8, 10767 steps, seeds 120-125):
  control-tld  nonsi-tld x2.83, the recipe ELR path
  control-bar  muonc-tld LR x1, decay 0.2, aux 0.05, x2.83 start (r3331's command)
  WN cells     fh0.1, fh0.2, fh0.3, fh0.4 (ELR_FH=u_h: hold the peak angle to u_h, q solved so the annealed area is
               the control's 0.43357), fhas0.1, fhas0.2 (ELR_FH=u_h ELR_AS=0.6: the fh path with fh's own q, tl-d's
               anneal from round(0.6 N), as j12716 and d5f define the cell)
  side cells   side-c-fh0.2, side-c-fhas0.2 (outside the goal): the bar's MuonC + tl-d with the same hold (same q) and
               anneal start on its matrix LR path at its own peak; everything else the bar's.

Every potential candidate is in the fresh block, because d5f's and fhas's screens had not read when it was sent.
The candidate set and the best candidate are fixed from the SCREENS, never from the fresh seeds:
  * fh0.1 and fh0.2 are candidates by fh's read (plan REV j12739).
  * d5f's best and fhas's best join if they meet q0315 in their own screen: paired mean <= -0.002 against BOTH the
    same-block control and the per-seed pooled control (every full-length nonsi-tld x2.83 control at that seed in
    POOL_INDEXES), lower on >= 3/4 of the seeds against each. A screen's best is its qualifying cell with the lowest
    score = max(mean vs same-block, mean vs pooled).
  * best = the candidate with the lowest screen score, pooled over every screen index that ran it.
  * ``D5T_CANDIDATES`` (comma-separated cells) overrides the set if the planner fixes it before the read.
The fresh read then gives, per cell: paired differences vs control-tld and vs control-bar per seed, the 6-seed mean,
its 95% t interval and the count of seeds lower; for the side cells also MuonC's own gain (side - bar) and the WN
gain minus the MuonC gain per seed. Outcome (plan): 1 = best vs bar <= -0.002, lower on >= 4 of 6, both controls at
their known levels; 2 = best vs control-tld <= -0.002, lower on >= 4 of 6; 3 = otherwise. Exits non-zero when either
control or the best candidate lacks a complete 6-seed pair.

    env JAX_PLATFORMS=cpu LAD_WAIT_H=2 ARM_MODULE=experiments.belay_loop.d5t_read bash experiments/belay_loop/arm.sh cpu
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

from experiments.belay_loop.d5f_read import POOL_INDEXES as D5F_POOL
from experiments.belay_loop.d5f_read import pooled_controls
from experiments.belay_loop.d5s_read import BAR_LABEL, CTRL_LABEL, by_label, loss, ls_index, stats
from experiments.belay_loop.speedrun_arm import elr_knob_metrics, log

STEPS = 10767
INDEX = "index-d5t-j12758"
SEEDS = (120, 121, 122, 123, 124, 125)
FH_INDEX, D5F_INDEX, FHAS_INDEX = "index-fh-j12468", "index-d5f-j12727", "index-fhas-j12716"
POOL_INDEXES = tuple(dict.fromkeys((*D5F_POOL, FHAS_INDEX)))
CELL_ENV = {  # fresh cell -> env of its arm (ELR_FH, ELR_AS)
    "fh0.1": {"ELR_FH": "0.1"},
    "fh0.2": {"ELR_FH": "0.2"},
    "fh0.3": {"ELR_FH": "0.3"},
    "fh0.4": {"ELR_FH": "0.4"},
    "fhas0.1": {"ELR_FH": "0.1", "ELR_AS": "0.6"},
    "fhas0.2": {"ELR_FH": "0.2", "ELR_AS": "0.6"},
}
SIDE_ENV = {"side-c-fh0.2": {"ELR_FH": "0.2"}, "side-c-fhas0.2": {"ELR_FH": "0.2", "ELR_AS": "0.6"}}
SIDE_OF = {"side-c-fh0.2": "fh0.2", "side-c-fhas0.2": "fhas0.2"}


def suffix(env: dict) -> str:
    """The ladder's label suffix for these env knobs (d5s's -as<f> first, then fh's -fh<u_h>)."""
    out = f"-as{float(env['ELR_AS']):g}" if "ELR_AS" in env else ""
    return out + (f"-fh{float(env['ELR_FH']):g}" if "ELR_FH" in env else "")


LABELS = {"control-tld": CTRL_LABEL, "control-bar": BAR_LABEL,
          **{c: CTRL_LABEL + suffix(e) for c, e in CELL_ENV.items()},
          **{c: BAR_LABEL + suffix(e) for c, e in SIDE_ENV.items()}}  # fmt: skip
PLAN_CANDIDATES = ("fh0.1", "fh0.2")  # by fh's read (REV j12739)
SCREENS = {  # screen -> (index, the cells it may promote); cell labels are LABELS' (same paths, same suffixes)
    "fh": (FH_INDEX, ("fh0.1", "fh0.2")),
    "d5f": (D5F_INDEX, ("fh0.2", "fh0.3", "fh0.4", "fhas0.2")),
    "fhas": (FHAS_INDEX, ("fhas0.1", "fhas0.2")),
}
WIN = -0.002
FRESH_MIN_WINS = 4
KNOWN = {"control-tld": (2.8530, 0.006), "control-bar": (2.8498, 0.006)}  # d512 levels (fh/d5s/d5f blocks) +- band


def key(c: str) -> str:
    return c.replace(".", "").replace("-", "_")


def q0315(diffs: dict) -> bool:
    return diffs.get("n", 0) >= 3 and diffs["mean"] <= WIN + 1e-12 and diffs["wins"] >= math.ceil(0.75 * diffs["n"])


def screen_read(screen_rows: dict[str, dict], pool: dict[int, dict]) -> dict:
    """screen_rows: index -> label -> seed -> entry. Per cell: pooled-over-screens diffs vs same-block / pooled control,
    per screen its own stats and q0315 verdict, the screen's best qualifying cell, the score."""
    out: dict = {"cells": {}, "screens": {}}
    pairs: dict = {}
    for screen, (index, cells) in SCREENS.items():
        rows = screen_rows.get(index, {})
        ctrl = rows.get(CTRL_LABEL, {})
        res = {}
        for c in cells:
            mine = rows.get(LABELS[c], {})
            vs = {s: loss(mine[s]) - loss(ctrl[s]) for s in mine if s in ctrl}
            vp = {s: loss(mine[s]) - pool[s]["mean"] for s in mine if s in pool}
            st_s, st_p = stats(vs), stats(vp)
            res[c] = {"vs_same": st_s, "vs_pooled": st_p, "meets_q0315": q0315(st_s) and q0315(st_p)}
            if "mean" in st_s and "mean" in st_p:
                res[c]["score"] = max(st_s["mean"], st_p["mean"])
            for s, v in vs.items():
                pairs.setdefault(c, {"same": {}, "pooled": {}})["same"][(index, s)] = v
            for s, v in vp.items():
                pairs.setdefault(c, {"same": {}, "pooled": {}})["pooled"][(index, s)] = v
        ok = {c: r["score"] for c, r in res.items() if r["meets_q0315"] and "score" in r}
        out["screens"][screen] = {"index": index, "cells": res, "best": min(ok, key=ok.get) if ok else None}
    for c, p in pairs.items():
        ms, mp = statistics.fmean(p["same"].values()), statistics.fmean(p["pooled"].values())
        out["cells"][c] = {"n_same": len(p["same"]), "n_pooled": len(p["pooled"]), "mean_same": ms, "mean_pooled": mp,
                           "score": max(ms, mp)}  # fmt: skip
    return out


def select(screen: dict, override: str | None = None) -> tuple[list[str], str | None]:
    """The candidate set and the best candidate, from the screens only (or the override's set)."""
    if override:
        cands = [c.strip() for c in override.split(",") if c.strip()]
        unknown = [c for c in cands if c not in CELL_ENV]
        if unknown:
            raise ValueError(f"D5T_CANDIDATES names cells outside the fresh block: {unknown}")
    else:
        cands = list(PLAN_CANDIDATES)
        for s in ("d5f", "fhas"):
            b = screen["screens"].get(s, {}).get("best")
            if b is not None and b not in cands:
                cands.append(b)
    scored = {c: screen["cells"][c]["score"] for c in cands if c in screen["cells"]}
    best = min(scored, key=scored.get) if scored else (cands[0] if cands else None)
    return cands, best


def fresh_read(rows: dict) -> tuple[dict, dict]:
    """rows: label -> seed -> entry of the fresh index. Every cell vs control-tld and vs control-bar."""
    ctrl, bar = rows.get(CTRL_LABEL, {}), rows.get(BAR_LABEL, {})
    out: dict = {}
    metrics: dict = {}
    for c, lab in LABELS.items():
        mine = rows.get(lab, {})
        vc = {s: loss(mine[s]) - loss(ctrl[s]) for s in SEEDS if s in mine and s in ctrl}
        vb = {s: loss(mine[s]) - loss(bar[s]) for s in SEEDS if s in mine and s in bar}
        cell = {"vs_control": stats(vc), "vs_bar": stats(vb), "loss": {str(s): loss(mine[s]) for s in SEEDS if s in mine},
                "hardware": sorted({str(mine[s].get("hardware")) for s in SEEDS if s in mine})}  # fmt: skip
        if c in SIDE_OF:  # WN gain minus MuonC's gain from the same schedule, per seed
            wn = rows.get(LABELS[SIDE_OF[c]], {})
            cell["wn_gain_minus_c_gain"] = stats({s: (loss(wn[s]) - loss(ctrl[s])) - (loss(mine[s]) - loss(bar[s]))
                                                  for s in SEEDS if all(s in r for r in (wn, ctrl, mine, bar))})  # fmt: skip
        out[c] = cell
        for ref in ("control", "bar"):
            if (c, ref) in (("control-tld", "control"), ("control-bar", "bar"), ("control-bar", "control")):
                continue
            for f in ("mean", "n", "wins", "lo95", "hi95", "sd"):
                if f in cell[f"vs_{ref}"]:
                    metrics[f"{key(c)}_minus_{ref}_{f}"] = float(cell[f"vs_{ref}"][f])
        if "wn_gain_minus_c_gain" in cell:
            for f in ("mean", "n", "lo95", "hi95"):
                if f in cell["wn_gain_minus_c_gain"]:
                    metrics[f"{key(c)}_wn_gain_minus_c_gain_{f}"] = float(cell["wn_gain_minus_c_gain"][f])
        if cell["loss"]:
            metrics[f"{key(c)}_mean_loss"] = statistics.fmean(cell["loss"].values())
    return out, metrics


def decide(fresh: dict, metrics: dict, cands: list[str], best: str | None) -> tuple[int, str, dict]:
    m: dict = {}
    levels = {}
    for c, (want, tol) in KNOWN.items():
        lv = metrics.get(f"{key(c)}_mean_loss")
        levels[c] = lv is not None and abs(lv - want) <= tol
        m[f"{key(c)}_reproduces_known_level"] = float(levels[c])
    if "mean" in fresh["control-tld"]["vs_bar"]:
        m["control_minus_bar_fresh"] = fresh["control-tld"]["vs_bar"]["mean"]
        m["control_minus_bar_fresh_wins"] = float(fresh["control-tld"]["vs_bar"]["wins"])
    for c in cands:
        f = fresh[c]
        m[f"cand/{key(c)}_minus_control_fresh"] = f["vs_control"].get("mean", float("nan"))
        m[f"cand/{key(c)}_minus_bar_fresh"] = f["vs_bar"].get("mean", float("nan"))
    if best is None or fresh[best]["vs_control"].get("n", 0) < len(SEEDS) or fresh[best]["vs_bar"].get("n", 0) < len(SEEDS):
        return 0, f"best candidate {best} lacks a complete {len(SEEDS)}-seed pair", m
    bc, bb = fresh[best]["vs_control"], fresh[best]["vs_bar"]
    m.update(best_minus_control_fresh=bc["mean"], best_minus_bar_fresh=bb["mean"],
             best_minus_control_fresh_wins=float(bc["wins"]), best_minus_bar_fresh_wins=float(bb["wins"]),
             best_minus_control_fresh_lo95=bc["lo95"], best_minus_control_fresh_hi95=bc["hi95"],
             best_minus_bar_fresh_lo95=bb["lo95"], best_minus_bar_fresh_hi95=bb["hi95"])  # fmt: skip
    if bb["mean"] <= WIN + 1e-12 and bb["wins"] >= FRESH_MIN_WINS and all(levels.values()):
        outcome, text = 1, f"{best} beats control-bar on fresh seeds: carry up (elrsc, elrkc, elrl)"
    elif bc["mean"] <= WIN + 1e-12 and bc["wins"] >= FRESH_MIN_WINS:
        outcome, text = 2, (f"{best} beats control-tld but not control-bar by 0.002: the d512-best WN schedule; to d768 "
                            "only against d7c's matched-start bar")
        if bb["mean"] <= WIN + 1e-12 and bb["wins"] >= FRESH_MIN_WINS:
            text += " (it also clears the bar, but a control is off its known level, so outcome 1 cannot count)"
    else:
        outcome, text = 3, f"{best}'s screen lead does not survive fresh seeds: d512 stays at the recipe path"
    m["outcome"] = float(outcome)
    return outcome, text, m


def wait_for(deadline: float) -> dict:
    want = {(c, s) for c in LABELS for s in SEEDS}
    while True:
        rows = by_label(ls_index(INDEX))
        missing = sorted((c, s) for c, s in want if s not in rows.get(LABELS[c], {}))
        if not missing or time.time() > deadline:
            if missing:
                log(f"d5t entries still missing at the deadline: {missing}")
            return rows
        log(f"waiting for {len(missing)} d5t entries, e.g. {missing[:4]}")
        time.sleep(600)


def angles(rows: dict) -> dict:
    from experiments.belay_loop.elrs_read import measured_angles

    entries = {(c, s): e for c, lab in LABELS.items() for s, e in rows.get(lab, {}).items()}
    out, errors = measured_angles(entries)
    return {"cells": out, "errors": errors}


def main() -> None:
    run_dir = os.environ.get("LOOP_RUN_DIR", ".")
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "2")) * 3600
    rows = wait_for(deadline)
    screen_rows = {i: by_label(ls_index(i)) for i in POOL_INDEXES}
    pool = pooled_controls(screen_rows)
    screen = screen_read(screen_rows, pool)
    cands, best = select(screen, os.environ.get("D5T_CANDIDATES"))
    fresh, metrics = fresh_read(rows)
    outcome, decision, dm = decide(fresh, metrics, cands, best)
    metrics.update(dm)
    metrics["n_candidates"] = float(len(cands))
    for c, v in screen["cells"].items():
        metrics[f"screen/{key(c)}_score"] = v["score"]
    designed = {c: elr_knob_metrics({"wu": None, "as": float(e["ELR_AS"]) if "ELR_AS" in e else None, "fl": None},
                                    STEPS, float(e["ELR_FH"])) for c, e in {**CELL_ENV, **SIDE_ENV}.items()}  # fmt: skip
    designed["control-tld"] = elr_knob_metrics({}, STEPS)
    for c, d in designed.items():
        metrics[f"path/{key(c)}_area"] = d["elr_matrix_post_warmup_mean_factor"]
    ang = angles(rows)
    for c, v in ang["cells"].items():
        for k in ("hidden_median_mean", "head_mean"):
            if v.get(k) is not None:
                metrics[f"angle/{key(c)}/{k}"] = v[k]
    metrics["angle_read_errors"] = float(len(ang["errors"]))
    state = {"candidates": cands, "best": best, "screen": screen, "fresh": fresh, "decision": decision,
             "labels": LABELS, "seeds": list(SEEDS), "angles": ang,
             "pooled_controls": {str(s): v for s, v in pool.items()}}  # fmt: skip
    with open(os.path.join(run_dir, "result.json"), "w") as f:
        json.dump({"metrics": metrics, "state": state, "cost": 0.0}, f, indent=1, default=str)
    log(f"candidates {cands}; best (screen score) {best}; {decision}")
    for c in LABELS:
        p = fresh[c]
        log(f"{c:15s} vs ctrl {p['vs_control'].get('mean', float('nan')):+.4f} (wins={p['vs_control'].get('wins')}) "
            f"vs bar {p['vs_bar'].get('mean', float('nan')):+.4f} (wins={p['vs_bar'].get('wins')}, "
            f"n={p['vs_bar'].get('n', 0)})")
    complete = outcome != 0 and all(len(fresh[c]["loss"]) == len(SEEDS) for c in ("control-tld", "control-bar"))
    incomplete = [c for c in (*cands, *SIDE_OF) if len(fresh[c]["loss"]) < len(SEEDS)]
    if incomplete:
        log(f"cells without all {len(SEEDS)} seeds (reported, not deciding unless best): {incomplete}")
    if not complete:
        log("d5t's controls or best candidate are incomplete: not a result")
        sys.exit(3)


if __name__ == "__main__":
    main()
