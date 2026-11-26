# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read of belay-wn node fhq (ruling 2026-11-26, the q ablation): with fh's hold fixed at u_h = 0.2, how does the d512
loss depend on the decay exponent q on its own, and how much of fh's gain is shape versus total angle?

Cells (one commit, nonsi-tld x2.83, seeds 3-6 in each block):
  control-tld (nonsi-tld x2.83), control-bar (the frozen d512 bar: muonc-tld LR x1, decay 0.2, aux 0.05, x2.83),
  fh0.2 (ELR_FH=0.2, q solved so the annealed angle's area is the control's: q = 0.3555 at 10767 updates),
  q0.25 / q0.5 / q0.7 (ELR_FH=0.2 ELR_FH_Q=q: q set directly, so the area moves with q),
  q0.25-fm (ELR_FH_Q=0.25 ELR_FH_FM=1: q = 0.25 with the angle base's floor re-solved to the control's area).
Blocks:
  gpu  index-fhq-j12980, GB200 x4, 10767 updates (the rung default) -- the plan's deciding block.
  tpu  index-fhq-tpu-j12980, v4-512 host, --num-steps 3030 --grad-accum 8 -- an added second horizon on idle TPU
       hosts (bitwise-repeatable hardware); labelled, it does not enter the plan's decision.

Decision (gpu block, q0315-style): a direct-q cell beats fh0.2 when its paired mean minus the same-block fh0.2 is
<= -0.002 with >= 3 of 4 seeds lower, AND the same holds against the pooled fh0.2 (per seed, the mean of this block's
fh0.2 and fh's own GB200 fh0.2 at that seed, index-fh-j12468, f535d572e: the same training code for this cell).
best_q_minus_fh02 = min over q0.25 / q0.5 / q0.7 of that same-block mean (the prediction fhqp1). Shape versus total
angle: q0.25-fm minus fh0.2 (same area, other q) and q0.25-fm minus q0.25 (same q, area restored). A fit of the
per-cell mean (cell minus same-block control) on (ln area, q), over this block's fh cells and, as a second fit, with
fh's area-matched diagonal (fh index fh0.05/0.1/0.2, seeds 3-8; d5f index fh0.2/0.3/0.4, seeds 9-12; GB200) and the
hold u_h as a third regressor. Exits non-zero unless every gpu-block cell has all 4 seeds.

    env LAD_WAIT_H=4 ARM_MODULE=experiments.belay_loop.fhq_read bash experiments/belay_loop/arm.sh cpu
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

from experiments.belay_loop.d5s_read import BAR_LABEL, CTRL_LABEL, loss, stats
from experiments.belay_loop.d5u_read import ls_index
from experiments.belay_loop.speedrun_arm import elr_knob_metrics, log

HOLD = 0.2
SEEDS = (3, 4, 5, 6)
BLOCKS = {"gpu": ("index-fhq-j12980", 10767), "tpu": ("index-fhq-tpu-j12980", 3030)}
DECIDING = "gpu"
CELLS = {  # cell -> (label suffix after CTRL_LABEL, ELR_FH_Q, ELR_FH_FM); control-bar is BAR_LABEL
    "control-tld": ("", None, False),
    "fh0.2": ("-fh0.2", None, False),
    "q0.25": ("-fh0.2-q0.25", 0.25, False),
    "q0.5": ("-fh0.2-q0.5", 0.5, False),
    "q0.7": ("-fh0.2-q0.7", 0.7, False),
    "q0.25-fm": ("-fh0.2-q0.25fm", 0.25, True),
}
LABELS = {**{c: CTRL_LABEL + suf for c, (suf, _, _) in CELLS.items()}, "control-bar": BAR_LABEL}
DIRECT_Q = ("q0.25", "q0.5", "q0.7")
FH_CELLS = ("fh0.2", *DIRECT_Q, "q0.25-fm")
POOL_INDEX = "index-fh-j12468"  # fh's GB200 block (seeds 3-8): control and fh0.2 at the same seeds
DIAGONAL = {  # index -> (steps, seeds, {cell: hold}) of fh's area-matched cells, each against its own block control
    "index-fh-j12468": (10767, (3, 4, 5, 6, 7, 8), {"fh0.05": 0.05, "fh0.1": 0.1, "fh0.2": 0.2}),
    "index-d5f-j12727": (10767, (9, 10, 11, 12), {"fh0.2": 0.2, "fh0.3": 0.3, "fh0.4": 0.4}),
}
WIN, MIN_WINS = -0.002, 3


def key(c: str) -> str:
    return c.replace(".", "").replace("-", "_")


def designed(cell: str, steps: int) -> dict:
    """The cell's annealed angle path summaries (area, q, floor) from the arm's own mirror."""
    if cell == "control-bar":
        return {}
    _, q, fm = CELLS[cell]
    if cell == "control-tld":
        return elr_knob_metrics({}, steps)
    return elr_knob_metrics({}, steps, HOLD, False, q, fm)


def block_read(rows: dict, steps: int, pool: dict | None = None) -> tuple[dict, dict]:
    """rows: label -> seed -> entry of one block; pool: label -> seed -> entry of fh's block (gpu only)."""
    out: dict = {"cells": {}, "steps": steps}
    metrics: dict = {}
    ref = {name: rows.get(LABELS[name], {}) for name in ("control-tld", "control-bar", "fh0.2")}
    pooled_fh = {}
    if pool is not None:
        theirs = pool.get(LABELS["fh0.2"], {})
        for s in SEEDS:
            vals = [loss(d[s]) for d in (ref["fh0.2"], theirs) if s in d]
            if len(vals) == 2:
                pooled_fh[s] = statistics.fmean(vals)
        theirs_c = pool.get(LABELS["control-tld"], {})
        out["fh_block_rerun"] = {
            "control_fhq_minus_fh": stats({s: loss(ref["control-tld"][s]) - loss(theirs_c[s]) for s in SEEDS
                                           if s in ref["control-tld"] and s in theirs_c}),
            "fh02_fhq_minus_fh": stats({s: loss(ref["fh0.2"][s]) - loss(theirs[s]) for s in SEEDS
                                        if s in ref["fh0.2"] and s in theirs})}  # fmt: skip
    for c, lab in LABELS.items():
        mine = rows.get(lab, {})
        d = designed(c, steps)
        cell = {"loss": {str(s): loss(mine[s]) for s in SEEDS if s in mine},
                "hardware": sorted({str(mine[s].get("hardware")) for s in SEEDS if s in mine}),
                "area": d.get("elr_matrix_post_warmup_mean_factor"), "area_ratio": d.get("elr_fh_area_ratio_vs_control",
                                                                                        1.0 if d else None),
                "q": d.get("elr_fh_power"), "floor": d.get("elr_fh_floor")}  # fmt: skip
        for name, r in (("control", ref["control-tld"]), ("bar", ref["control-bar"]), ("fh02", ref["fh0.2"])):
            cell[f"vs_{name}"] = stats({s: loss(mine[s]) - loss(r[s]) for s in SEEDS if s in mine and s in r})
        cell["vs_fh02_pooled"] = stats({s: loss(mine[s]) - pooled_fh[s] for s in SEEDS if s in mine and s in pooled_fh})
        out["cells"][c] = cell
        k = key(c)
        if cell["loss"]:
            metrics[f"{k}_mean_loss"] = statistics.fmean(cell["loss"].values())
        for name in ("control", "bar", "fh02", "fh02_pooled"):
            st = cell[f"vs_{name}"]
            for f in ("mean", "n", "wins", "sd", "lo95", "hi95"):
                if f in st:
                    metrics[f"{k}_minus_{name}_{f}"] = float(st[f])
        for f in ("area", "area_ratio", "q", "floor"):
            if cell[f] is not None:
                metrics[f"path/{k}_{f}"] = float(cell[f])
    full = len(SEEDS)

    def beats_fh(c: str) -> bool:
        refs = ("vs_fh02",) + (("vs_fh02_pooled",) if pool is not None else ())
        return all(out["cells"][c][r].get("n", 0) == full and out["cells"][c][r]["mean"] <= WIN + 1e-12
                   and out["cells"][c][r]["wins"] >= MIN_WINS for r in refs)  # fmt: skip

    out["beats_fh02"] = [c for c in (*DIRECT_Q, "q0.25-fm") if beats_fh(c)]
    means = {c: out["cells"][c]["vs_fh02"]["mean"] for c in DIRECT_Q if "mean" in out["cells"][c]["vs_fh02"]}
    if means:
        best = min(means, key=means.get)
        out["best_q"] = best
        metrics["best_q_minus_fh02"] = means[best]
        metrics["best_q_value"] = CELLS[best][1]
        metrics["best_q_beats_fh02"] = float(best in out["beats_fh02"])
    fm, q25 = out["cells"]["q0.25-fm"], rows.get(LABELS["q0.25"], {})
    fm_rows = rows.get(LABELS["q0.25-fm"], {})
    out["fm_minus_q025"] = stats({s: loss(fm_rows[s]) - loss(q25[s]) for s in SEEDS if s in fm_rows and s in q25})
    for f in ("mean", "n", "wins", "sd"):
        if f in out["fm_minus_q025"]:
            metrics[f"q025_fm_minus_q025_{f}"] = float(out["fm_minus_q025"][f])
    if "mean" in fm["vs_fh02"]:
        # |fm - fh0.2| < 0.002 at equal area: loss follows the area, not q (the plan's "tracks area alone")
        metrics["fm_ties_fh02"] = float(abs(fm["vs_fh02"]["mean"]) < 0.002)
    for c in FH_CELLS:
        metrics[f"{key(c)}_beats_fh02"] = float(c in out["beats_fh02"])
        st = out["cells"][c]["vs_bar"]
        metrics[f"{key(c)}_lead_vs_bar"] = float(st.get("n", 0) == full and st["mean"] <= WIN + 1e-12
                                                 and st["wins"] >= MIN_WINS)  # fmt: skip
    metrics["complete"] = float(all(len(out["cells"][c]["loss"]) == full for c in LABELS))
    return out, metrics


def lstsq(xs: list[list[float]], ys: list[float]) -> dict:
    """Ordinary least squares y = X b (X has its intercept column), by the normal equations; coefficient SEs when
    there are residual degrees of freedom."""
    n, k = len(xs), len(xs[0])
    if n < k:
        return {"n": n, "k": k, "error": "fewer points than coefficients"}
    a = [[sum(x[i] * x[j] for x in xs) for j in range(k)] for i in range(k)]
    b = [sum(x[i] * y for x, y in zip(xs, ys)) for i in range(k)]
    inv = [[float(i == j) for j in range(k)] for i in range(k)]
    m = [row[:] for row in a]
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-14:
            return {"n": n, "k": k, "error": "singular design"}
        m[col], m[piv], inv[col], inv[piv] = m[piv], m[col], inv[piv], inv[col]
        p = m[col][col]
        m[col] = [v / p for v in m[col]]
        inv[col] = [v / p for v in inv[col]]
        for r in range(k):
            if r != col and m[r][col] != 0.0:
                f = m[r][col]
                m[r] = [u - f * v for u, v in zip(m[r], m[col])]
                inv[r] = [u - f * v for u, v in zip(inv[r], inv[col])]
    coef = [sum(inv[i][j] * b[j] for j in range(k)) for i in range(k)]
    resid = [y - sum(c * v for c, v in zip(coef, x)) for x, y in zip(xs, ys)]
    out = {"n": n, "k": k, "coef": coef, "resid": resid, "rss": sum(r * r for r in resid)}
    if n > k:
        s2 = out["rss"] / (n - k)
        out["se"] = [math.sqrt(max(s2 * inv[i][i], 0.0)) for i in range(k)]
    return out


def fits(own: dict, diagonal: list[dict]) -> dict:
    """Fit A (this block's fh cells at u_h = 0.2): d = a + b ln(area ratio) + c (q - 0.3555). Fit B adds fh's
    area-matched diagonal (other holds, each against its own block control) with e (u_h - 0.2)."""
    q0 = own["cells"]["fh0.2"]["q"]
    pts = []
    for c in FH_CELLS:
        cell = own["cells"][c]
        if "mean" in cell["vs_control"] and cell["area_ratio"]:
            pts.append({"cell": c, "hold": HOLD, "area_ratio": cell["area_ratio"], "q": cell["q"],
                        "d": cell["vs_control"]["mean"], "n": cell["vs_control"]["n"]})  # fmt: skip
    out = {"points_fhq": pts, "points_diagonal": diagonal, "q_ref": q0}
    out["A"] = lstsq([[1.0, math.log(p["area_ratio"]), p["q"] - q0] for p in pts], [p["d"] for p in pts])
    both = pts + diagonal
    out["B"] = lstsq([[1.0, math.log(p["area_ratio"]), p["q"] - q0, p["hold"] - HOLD] for p in both],
                     [p["d"] for p in both])  # fmt: skip
    return out


def diagonal_points() -> tuple[list[dict], list[str]]:
    pts, notes = [], []
    for index, (steps, seeds, holds) in DIAGONAL.items():
        rows = ls_index(index, steps)
        ctrl = rows.get(CTRL_LABEL, {})
        for c, h in holds.items():
            mine = rows.get(f"{CTRL_LABEL}-fh{h:g}", {})
            st = stats({s: loss(mine[s]) - loss(ctrl[s]) for s in seeds if s in mine and s in ctrl})
            if not st.get("n"):
                notes.append(f"{index} {c}: no pairs")
                continue
            m = elr_knob_metrics({}, steps, h)
            pts.append({"cell": f"{index}:{c}", "hold": h, "area_ratio": m["elr_fh_area_ratio_vs_control"],
                        "q": m["elr_fh_power"], "d": st["mean"], "n": st["n"]})  # fmt: skip
    return pts, notes


def wait_for(deadline: float) -> dict:
    while True:
        got = {b: ls_index(index, steps) for b, (index, steps) in BLOCKS.items()}
        missing = sorted((b, c, s) for b in BLOCKS for c, lab in LABELS.items() for s in SEEDS
                         if s not in got[b].get(lab, {}))  # fmt: skip
        if not missing or time.time() > deadline:
            if missing:
                log(f"fhq entries still missing at the deadline: {missing}")
            return got
        log(f"waiting for {len(missing)} fhq entries, e.g. {missing[:4]}")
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


def decide(own: dict, metrics: dict) -> str:
    if own["beats_fh02"]:
        direct = [c for c in own["beats_fh02"] if c in DIRECT_Q]
        text = ("direct-q cell(s) beat fh0.2 by >= 0.002 against same-block and pooled fh0.2 (3 of 4): "
                + ", ".join(direct)) if direct else "no direct-q cell beats fh0.2"
        if "q0.25-fm" in own["beats_fh02"]:
            text += "; q0.25-fm (area-matched) beats fh0.2"
        return text
    text = "no direct-q cell beats fh0.2 by 0.002 on 3 of 4 against both references: fh0.2's q stays"
    if metrics.get("fm_ties_fh02") == 1.0:
        text += "; q0.25-fm ties fh0.2 at equal area (loss follows the area along q)"
    elif "q025_fm_minus_fh02_mean" in metrics:
        text += f"; q0.25-fm minus fh0.2 {metrics['q025_fm_minus_fh02_mean']:+.4f} at equal area"
    return text


def main() -> None:
    run_dir = os.environ.get("LOOP_RUN_DIR", ".")
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "4")) * 3600
    got = wait_for(deadline)
    pool = ls_index(POOL_INDEX, BLOCKS[DECIDING][1])
    metrics: dict = {}
    state: dict = {"labels": LABELS, "seeds": list(SEEDS), "blocks": {}}
    for b, (index, steps) in BLOCKS.items():
        own, m = block_read(got[b], steps, pool if b == DECIDING else None)
        if b == DECIDING:
            diag, notes = diagonal_points()
            own["fits"] = fits(own, diag)
            own["diagonal_notes"] = notes
            for name in ("A", "B"):
                f = own["fits"][name]
                for i, coef in enumerate(("intercept", "ln_area", "q", "hold")[: f.get("k", 0)]):
                    if "coef" in f:
                        m[f"fit{name}_{coef}"] = f["coef"][i]
                    if "se" in f:
                        m[f"fit{name}_{coef}_se"] = f["se"][i]
            own["decision"] = decide(own, m)
        ang = angles(got[b])
        own["angles"] = ang
        for c, v in ang["cells"].items():
            for k in ("hidden_median_mean", "head_mean", "hidden_mean_ratio_vs_control"):
                if v.get(k) is not None:
                    m[f"angle/{key(c)}/{k}"] = v[k]
        m["angle_read_errors"] = float(len(ang["errors"]))
        state["blocks"][b] = {"index": index, **own}
        metrics.update(m if b == DECIDING else {f"{b}/{k}": v for k, v in m.items()})
    with open(os.path.join(run_dir, "result.json"), "w") as f:
        json.dump({"metrics": metrics, "state": state, "cost": 0.0}, f, indent=1, default=str)
    for b in BLOCKS:
        blk = state["blocks"][b]
        log(f"== block {b} ({blk['index']}, {blk['steps']} updates)")
        for c in LABELS:
            p = blk["cells"][c]
            log(f"{c:12s} area x{(p['area_ratio'] or float('nan')):.4f} q {p['q'] if p['q'] is not None else '-'} "
                f"vs ctrl {p['vs_control'].get('mean', float('nan')):+.4f} (w{p['vs_control'].get('wins')}) "
                f"vs fh0.2 {p['vs_fh02'].get('mean', float('nan')):+.4f} (w{p['vs_fh02'].get('wins')}) "
                f"vs bar {p['vs_bar'].get('mean', float('nan')):+.4f} (n={p['vs_bar'].get('n', 0)})")
    log(state["blocks"][DECIDING]["decision"])
    if metrics.get("complete") != 1.0:
        log("fhq's gpu block is incomplete (a cell lacks one of seeds 3-6): not a result")
        sys.exit(3)


if __name__ == "__main__":
    main()
