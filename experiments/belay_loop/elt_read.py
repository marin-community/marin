# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read of belay-wn node elt (plan rewritten by j13199): the d512 step-(1) certification block and counting block.

Block: d512 ladder, N = 10767, seeds 172-177, one LAD_INDEX (ELT_INDEX), H100. Cells (all WN cells nonsi-tld x2.83,
c = 1 unless named):
  control-tld   the WN recipe control
  control-bar   the frozen d512 MuonC bar (muonc-tld LR x1, decay 0.2, aux 0.05, x2.83 start)
  fh0.2, fh0.1  ELR_FH (q solved to the control's area)
  opt-fp        FHPMB's fixed-peak optimum (ELR_TABLE, elt_tables/elt_sequences.json, made by elt_seq r9520)
  opt-os        FHPMB's optimum with the cap relaxed before u = 0.125 (early overshoot, ruling 2026-11-26)
  dis1, dis2    the two probe paths where FHPMB / FHMB / FH disagree most inside FHPMB's rankable region
  wn-max        hyb-an (bar's AdamW fallbacks) + hlw's d512 head constant (c = 1.6955231892511016) + opt-os

(a) Certification (ruling 2026-11-26, q0355): opt-fp and opt-os minus fh0.2, paired; TOST at margin 0.001 (90% CI
    inside +-0.001) and non-inferiority (upper 90% bound < +0.001). step1_closes = 1 when either is non-inferior;
    replaces_fh02 names a cell with mean <= -0.001 and at least 4 of 6 seeds lower.
(b) Prospective test of the registered predictions (elt_sequences.json "predictions", per model): per cell, the
    measured mean minus the control against the predicted gain, z = (meas - pred) / sqrt(SE_meas^2 + SE_pred^2);
    chi-square over the cells with its p, max |z|, Spearman of predicted vs measured; the same for the difference from
    fh0.2.
(c) Bar: wn-max and the best schedule cell (lowest mean minus control among fh0.2, fh0.1, opt-fp, opt-os, dis1, dis2)
    against the bar, by direct paired contrast (counts at mean <= -0.002 with >= 4 of 6 lower) and by the w0018 / q0352
    two-stage estimate: in-block minus control + the random-effects d512 N = 10767 control-minus-bar gap from gapr's
    frozen snapshot (gapr_ledger.jsonl, 2026-11-26T21:14Z, the same file r9444 / eda4be71a read), same hardware
    stratum, this block left out; conditions (2) heterogeneity p >= 0.05 with this block, (3) >= 4 in-block pairs,
    (4) estimate <= -0.002 with upper 95% < 0, (5) the direct 95% CI contains it with a negative mean, and q0352's
    tau upper 95% <= 0.001 and this block's own gap inside the leave-block-out 95% prediction interval.
Exits non-zero unless every cell has at least 4 seeds.

    env LAD_WAIT_H=8 ARM_MODULE=experiments.belay_loop.elt_read bash experiments/belay_loop/arm.sh cpu
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from experiments.belay_loop import gapr_read as G
from experiments.belay_loop import speedrun_arm as sa
from experiments.belay_loop.d5s_read import BAR_LABEL, CTRL_LABEL, R0, loss, stats
from experiments.belay_loop.d5u_read import ls_index
from experiments.belay_loop.speedrun_arm import log

STEPS = 10767
SEEDS = (172, 173, 174, 175, 176, 177)
INDEX = os.environ.get("ELT_INDEX", "index-elt-j13210")
LAD_ROOT = "s3://marin-us-east-04a/kaiyuew/research-loop"
TABLE = "experiments/belay_loop/elt_tables/elt_sequences.json"
TABLE_CELLS = ("opt-fp", "opt-os", "dis1", "dis2")
SCHEDULE_CELLS = ("fh0.2", "fh0.1", *TABLE_CELLS)
MARGIN, WIN, MIN_WINS = 0.001, -0.002, 4
T95 = [6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812]  # one-sided 95% (two-sided 90%)
PRED_KEY = {"control-tld": "recipe", "fh0.2": "fh0.2", "fh0.1": "fh0.1", **{c: c for c in TABLE_CELLS}}
BAR_ARGS = "--variant muonc-tld --lr-mult 1.0 --matrix-wd 0.2 --aux-wd 0.05 --mc-init-mult 2.8284271247461903"
WN_ARGS = "--variant nonsi-tld --r0-mult 2.8284271247461903"
MAX_ARGS = "--variant hyb-an-hlw-d512 --aux-wd 0.05 --r0-mult 2.8284271247461903"


def cell_env(cell: str) -> dict:
    if cell in ("fh0.2", "fh0.1"):
        return {"ELR_FH": cell[2:]}
    if cell in TABLE_CELLS:
        return {"ELR_TABLE": TABLE, "ELR_TABLE_SEQ": cell}
    if cell == "wn-max":
        return {"ELR_TABLE": TABLE, "ELR_TABLE_SEQ": "opt-os"}
    return {}


def arm_command(cell: str, seed: int, index: str = INDEX) -> str:
    """The exact arm command of a cell (the launch writes the same strings)."""
    env = " ".join(f"{k}={v}" for k, v in {"LAD_INDEX": f"{LAD_ROOT}/{index}", "PSN_SLICE_NORMS": "1",
                                            **cell_env(cell)}.items())  # fmt: skip
    args = BAR_ARGS if cell == "control-bar" else MAX_ARGS if cell == "wn-max" else WN_ARGS
    return f"env {env} bash experiments/belay_loop/arm.sh gpu ladder --rung d512 {args} --seed {seed}"


CELLS = ("control-tld", "control-bar", *SCHEDULE_CELLS, "wn-max")


def labels() -> dict:
    out = {"control-tld": CTRL_LABEL, "control-bar": BAR_LABEL, "fh0.2": CTRL_LABEL + "-fh0.2", "fh0.1": CTRL_LABEL + "-fh0.1"}
    for c in TABLE_CELLS:
        t = sa.elt_table_from_env(cell_env(c))
        out[c] = CTRL_LABEL + f"-t{c}-{t['digest']}"
    t = sa.elt_table_from_env(cell_env("wn-max"))
    out["wn-max"] = sa.ladder_label("hyb-an-hlw-d512", 1.0, 0.1, 0.05, STEPS, r0_mult=R0)[0] + f"-topt-os-{t['digest']}"
    return out


def tost(d: dict) -> dict:
    st = stats(d)
    if st.get("n", 0) < 2:
        return st
    half = T95[min(st["n"] - 2, len(T95) - 1)] * st["sd"] / math.sqrt(st["n"])
    st.update(lo90=st["mean"] - half, hi90=st["mean"] + half)
    st["equivalent_0.001"] = st["lo90"] > -MARGIN and st["hi90"] < MARGIN
    st["noninferior_0.001"] = st["hi90"] < MARGIN
    st["beats_by_0.001"] = st["mean"] <= -MARGIN and st["wins"] >= MIN_WINS
    return st


def spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None

    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        for k, i in enumerate(order):
            r[i] = float(k)
        return r

    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


def prospective(cells: dict, preds: dict, ref: str) -> dict:
    """ref 'control': cell minus control against gain; 'fh0.2': cell minus fh0.2 against minus_fh02."""
    rows, chi2 = {}, 0.0
    for c, pk in PRED_KEY.items():
        if c == ref or (ref == "fh0.2" and c == "control-tld") or pk not in preds:
            continue
        st = cells[c]["vs_control" if ref == "control" else "vs_fh02"]
        if st.get("n", 0) < 2:
            continue
        se_m = st["sd"] / math.sqrt(st["n"])
        p = preds[pk]
        pred, se_p = (p["gain"], p["se"]) if ref == "control" else (p["minus_fh02"], p["minus_fh02_se"])
        z = (st["mean"] - pred) / math.sqrt(se_m**2 + se_p**2)
        rows[c] = {"meas": st["mean"], "se_meas": se_m, "pred": pred, "se_pred": se_p, "z": z}
        chi2 += z * z
    k = len(rows)
    out = {"cells": rows, "k": k}
    if k:
        out.update(chi2=chi2, p=G.chi2_sf(chi2, k), max_abs_z=max(abs(r["z"]) for r in rows.values()),
                   spearman=spearman([r["pred"] for r in rows.values()], [r["meas"] for r in rows.values()]))
    return out


def pseudo_row(cell: str, seed: int, e: dict) -> dict:
    return {"id": f"elt:{cell}:s{seed}", "node": "elt", "status": "done", "command": arm_command(cell, seed),
            "hardware": e.get("hardware"), "commit": "elt", "flags": [],
            "metrics": {"validation_loss": loss(e), "steps": float(e.get("num_steps", STEPS)),
                        "grad_accum_microbatches": e.get("grad_accum_microbatches") or 1}}  # fmt: skip


def bar_two_stage(rows_by_cell: dict) -> dict:
    """gapr's pairing on its frozen snapshot + this block, d512_n10767, this block's hardware stratum."""
    snap = [json.loads(x) for x in open(Path(G.HERE) / "gapr_ledger.jsonl")]
    mine = [pseudo_row(c, s, e) for c, d in rows_by_cell.items() for s, e in d.items()]
    hw = sorted({r["hardware"] for r in mine})
    if len(hw) != 1:
        return {"error": f"block spans hardware {hw}"}
    cls = []
    for r in snap + mine:
        if r.get("status") != "done":
            continue
        c = G.classify(r)
        if c.get("ok") and c["setting"] == f"d512_n{STEPS}" and c["hw"] == hw[0]:
            c["cell"] = r["id"].split(":")[1] if str(r["id"]).startswith("elt:") else None
            cls.append(c)
    cells: dict = defaultdict(lambda: defaultdict(list))
    for c in cls:
        role = c["role"] if c["role"] in ("control", "bar") else "other"
        if c["node"] == "elt" and c["cell"] not in ("control-tld", "control-bar"):
            role = c["cell"]
        cells[(c["node"], c["seed"])][role].append(c)
    raw = [G.make_pair(v["control"], v["bar"], "control", "bar") for k, v in sorted(cells.items())
           if "control" in v and "bar" in v]  # fmt: skip
    pairs = G.merge_shared(raw)
    without = [p for p in pairs if p["node"] != "elt"]
    vals, blocks = [p["diff"] for p in pairs], [p["node"] for p in pairs]
    het = G.heterogeneity(vals, blocks)
    tau = G.q_profile_tau(vals, blocks)
    loo = G.loo_prediction_check(vals, blocks).get("elt", {})
    out = {"hardware": hw[0], "gap_pairs_with_block": len(pairs), "gap_pairs_without_block": len(without),
           "gap_blocks_without_block": sorted({p["node"] for p in without}),
           "gap_without_block": G.re_mean([p["diff"] for p in without], [p["node"] for p in without]),
           "heterogeneity_p_with_block": het.get("p_F"), "tau_hi95_with_block": tau.get("tau_hi95"),
           "own_gap_inside_loo_pi": loo.get("inside"), "loo": loo, "candidates": {}}  # fmt: skip
    ctrl = {k: v["control"] for k, v in cells.items() if "control" in v}
    bar = {k: v["bar"] for k, v in cells.items() if "bar" in v}
    for cand in ("wn-max", *SCHEDULE_CELLS):
        cc = {k: v[cand] for k, v in cells.items() if cand in v}
        if not cc:
            continue
        ts = G.two_stage(cc, ctrl, bar, f"d512_n{STEPS}", without, het.get("p_F"))
        res = ts.get("blocks", {}).get("elt", {}).get("two_stage", {})
        if res:
            res["cond_q0352_tau_hi95_le_0.001"] = tau.get("tau_hi95") is not None and tau["tau_hi95"] <= 0.001
            res["cond_q0352_own_gap_inside_pi"] = bool(loo.get("inside"))
            res["counts"] = all(v for k, v in res.items() if k.startswith("cond"))
        out["candidates"][cand] = res
    return out


def main() -> None:
    t0 = time.time()
    lab = labels()
    table = json.loads(Path(TABLE).read_text())
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "0")) * 3600
    want = {(c, s) for c in CELLS for s in SEEDS}
    while True:
        got = ls_index(INDEX, STEPS)
        missing = sorted((c, s) for c, s in want if s not in got.get(lab[c], {}))
        if not missing or time.time() > deadline:
            break
        log(f"elt: {len(missing)} entries missing; waiting")
        time.sleep(600)
    rows = {c: {s: got[lab[c]][s] for s in SEEDS if s in got.get(lab[c], {})} for c in CELLS}
    if missing:
        log(f"elt: missing at the deadline: {missing}")
    report: dict = {"labels": lab, "index": INDEX, "missing": missing, "cells": {}}
    metrics: dict = {}
    state: dict = {}
    ctrl, bar, fh = rows["control-tld"], rows["control-bar"], rows["fh0.2"]
    for c in CELLS:
        mine = rows[c]
        cell = {"loss": {str(s): loss(e) for s, e in mine.items()},
                "hardware": sorted({str(e.get("hardware")) for e in mine.values()})}
        for name, r in (("control", ctrl), ("bar", bar), ("fh02", fh)):
            cell[f"vs_{name}"] = stats({s: loss(mine[s]) - loss(r[s]) for s in SEEDS if s in mine and s in r})
        report["cells"][c] = cell
        k = c.replace(".", "").replace("-", "_")
        if mine:
            metrics[f"{k}_mean_loss"] = statistics.fmean(loss(e) for e in mine.values())
            metrics[f"{k}_n"] = float(len(mine))
            state[f"tokens_per_second/{k}"] = statistics.fmean(float(e.get("tokens_per_second") or 0) for e in mine.values())
        for name in ("control", "bar", "fh02"):
            for f in ("mean", "n", "wins", "sd", "lo95", "hi95"):
                if f in cell[f"vs_{name}"]:
                    metrics[f"{k}_minus_{name}_{f}"] = float(cell[f"vs_{name}"][f])
        if c in TABLE_CELLS or c == "wn-max":
            tm = sa.elt_table_metrics(sa.elt_table_from_env(cell_env(c)), STEPS)
            state[f"effective_angular_step_area_ratio/{k}"] = tm["elt_area_ratio_vs_control"]
            metrics[f"path/{k}_area_ratio"] = tm["elt_area_ratio_vs_control"]
            metrics[f"path/{k}_factor_at_0.05"] = tm["elr_matrix_factor_at_0.05"]
    # (a) certification
    cert = {}
    for c in ("opt-fp", "opt-os"):
        cert[c] = tost({s: loss(rows[c][s]) - loss(fh[s]) for s in SEEDS if s in rows[c] and s in fh})
        k = c.replace("-", "_")
        for f in ("mean", "n", "wins", "lo90", "hi90"):
            if f in cert[c]:
                metrics[f"cert/{k}_minus_fh02_{f}"] = float(cert[c][f])
        for f in ("equivalent_0.001", "noninferior_0.001", "beats_by_0.001"):
            metrics[f"cert/{k}_{f}"] = float(bool(cert[c].get(f)))
    metrics["step1_closes"] = float(any(cert[c].get("noninferior_0.001") for c in cert))
    better = [c for c in cert if cert[c].get("beats_by_0.001")]
    metrics["replaces_fh02"] = float(bool(better))
    report["certification"] = {**cert, "replaces_fh02": better}
    # (b) prospective test
    report["prospective"] = {}
    for model, preds in table["predictions"].items():
        for ref in ("control", "fh0.2"):
            pr = prospective(report["cells"], preds, ref)
            report["prospective"][f"{model}/{ref}"] = pr
            for f in ("chi2", "p", "max_abs_z", "spearman", "k"):
                if pr.get(f) is not None:
                    metrics[f"prosp/{model}/{ref}/{f}"] = float(pr[f])
            for c, r in pr["cells"].items():
                metrics[f"prosp/{model}/{ref}/{c}/z"] = r["z"]
    # (c) bar
    means = {c: report["cells"][c]["vs_control"].get("mean") for c in SCHEDULE_CELLS}
    means = {c: v for c, v in means.items() if v is not None}
    best = min(means, key=means.get) if means else None
    report["best_schedule_cell"] = best
    for name, c in (("wnmax", "wn-max"), ("best_schedule", best)):
        if c is None:
            continue
        d = report["cells"][c]["vs_bar"]
        if "mean" in d:
            metrics[f"{name}_minus_bar_direct"] = d["mean"]
            metrics[f"{name}_minus_bar_direct_wins"] = float(d["wins"])
            metrics[f"{name}_minus_bar_direct_n"] = float(d["n"])
            metrics[f"{name}_minus_bar_direct_counts"] = float(d["mean"] <= WIN + 1e-12 and d["wins"] >= MIN_WINS)
    try:
        report["two_stage"] = bar_two_stage(rows)
        for c, res in report["two_stage"].get("candidates", {}).items():
            k = c.replace(".", "").replace("-", "_")
            for f in ("estimate", "se", "hi95"):
                if f in res:
                    metrics[f"two_stage/{k}_{f}"] = float(res[f])
            if "counts" in res:
                metrics[f"two_stage/{k}_counts"] = float(res["counts"])
        ts = report["two_stage"]
        if ts.get("gap_without_block"):
            metrics["two_stage/gap_without_block_mean"], metrics["two_stage/gap_without_block_se"] = ts["gap_without_block"]
        for f in ("heterogeneity_p_with_block", "tau_hi95_with_block"):
            if ts.get(f) is not None:
                metrics[f"two_stage/{f}"] = float(ts[f])
    except Exception as exc:  # noqa: BLE001
        report["two_stage"] = {"error": repr(exc)}
        log(f"two-stage failed: {exc!r}")
    if "opt_os_minus_control_mean" in metrics:
        metrics["opt_os_minus_control"] = metrics["opt_os_minus_control_mean"]
    metrics["cost_h"] = (time.time() - t0) / 3600
    run_dir = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "elt_report.json").write_text(json.dumps(report, indent=1, default=str))
    clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and math.isfinite(float(v))}
    (run_dir / "result.json").write_text(json.dumps({"metrics": clean, "state": state, "cost": clean["cost_h"],
                                                     "tracking_url": ""}, indent=1))
    print(json.dumps({"certification": report["certification"], "best": best,
                      "two_stage": report.get("two_stage")}, indent=1, default=str), flush=True)
    print(json.dumps(clean, indent=1), flush=True)
    short = [c for c in CELLS if len(rows[c]) < 4]
    if short:
        log(f"elt: cells with fewer than 4 seeds: {short}")
        sys.exit(1)


if __name__ == "__main__":
    main()
