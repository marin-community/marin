# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node elrs: at the d512 speedrun (3030 steps), does changing only nonsi's ELR shape (matrix and head
angular step) at the fixed peak and step count beat the frozen MuonC + tl-d bar?

Cells (all in ``LAD_INDEX`` = index-elrs, one commit, H100, seeds 0-2; entries ``d512-<label>-s<seed>-n3030.json``):
  control_tld   nonsi-tld x2.83 unchanged (power-0.7 path + tl-d's s^2 head and late matrix anneal)
  control_bar   the frozen bar: muonc-tld, matrix decay 0.2, aux decay 0.05, LR x1, init x2.83 (mci's mcx283)
  <shape>-hg    nonsi x2.83 with matrices AND head on peak * g(u) after the recipe's 1% warmup (ELR_HEAD=g)
  shapes: msqrt 1 - u**0.5, pow0.4 1 - u**0.4, air8 AIR with alpha = K/8 (terminal 0), pwl Hunyuan's piecewise
  linear through (0.318, 0.2667) to 0
Every run logs each Muon matrix's and the head's measured per-step angle and |W| every 10 steps (angle_log.py, q0277)
to ``$LOOP_GCS_DIR/keep/angles-<tag>.jsonl`` (``angle_url`` in the index entry); the read reports the measured paths.

Read rule (fixed before any elrs arm ran). Differences are cell minus reference, Paloma macro loss, paired by seed.
  best_shape          the primary (-hg) cell with the lowest paired mean against control_tld
  best_shape_minus_control / best_shape_minus_bar   that cell's paired means (seeds with both runs)
  wins_best_vs_bar    seeds on which that cell is below control_bar
  controls_ok         control_tld mean within 0.005 of 3.029 and control_bar mean within 0.005 of 3.026
Exit non-zero when no primary cell has a pair against both controls.

Run: ``env READ_NOW=1 LAD_INDEX=.../index-elrs LAD_WAIT_H=2 ARM_MODULE=experiments.belay_loop.elrs_read
bash experiments/belay_loop/arm.sh cpu``
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

from experiments.belay_loop.speedrun_arm import (BASELINE_STEPS, LAD_INDEX, elr_shape_metrics, ladder_label, log,
                                                 progress, read_json, run_dir)  # fmt: skip

R0 = 2.8284271247461903
SEEDS = (0, 1, 2)
SHAPES = ("msqrt", "pow0.4", "air8", "pwl")
CTRL = ladder_label("nonsi-tld", 1.0, 0.1, 0.1, BASELINE_STEPS, r0_mult=R0)[0]
BAR = ladder_label("muonc-tld", 1.0, 0.2, 0.05, BASELINE_STEPS, mc_init_mult=R0)[0]
CELLS = {"control_tld": CTRL, "control_bar": BAR}
for _shape in SHAPES:
    CELLS[f"{_shape}-hg"] = f"{CTRL}-e{_shape}hg"
PRIMARY = [f"{s}-hg" for s in SHAPES]
SECONDARY: list[str] = []  # (the -h2 head-power cells were dropped at plan revision q0279; kept generic)
EXPECTED = {"control_tld": (3.029, 0.005), "control_bar": (3.026, 0.005)}  # bn3+bsx 12 seeds; mci s0-5
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306)
FRACS = (0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.7937, 0.9, 0.95, 1.0)


def stats(diffs: dict) -> dict:
    d = [diffs[s] for s in sorted(diffs)]
    out: dict = {"n": len(d), "per_seed": {str(s): diffs[s] for s in sorted(diffs)}}
    if d:
        out["mean"] = statistics.fmean(d)
    if len(d) > 1:
        sd = statistics.stdev(d)
        half = T975[len(d) - 2] * sd / math.sqrt(len(d))
        out.update(sd=sd, lo95=out["mean"] - half, hi95=out["mean"] + half)
    return out


def control_paths(opt: dict, steps: int) -> dict:
    """nonsi-tld's scheduled matrix angle and head step relative to the peak (the summary's own settings): linear
    warmup, floor + (1 - floor)(1 - u**p), and from matrix_anneal_start the continuous s**2 matrix anneal; head s**2."""
    warm = int(opt["warmup"] * steps) if opt["warmup"] <= 1 else int(opt["warmup"])  # levanter _convert_frac_or_steps
    floor, power = opt["min_lr_ratio"], opt["muonh_decay_power"]
    start, mp, hp = opt["matrix_anneal_start"], opt["matrix_anneal_power"], opt["head_anneal_power"]

    def s(t):
        if t < warm:
            return t / max(warm, 1)
        u = min(max((t - warm) / max(steps - warm, 1), 0.0), 1.0)
        return floor + (1 - floor) * (1 - u**power)

    s0 = s(start) if start else 1.0

    def matrix(t):
        if not start:
            return s(t) ** mp
        return s(t) if t < start else s(t) * (s(t) / s0) ** (mp - 1)

    mat = [matrix(t) for t in range(steps)]
    head = [s(t) ** hp for t in range(steps)]
    return {"matrix": mat, "head": head}


ANGLE_POINTS = 31  # the measured path at every ~100 steps


def measured_angles(entries: dict) -> tuple[dict, list]:
    """Per cell (seeds averaged): the measured median hidden-matrix angle and the head angle along the run, from each
    entry's angle .jsonl (angle_log.py), at ~ANGLE_POINTS steps, plus their run means (radians per step)."""
    import fsspec

    per_cell: dict = {}
    errors: list = []
    for (cell, s), e in sorted(entries.items()):
        url = e.get("angle_url")
        if not url:
            errors.append(f"{cell} s{s}: no angle_url")
            continue
        try:
            with fsspec.open(url, "r") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{cell} s{s}: {exc!r}")
            continue
        path = {}
        for r in rows:
            hidden = [a for sl in r["slices"].values() if sl.get("label") != "adamh" for a in sl["angle"]]
            head = [a for sl in r["slices"].values() if sl.get("label") == "adamh" for a in sl["angle"]]
            path[int(r["step"])] = (statistics.median(hidden) if hidden else None,
                                    statistics.fmean(head) if head else None)  # fmt: skip
        per_cell.setdefault(cell, []).append(path)
    out: dict = {}
    for cell, paths in per_cell.items():
        steps = sorted(set.intersection(*(set(p) for p in paths)))
        if not steps:
            continue
        def avg(i, t):  # noqa: E306
            vals = [p[t][i] for p in paths if p[t][i] is not None]
            return statistics.fmean(vals) if vals else None
        stride = max(len(steps) // ANGLE_POINTS, 1)
        hid = [avg(0, t) for t in steps]
        hd = [avg(1, t) for t in steps]
        out[cell] = {
            "seeds": len(paths),
            "steps": steps[::stride],
            "hidden_median": hid[::stride],
            "head": hd[::stride],
            "hidden_median_mean": statistics.fmean(v for v in hid if v is not None) if any(v is not None for v in hid) else None,
            "head_mean": statistics.fmean(v for v in hd if v is not None) if any(v is not None for v in hd) else None,
        }
    return out, errors


def main() -> None:
    if LAD_INDEX.rstrip("/").split("/")[-1] != "index-elrs":
        raise SystemExit(f"LAD_INDEX must be index-elrs, got {LAD_INDEX}")
    log(f"cells: {json.dumps(CELLS)}")
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "2")) * 3600
    entries: dict = {}
    keys = [(c, s) for c in CELLS for s in SEEDS]
    read_errors = 0
    while True:
        for cell, s in keys:
            if (cell, s) in entries:
                continue
            url = f"{LAD_INDEX}/d512-{CELLS[cell]}-s{s}-n{BASELINE_STEPS}.json"
            try:
                e = read_json(url)
            except Exception as exc:  # noqa: BLE001
                log(f"{url} unreadable now: {exc!r}")
                read_errors += 1
                e = None
            if e and e.get("paloma_macro_loss") is not None and e.get("num_steps") == BASELINE_STEPS:
                entries[(cell, s)] = e
        missing = [k for k in keys if k not in entries]
        progress(len(entries) / len(keys), found=len(entries), missing=len(missing))
        if not missing or time.time() > deadline:
            break
        log(f"waiting for {len(missing)} entries: {missing}")
        time.sleep(300)

    for (cell, s), e in sorted(entries.items()):
        log(f"{cell} s{s}: paloma {e['paloma_macro_loss']:.5f} train50 {e.get('train_loss_last50')} "
            f"hw {e.get('hardware')} run {e.get('loop_run_id')} resumed {e.get('resumed')} extra {e.get('opt_extra')}")

    def loss(cell, s, key="paloma_macro_loss"):
        e = entries.get((cell, s))
        return None if e is None else e.get(key)

    def paired(cell, ref, key="paloma_macro_loss") -> dict:
        out = {}
        for s in SEEDS:
            a, b = loss(cell, s, key), loss(ref, s, key)
            if a is not None and b is not None:
                out[s] = a - b
        return stats(out)

    vs_ctrl = {c: paired(c, "control_tld") for c in PRIMARY + SECONDARY}
    vs_bar = {c: paired(c, "control_bar") for c in PRIMARY + SECONDARY + ["control_tld"]}
    vs_ctrl_t50 = {c: paired(c, "control_tld", "train_loss_last50") for c in PRIMARY + SECONDARY}
    usable = [c for c in PRIMARY if "mean" in vs_ctrl[c] and "mean" in vs_bar[c]]
    if not usable:
        raise SystemExit(f"elrs read: no primary cell paired with both controls; missing {missing}; no result")

    def pick(cells):
        cells = [c for c in cells if "mean" in vs_ctrl[c] and "mean" in vs_bar[c]]
        return min(cells, key=lambda c: vs_ctrl[c]["mean"]) if cells else None

    best, best_any = pick(PRIMARY), pick(PRIMARY + SECONDARY)

    def wins(cell):
        return float(sum(1 for d in vs_bar[cell]["per_seed"].values() if d < 0))

    metrics: dict = {
        "best_shape_minus_control": vs_ctrl[best]["mean"],
        "best_shape_minus_bar": vs_bar[best]["mean"],
        "wins_best_vs_bar": wins(best),
        "best_shape_pairs_vs_bar": float(vs_bar[best]["n"]),
        "best_shape_code": float(PRIMARY.index(best)),
        "best_any_minus_control": vs_ctrl[best_any]["mean"],
        "best_any_minus_bar": vs_bar[best_any]["mean"],
        "wins_best_any_vs_bar": wins(best_any),
        "entries_found": float(len(entries)),
        "entries_missing": float(len(missing)),
    }
    for c in PRIMARY + SECONDARY + ["control_tld"]:
        for ref, table in (("control", vs_ctrl), ("bar", vs_bar)):
            p = table.get(c)
            if c == "control_tld" and ref == "control":
                continue
            for st in ("mean", "sd", "lo95", "hi95", "n"):
                if p is not None and st in p:
                    metrics[f"{c}_minus_{ref}/{st}"] = float(p[st])
        if c in vs_ctrl_t50 and "mean" in vs_ctrl_t50[c]:
            metrics[f"{c}_minus_control/train_last50_mean"] = vs_ctrl_t50[c]["mean"]
    controls_ok = True
    for cell in CELLS:
        vals = [loss(cell, s) for s in SEEDS if loss(cell, s) is not None]
        if vals:
            metrics[f"{cell}/mean"] = statistics.fmean(vals)
            metrics[f"{cell}/median"] = statistics.median(vals)
        for s in SEEDS:
            if loss(cell, s) is not None:
                metrics[f"loss/{cell}/s{s}"] = loss(cell, s)
        if cell in EXPECTED:
            want, tol = EXPECTED[cell]
            controls_ok &= bool(vals) and abs(statistics.fmean(vals) - want) <= tol
    metrics["controls_ok"] = float(controls_ok)
    metrics["validation_loss"] = metrics.get(f"{best}/mean", metrics["best_shape_minus_bar"])
    if metrics["best_shape_minus_bar"] <= -0.002 and wins(best) >= 2 and controls_ok:
        outcome = "elrsc"
    elif metrics["best_shape_minus_control"] <= -0.002:
        outcome = "elrf (beats control only)"
    else:
        outcome = "elrf (no shape beats control)"

    # internal state: scheduled angle paths (relative to the peak), throughput, weight norms, hardware
    state: dict = {"hardware": {f"{c}/s{s}": e.get("hardware") for (c, s), e in entries.items()}}
    ctrl_opt = next((entries[("control_tld", s)]["optimizer"] for s in SEEDS if ("control_tld", s) in entries), None)
    paths: dict = {}
    if ctrl_opt is not None:
        cp = control_paths(ctrl_opt, BASELINE_STEPS)
        paths["control_tld"] = {"matrix_mean": statistics.fmean(cp["matrix"]), "head_mean": statistics.fmean(cp["head"]),
                                **{f"matrix@{f}": cp["matrix"][min(int(f * BASELINE_STEPS), BASELINE_STEPS - 1)]
                                   for f in FRACS},
                                **{f"head@{f}": cp["head"][min(int(f * BASELINE_STEPS), BASELINE_STEPS - 1)]
                                   for f in FRACS}}  # fmt: skip
    for shape in SHAPES:
        for head, suffix in (("g", "hg"),):
            m = elr_shape_metrics(shape, head, BASELINE_STEPS)
            paths[f"{shape}-{suffix}"] = {"matrix_mean": m["elr_matrix_mean_factor"],
                                          "head_mean": m["elr_head_mean_factor"],
                                          "matrix@0.5": m["elr_matrix_factor_mid"],
                                          "matrix@0.8": m["elr_matrix_factor_at_0.8"]}  # fmt: skip
    state["effective_angular_step_scheduled"] = paths
    state["effective_angular_step_note"] = (
        "scheduled angular step / peak (a sphere's step is its LR); the realized rotation also depends on the update's "
        "radial alignment, which this recipe does not log (rot_read.py derives it from the W&B |W| paths)")
    for cell in CELLS:
        rows = [entries[(cell, s)] for s in SEEDS if (cell, s) in entries]
        if not rows:
            continue
        if tps := [r["tokens_per_second"] for r in rows if r.get("tokens_per_second")]:
            state[f"{cell}/tokens_per_second"] = statistics.fmean(tps)
        state[f"{cell}/validation_loss"] = statistics.fmean(r["paloma_macro_loss"] for r in rows)
        fams: dict = {}
        for r in rows:
            for fam, v in (r.get("family_radius_ratio") or {}).items():
                if v is not None and "stacked" not in fam:
                    fams.setdefault(fam, []).append(v)
        if fams:
            state[f"{cell}/weight_matrix_norm_ratio_median"] = statistics.median(statistics.fmean(v) for v in fams.values())
            state[f"{cell}/weight_matrix_norm_ratio"] = {f: statistics.fmean(v) for f, v in fams.items()}
        marks = rows[0].get("family_norm_marks") or {}
        if marks:
            state[f"{cell}/weight_matrix_norm_marks_s{rows[0].get('seed')}"] = marks

    measured, angle_errors = measured_angles(entries)
    state["effective_angular_step_measured"] = measured
    if angle_errors:
        state["angle_read_errors"] = angle_errors
    for cell, m in measured.items():
        for key in ("hidden_median_mean", "head_mean"):
            if m.get(key) is not None:
                metrics[f"{cell}/angle_{key}"] = m[key]

    urls = [e.get("tracking_url") for e in entries.values() if e.get("tracking_url")]
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": urls[0] if urls else "",
              "best_shape": best, "best_any": best_any, "outcome": outcome, "vs_control": vs_ctrl, "vs_bar": vs_bar,
              "missing": [list(k) for k in missing], "tracking_urls": urls, "read_errors": read_errors}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(result, indent=1, sort_keys=True))
    log(f"best {best}: vs control {vs_ctrl[best]['mean']:+.5f}, vs bar {vs_bar[best]['mean']:+.5f} "
        f"(wins {wins(best):.0f}/{vs_bar[best]['n']}); controls_ok {controls_ok}; outcome {outcome}; "
        f"missing {len(missing)}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
