# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node elra: at fixed total angle (the recipe's area), does reallocating each step's angle ACROSS Muon
matrices by their own measured signal fraction beat the frozen bar at the d512 speedrun (3030 steps)?

Cells (all in ``LAD_INDEX`` = index-elra, one commit, v4-512, seeds 0-2; entries ``d512-<label>-s<seed>-n3030.json``):
  control_tld   nonsi-tld x2.83 unchanged (power-0.7 path + tl-d's s^2 head and late matrix anneal)
  control_bar   the frozen bar: muonc-tld, matrix decay 0.2, aux decay 0.05, LR x1, init x2.83 (mci's mcx283)
  sigalloc      control_tld with ELR_ALLOC=sig: matrix i's angle = recipe path x w_i, w_i from its signal fraction,
                parameter-weighted mean of w = 1 at every step (angle_alloc.py)
  permalloc     control_tld with ELR_ALLOC=perm: the same w permuted across matrices every 100 steps
Read rule (fixed before any elra arm ran). Paloma macro loss, cell minus reference, paired by seed.
  sigalloc_minus_bar, sigalloc_minus_permalloc, sigalloc_minus_control, permalloc_minus_control (paired means)
  wins_sig_vs_bar      seeds on which sigalloc is below control_bar
  controls_ok          control_tld mean within 0.005 of 3.029 and control_bar mean within 0.005 of 3.026
  outcome elrsc        sigalloc_minus_bar <= -0.002, wins >= 2 of 3, sigalloc_minus_permalloc <= -0.002, controls_ok
Exit non-zero when sigalloc has no pair against control_bar and permalloc.

Run: ``env JAX_PLATFORMS=cpu LAD_INDEX=.../index-elra LAD_WAIT_H=8 ARM_MODULE=experiments.belay_loop.elra_read
bash experiments/belay_loop/arm.sh cpu``
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time

from experiments.belay_loop.elrs_read import measured_angles, stats
from experiments.belay_loop.speedrun_arm import BASELINE_STEPS, LAD_INDEX, ladder_label, log, progress, read_json, run_dir

R0 = 2.8284271247461903
SEEDS = (0, 1, 2)
CTRL = ladder_label("nonsi-tld", 1.0, 0.1, 0.1, BASELINE_STEPS, r0_mult=R0)[0]
BAR = ladder_label("muonc-tld", 1.0, 0.2, 0.05, BASELINE_STEPS, mc_init_mult=R0)[0]
CELLS = {"control_tld": CTRL, "control_bar": BAR, "sigalloc": f"{CTRL}-asig", "permalloc": f"{CTRL}-aperm"}
EXPECTED = {"control_tld": (3.029, 0.005), "control_bar": (3.026, 0.005)}
ALLOC_STATE_PREFIXES = ("hidden/alloc_w/", "hidden/alloc_rho/", "hidden/alloc_w_", "hidden/alloc_wavg_",
                        "hidden/alloc_frac_", "hidden/alloc_rho_", "hidden/alloc_signal_")  # fmt: skip


def main() -> None:
    if LAD_INDEX.rstrip("/").split("/")[-1] != "index-elra":
        raise SystemExit(f"LAD_INDEX must be index-elra, got {LAD_INDEX}")
    log(f"cells: {json.dumps(CELLS)}")
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "8")) * 3600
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
            except FileNotFoundError:
                e = None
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

    pairs = {
        "sigalloc_minus_bar": paired("sigalloc", "control_bar"),
        "sigalloc_minus_permalloc": paired("sigalloc", "permalloc"),
        "sigalloc_minus_control": paired("sigalloc", "control_tld"),
        "permalloc_minus_control": paired("permalloc", "control_tld"),
        "permalloc_minus_bar": paired("permalloc", "control_bar"),
        "control_minus_bar": paired("control_tld", "control_bar"),
    }
    train_pairs = {
        "sigalloc_minus_control": paired("sigalloc", "control_tld", "train_loss_last50"),
        "sigalloc_minus_permalloc": paired("sigalloc", "permalloc", "train_loss_last50"),
    }
    if "mean" not in pairs["sigalloc_minus_bar"] or "mean" not in pairs["sigalloc_minus_permalloc"]:
        raise SystemExit(f"elra read: sigalloc has no pair with control_bar and permalloc; missing {missing}; no result")

    metrics: dict = {}
    for name, p in pairs.items():
        if "mean" in p:
            metrics[name] = p["mean"]
        for st in ("sd", "lo95", "hi95", "n"):
            if st in p:
                metrics[f"{name}/{st}"] = float(p[st])
    for name, p in train_pairs.items():
        if "mean" in p:
            metrics[f"{name}/train_last50_mean"] = p["mean"]
    wins = float(sum(1 for d in pairs["sigalloc_minus_bar"]["per_seed"].values() if d < 0))
    metrics["wins_sig_vs_bar"] = wins
    metrics["wins_sig_vs_perm"] = float(sum(1 for d in pairs["sigalloc_minus_permalloc"]["per_seed"].values() if d < 0))
    controls_ok = True
    for cell in CELLS:
        vals = [loss(cell, s) for s in SEEDS if loss(cell, s) is not None]
        if vals:
            metrics[f"{cell}/mean"] = statistics.fmean(vals)
        for s in SEEDS:
            if loss(cell, s) is not None:
                metrics[f"loss/{cell}/s{s}"] = loss(cell, s)
        if cell in EXPECTED:
            want, tol = EXPECTED[cell]
            controls_ok &= bool(vals) and abs(statistics.fmean(vals) - want) <= tol
    metrics["controls_ok"] = float(controls_ok)
    metrics["entries_found"] = float(len(entries))
    metrics["entries_missing"] = float(len(missing))
    metrics["validation_loss"] = metrics.get("sigalloc/mean")
    win = (metrics["sigalloc_minus_bar"] <= -0.002 and wins >= 2 and metrics["sigalloc_minus_permalloc"] <= -0.002
           and controls_ok)  # fmt: skip
    outcome = "elrsc" if win else "otherwise"

    state: dict = {"hardware": {f"{c}/s{s}": e.get("hardware") for (c, s), e in entries.items()}}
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
            state[f"{cell}/weight_matrix_norm_ratio"] = {f: statistics.fmean(v) for f, v in fams.items()}
        # the allocation's end state (per family w and rho, the w range and parameter-weighted mean), seed-averaged
        alloc: dict = {}
        for r in rows:
            final = (r.get("hidden_series") or {}).get("final") or {}
            for k, v in final.items():
                if k.startswith(ALLOC_STATE_PREFIXES) and isinstance(v, (int, float)):
                    alloc.setdefault(k, []).append(v)
        if alloc:
            state[f"{cell}/alloc_final"] = {k: statistics.fmean(v) for k, v in alloc.items()}
        paths = (rows[0].get("hidden_series") or {}).get("paths") or {}
        fam_paths = {k: v for k, v in paths.items() if k.startswith(("hidden/alloc_w/", "hidden/alloc_rho/"))
                     or k in ("hidden/alloc_w_pstd", "hidden/alloc_wavg_pstd", "hidden/alloc_rho_pmean")}  # fmt: skip
        if fam_paths:
            state[f"{cell}/alloc_paths_s{rows[0].get('seed')}"] = fam_paths
    measured, angle_errors = measured_angles(entries)
    state["effective_angular_step_measured"] = measured
    if angle_errors:
        state["angle_read_errors"] = angle_errors
    for cell, m in measured.items():
        if m.get("hidden_median_mean") is not None:
            metrics[f"{cell}/angle_hidden_median_mean"] = m["hidden_median_mean"]

    urls = [e.get("tracking_url") for e in entries.values() if e.get("tracking_url")]
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": urls[0] if urls else "",
              "outcome": outcome, "pairs": pairs, "missing": [list(k) for k in missing], "tracking_urls": urls,
              "read_errors": read_errors}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(result, indent=1, sort_keys=True))
    log(f"sigalloc vs bar {metrics['sigalloc_minus_bar']:+.5f} (wins {wins:.0f}), vs permalloc "
        f"{metrics['sigalloc_minus_permalloc']:+.5f}; controls_ok {controls_ok}; outcome {outcome}; missing {len(missing)}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
