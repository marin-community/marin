# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read of belay-wn node d5u: a third-hardware fresh-seed block for fh at d512, read beside d5t.

Block (one commit 7c7bc5935 + this read, d5t's training code; index ``index-d5u-j12781``; TPU v4-512 hosts,
``--num-steps 3030 --grad-accum 8`` as d5a-t and every earlier TPU d512 run; seeds 132-137, reserved):
  control-tld  nonsi-tld x2.83, the recipe ELR path
  control-bar  muonc-tld LR x1, decay 0.2, aux 0.05, x2.83 start (the frozen d512 bar)
  fh0.2        ELR_FH=0.2: hold the peak angle to u = 0.2, q solved so the annealed area is the control's
  fh0.1        ELR_FH=0.1 (d5t's other plan candidate; added on idle v4-512 hosts)
The horizon is 3030 steps (the campaign's TPU d512 horizon), not d5t's 10767: label it as such beside d5t.

Per cell: per-seed paired differences against the same-block control-tld and control-bar, the 6-seed mean, its 95%
t interval and the count of seeds lower. Plan metrics: fh02_minus_control, fh02_minus_bar (means). Outcome: 1 =
fh0.2 vs bar <= -0.002 with >= 4 of 6 lower; 2 = fh0.2 vs control <= -0.002 with >= 4 of 6 lower (not the bar);
3 = otherwise. Exits non-zero unless fh0.2, control-tld and control-bar each have all 6 seeds.

    env JAX_PLATFORMS=cpu LAD_WAIT_H=10 ARM_MODULE=experiments.belay_loop.d5u_read bash experiments/belay_loop/arm.sh cpu
    D5U_CHECK=1 (no waiting): reads index-elrs's v4-512 n3030 control/bar at seeds 0-2 through the same path; exits 0
    if both parse.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time

from experiments.belay_loop.d5s_read import BAR_LABEL, CTRL_LABEL, ROOT, loss, stats
from experiments.belay_loop.speedrun_arm import elr_knob_metrics, log

FULL = 10767
STEPS = 3030
INDEX = "index-d5u-j12781"
SEEDS = (132, 133, 134, 135, 136, 137)
CELLS = {"control-tld": CTRL_LABEL, "control-bar": BAR_LABEL, "fh0.2": CTRL_LABEL + "-fh0.2",
         "fh0.1": CTRL_LABEL + "-fh0.1"}  # fmt: skip
DECIDING = ("control-tld", "control-bar", "fh0.2")
WIN, MIN_WINS = -0.002, 4


def key(c: str) -> str:
    return c.replace(".", "").replace("-", "_")


def ls_index(index: str, steps: int) -> dict[str, dict[int, dict]]:
    """label -> seed -> summary, for the d512 entries of one step count (tags end -n<steps> off the rung default)."""
    from rigging.filesystem.storage_path import StoragePath

    suffix = "" if steps == FULL else f"-n{steps}"
    out: dict = {}
    try:
        paths = [p for p in StoragePath(f"{ROOT}/{index}").ls() if str(p).endswith(".json")]
    except FileNotFoundError:
        log(f"{index}: not found")
        return out
    for p in paths:
        tag = str(p).rsplit("/", 1)[-1][: -len(".json")]
        if not tag.startswith("d512-") or not tag.endswith(suffix) or (not suffix and "-n" in tag.rsplit("-s", 1)[-1]):
            continue
        body, seed = tag.removeprefix("d512-").removesuffix(suffix).rsplit("-s", 1)
        if not seed.isdigit():
            continue
        e = json.loads(p.read_bytes())
        if int(e.get("num_steps", steps)) != steps:
            continue
        out.setdefault(body, {})[int(seed)] = e
    return out


def wait_for(index: str, seeds, deadline: float) -> dict:
    while True:
        rows = ls_index(index, STEPS)
        missing = sorted((c, s) for c, lab in CELLS.items() for s in seeds if s not in rows.get(lab, {}))
        if not missing or time.time() > deadline:
            if missing:
                log(f"d5u entries still missing at the deadline: {missing}")
            return rows
        log(f"waiting for {len(missing)} d5u entries, e.g. {missing[:4]}")
        time.sleep(600)


def read(rows: dict, seeds) -> tuple[dict, dict]:
    ctrl, bar = rows.get(CTRL_LABEL, {}), rows.get(BAR_LABEL, {})
    out: dict = {}
    m: dict = {}
    for c, lab in CELLS.items():
        mine = rows.get(lab, {})
        vc = {s: loss(mine[s]) - loss(ctrl[s]) for s in seeds if s in mine and s in ctrl}
        vb = {s: loss(mine[s]) - loss(bar[s]) for s in seeds if s in mine and s in bar}
        cell = {"vs_control": stats(vc), "vs_bar": stats(vb), "loss": {str(s): loss(mine[s]) for s in seeds if s in mine},
                "hardware": sorted({str(mine[s].get("hardware")) for s in seeds if s in mine}),
                "resumed": {str(s): mine[s].get("resumed") for s in seeds if s in mine}}  # fmt: skip
        out[c] = cell
        if cell["loss"]:
            m[f"{key(c)}_mean_loss"] = statistics.fmean(cell["loss"].values())
        for ref in ("control", "bar"):
            if (c, ref) in (("control-tld", "control"), ("control-bar", "bar"), ("control-bar", "control")):
                continue
            st = cell[f"vs_{ref}"]
            if "mean" in st:
                m[f"{key(c)}_minus_{ref}"] = float(st["mean"])
            for f in ("n", "wins", "lo95", "hi95", "sd"):
                if f in st:
                    m[f"{key(c)}_minus_{ref}_{f}"] = float(st[f])
    return out, m


def decide(fresh: dict, n_seeds: int) -> tuple[int, str]:
    fc, fb = fresh["fh0.2"]["vs_control"], fresh["fh0.2"]["vs_bar"]
    if fc.get("n", 0) < n_seeds or fb.get("n", 0) < n_seeds:
        return 0, f"fh0.2 lacks a complete {n_seeds}-seed pair"
    if fb["mean"] <= WIN + 1e-12 and fb["wins"] >= MIN_WINS:
        return 1, "fh0.2 beats the bar on v4-512 (n3030) by >= 0.002, lower on >= 4 of 6"
    if fc["mean"] <= WIN + 1e-12 and fc["wins"] >= MIN_WINS:
        return 2, "fh0.2 beats control-tld but not the bar on v4-512 (n3030)"
    return 3, "fh0.2 beats neither by 0.002 on v4-512 (n3030)"


def angles(rows: dict, seeds) -> dict:
    try:
        from experiments.belay_loop.elrs_read import measured_angles

        entries = {(c, s): e for c, lab in CELLS.items() for s, e in rows.get(lab, {}).items() if s in seeds}
        out, errors = measured_angles(entries)
        return {"cells": out, "errors": errors}
    except Exception as exc:  # the angle table is reported, not deciding
        log(f"angle read failed: {exc!r}")
        return {"cells": {}, "errors": [repr(exc)]}


def main() -> None:
    run_dir = os.environ.get("LOOP_RUN_DIR", ".")
    check = os.environ.get("D5U_CHECK") == "1"
    index, seeds = ("index-elrs", (0, 1, 2)) if check else (INDEX, SEEDS)
    deadline = time.time() + (0 if check else float(os.environ.get("LAD_WAIT_H", "10")) * 3600)
    rows = wait_for(index, seeds, deadline)
    fresh, metrics = read(rows, seeds)
    outcome, decision = decide(fresh, len(seeds))
    metrics["outcome"] = float(outcome)
    if "mean" in fresh["control-tld"]["vs_bar"]:
        metrics["control_minus_bar"] = fresh["control-tld"]["vs_bar"]["mean"]
    for c, d in {"control-tld": elr_knob_metrics({}, STEPS), "fh0.2": elr_knob_metrics({}, STEPS, 0.2),
                 "fh0.1": elr_knob_metrics({}, STEPS, 0.1)}.items():  # fmt: skip
        metrics[f"path/{key(c)}_area"] = d["elr_matrix_post_warmup_mean_factor"]
    ang = angles(rows, seeds)
    for c, v in ang["cells"].items():
        for k in ("hidden_median_mean", "head_mean"):
            if isinstance(v, dict) and v.get(k) is not None:
                metrics[f"angle/{key(c)}/{k}"] = v[k]
    metrics["angle_read_errors"] = float(len(ang["errors"]))
    state = {"index": index, "seeds": list(seeds), "steps": STEPS, "labels": CELLS, "fresh": fresh,
             "decision": decision, "angles": ang}  # fmt: skip
    with open(os.path.join(run_dir, "result.json"), "w") as f:
        json.dump({"metrics": metrics, "state": state, "cost": 0.0}, f, indent=1, default=str)
    log(decision)
    for c in CELLS:
        p = fresh[c]
        log(f"{c:12s} loss {metrics.get(key(c) + '_mean_loss', float('nan')):.5f} "
            f"vs ctrl {p['vs_control'].get('mean', float('nan')):+.4f} (wins={p['vs_control'].get('wins')}) "
            f"vs bar {p['vs_bar'].get('mean', float('nan')):+.4f} (wins={p['vs_bar'].get('wins')}, "
            f"n={p['vs_bar'].get('n', 0)})")
    if check:
        ok = all(len(fresh[c]["loss"]) > 0 for c in ("control-tld", "control-bar"))
        sys.exit(0 if ok else 3)
    if outcome == 0 or any(len(fresh[c]["loss"]) < len(seeds) for c in DECIDING):
        log("d5u's deciding cells are incomplete: not a result")
        sys.exit(3)


if __name__ == "__main__":
    main()
