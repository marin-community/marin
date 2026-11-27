# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read of belay-wn node atl1: the Adam-x1 AIR + softcap + hlw lead over atl's in-block WN ctl at d768/d1024/d1280.

Each cell's index tag is resolved from its own launch command (``speedrun_arm.main`` run up to the training boundary),
so the read pairs exactly the runs the arms trained. Lead = ctl CE - cell CE (positive: the cell is better).
The go/no-go metric ``max_rung_adam1_lead`` is the largest lead over the three planned decision cells; side cells
are reported beside it and do not enter it. Waits up to ``LAD_WAIT_H`` hours (default 36) for atl's ctl entries.

    JAX_PLATFORMS=cpu ARM_MODULE=experiments.belay_loop.atl1_read bash experiments/belay_loop/arm.sh cpu
"""

import json
import math
import os
import shlex
import sys
import time
from pathlib import Path
from unittest.mock import patch

from experiments.belay_loop import speedrun_arm as sa

ATL = "experiments/belay_loop/atl_cells.json"
ATL1 = "experiments/belay_loop/atl1_cells.json"
# Noise model (ledger, per the 2026-11-26 Bayesian ruling): one-seed pair SD ~0.002 within WN, ~0.004 against the bar.
SD_WN, SD_BAR = 0.002, 0.004
# Prior on the true Adam-x1 lead over the WN ctl: measured Adam-x1 leads 0.004-0.010 at speedrun and d512 (planner).
PRIOR_MEAN, PRIOR_SD = 0.006, 0.004
GO = 0.009


class Captured(Exception):
    pass


def capture_tag(command: str) -> str:
    words = shlex.split(command)
    split = words.index("bash")
    env = dict(word.split("=", 1) for word in words[1:split])
    got = {}

    def capture(variant, seed, steps, tag, *args, **kwargs):
        got["tag"] = tag
        raise Captured

    with patch.dict(os.environ, env), patch.object(sa, "train_child", capture):
        with patch.object(sys, "argv", ["speedrun_arm", *words[split + 3 :]]):
            try:
                sa.main()
            except Captured:
                pass
    assert env["LAD_INDEX"] == sa.LAD_INDEX, (env["LAD_INDEX"], sa.LAD_INDEX)
    return got["tag"]


def phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def entry(tag: str) -> dict | None:
    try:
        row = sa.read_json(f"{sa.LAD_INDEX}/{tag}.json")
    except Exception as exc:  # noqa: BLE001
        print(f"index read of {tag} failed: {exc!r}", flush=True)
        return None
    if not row or row.get("paloma_macro_loss") is None:
        return None
    if row.get("num_steps") != row.get("rung_steps") or row.get("last_step") != row.get("num_steps", 0) - 1:
        print(f"{tag}: not a full-length entry (num_steps {row.get('num_steps')}, last {row.get('last_step')})")
        return None
    return row


def main() -> None:
    atl = {a["name"]: a for a in json.loads(Path(ATL).read_text())["arms"]}
    m1 = json.loads(Path(ATL1).read_text())
    refs = m1["references"]
    cells = m1["arms"]
    tags = {c["name"]: capture_tag(c["command"]) for c in cells}
    for rung in sorted({c["rung"] for c in cells}):
        tags[f"{rung}-ctl"] = capture_tag(atl[f"{rung}-ctl"]["command"])
    print(json.dumps(tags, indent=1), flush=True)

    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "36")) * 3600
    rows = {}
    while True:
        for name, tag in tags.items():
            if name not in rows and (row := entry(tag)) is not None:
                rows[name] = row
        missing = [n for n in tags if n not in rows]
        sa.progress(len(rows) / len(tags), entries_found=len(rows))
        if not missing or time.time() > deadline:
            break
        print(f"waiting for {missing}", flush=True)
        time.sleep(600)

    metrics, state, cells_out = {}, {}, {}
    leads = {}
    for c in cells:
        name, rung = c["name"], c["rung"]
        ctl, row = rows.get(f"{rung}-ctl"), rows.get(name)
        bar = refs[c["bar_run"]]["validation_loss"]
        out = {"tag": tags[name], "role": c["role"], "rung": rung, "coordinates": c["coordinates"], "bar_ce": bar}
        if row is not None:
            ce = row["paloma_macro_loss"]
            out.update(ce=ce, tracking_url=row.get("tracking_url"), loop_run_id=row.get("loop_run_id"))
            out["cell_minus_bar"] = ce - bar
            out["p_beats_bar_flat"] = phi((bar - ce) / SD_BAR)  # derived
            state[f"{name}/tokens_per_second"] = row.get("tokens_per_second")
            state[f"{name}/family_radius_ratio"] = row.get("family_radius_ratio")
        if row is not None and ctl is not None:
            lead = ctl["paloma_macro_loss"] - row["paloma_macro_loss"]
            prec = 1 / PRIOR_SD**2 + 1 / SD_WN**2
            mean = (PRIOR_MEAN / PRIOR_SD**2 + lead / SD_WN**2) / prec
            sd = prec**-0.5
            out.update(lead=lead, posterior_lead_mean=mean, posterior_lead_sd=sd,
                       p_lead_ge_go=1 - phi((GO - mean) / sd), p_lead_gt_0=1 - phi(-mean / sd))  # fmt: skip
            metrics[f"lead_{name}"] = lead
            if c["role"] == "decision":
                leads[rung] = lead
                metrics[f"lead_{rung}"] = lead
                metrics[f"posterior_lead_mean_{rung}"] = mean
                metrics[f"p_lead_ge_0p009_{rung}"] = out["p_lead_ge_go"]
        cells_out[name] = out
    for rung in sorted({c["rung"] for c in cells}):
        ctl = rows.get(f"{rung}-ctl")
        bar_run = atl[f"{rung}-ctl"]["bar_run"]
        if ctl is None:
            continue
        metrics[f"ctl_ce_{rung}"] = ctl["paloma_macro_loss"]
        metrics[f"ctl_minus_bar_{rung}"] = ctl["paloma_macro_loss"] - refs[bar_run]["validation_loss"]
        exp = (atl[f"{rung}-ctl"].get("expected") or {}).get("value")
        if exp is not None:
            metrics[f"ctl_minus_reference_{rung}"] = ctl["paloma_macro_loss"] - exp
        state[f"{rung}-ctl/tokens_per_second"] = ctl.get("tokens_per_second")
        state[f"{rung}-ctl/family_radius_ratio"] = ctl.get("family_radius_ratio")

    missing = sorted(n for n in tags if n not in rows)
    metrics["n_rungs_read"] = len(leads)
    metrics["entries_missing"] = len(missing)
    if not leads:
        sys.exit(f"no decision cell paired with its ctl; missing entries {missing} in {sa.LAD_INDEX}")
    metrics["max_rung_adam1_lead"] = max(leads.values())
    metrics["validation_loss"] = min(c["ce"] for c in cells_out.values() if "ce" in c)
    p_none = 1.0
    for rung in leads:
        p_none *= 1 - metrics[f"p_lead_ge_0p009_{rung}"]
    metrics["p_any_rung_lead_ge_0p009"] = 1 - p_none  # derived, independent rungs
    metrics["go_atu"] = float(metrics["max_rung_adam1_lead"] >= GO)
    result = {
        "metrics": metrics,
        "state": state,
        "cost": 0.0,
        "tracking_url": "",
        "cells": cells_out,
        "missing": missing,
        "noise_model": {"sd_wn_pair": SD_WN, "sd_vs_bar": SD_BAR, "prior_lead": [PRIOR_MEAN, PRIOR_SD]},
        "kind": "read-only (index entries; no training, so no W&B run)",
    }
    (sa.run_dir() / "result.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
