# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read of belay-wn node d5s (ruling 2026-11-25, step 1): the d512 ladder's fixed-peak ELR axes, and the table of
every d512 schedule cell measured against its own WN control.

d5s's own cells (nonsi-tld x2.83 carrier, d512, 10767 steps, one commit):
  control-tld (the recipe ELR path), control-bar (frozen MuonC + tl-d: decay 0.2, aux 0.05, LR x1, x2.83 start),
  wu0.25 / wu4 (warmup 0.25% / 4%), as0.6 / as0.9 (tl-d late-anneal start fraction), fl0.15 (floor 0.15).
  Block A = index-d5s-a (H100 x8, seeds 3-5), block B = index-d5s-b (GB200 x4, seeds 6-8). Pairing within block.
  Per block and pooled over the 6 seeds: each cell minus control-tld and minus control-bar.

The table of other sources: every full-length d512 entry in SOURCE_INDEXES whose label is a WN control's label plus a
suffix is paired, at equal seed, with that control in the same index (same node, same commit). CROSS_PAIRS lists the
few cells without a same-index control, labelled cross-commit; they are tabulated but not selectable.

Decision rule (plan): up to 3 schedules (any source) whose paired mean vs their own WN control is <= -0.001 on 3 or
more seeds, best first, go to d5t. Exit non-zero when d5s's own control or any d5s cell has no complete pair.

    env READ_NOW=... LAD_WAIT_H=12 ARM_MODULE=experiments.belay_loop.d5s_read bash experiments/belay_loop/arm.sh cpu
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

from experiments.belay_loop.speedrun_arm import elr_knob_metrics, elr_knobs_from_env, ladder_label, log

ROOT = "s3://marin-us-east-04a/kaiyuew/research-loop"
STEPS = 10767
R0 = 2.8284271247461903
BLOCKS = {"A": ("index-d5s-a", (3, 4, 5)), "B": ("index-d5s-b", (6, 7, 8))}
CELL_ENV = {"wu0.25": {"ELR_WU": "0.25"}, "wu4": {"ELR_WU": "4"}, "as0.6": {"ELR_AS": "0.6"},
            "as0.9": {"ELR_AS": "0.9"}, "fl0.15": {"ELR_FL": "0.15"}}  # fmt: skip
CTRL_LABEL = ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)[0]  # nonsi-tld-m1-r1-i2.82843
LGT_CTRL_LABEL = ladder_label("nonsi-tld-lgt", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)[0]
BAR_LABEL = ladder_label("muonc-tld", 1.0, 0.2, 0.05, STEPS, mc_init_mult=R0)[0]  # muonc-tld-m1-w0.2-a0.05-x2.83
D5S_LABELS = {"control-tld": CTRL_LABEL, "control-bar": BAR_LABEL,
              **{c: CTRL_LABEL + "-" + c for c in CELL_ENV}}  # fmt: skip
SOURCE_INDEXES = {
    "index-elr-j12165": "j12165/j12413 power family (e0.4, e0.5, e0.5-nl, e1.5 measured; p0.6/p0.85/p1.0 j12413)",
    "index-elr-h100": "elrd d512 (d2z, hold1t, wsd0.2, wsd0.5)",
    "index-flat-j12414": "j12414 flat0.03 / flat0.3",
    "index-elr-j12412": "j12412 e55",
    "index-mas-j12241": "j12241 fa1.3 / ld3.4",
    "index-dith-j12274": "j12274 dither",
    "index-sigb-j12274": "j12274 sigb / permb",
    "index-rdg": "rdg",
    "index-sta-gb200": "sta (tail averaging on wsd0.2)",
}
CROSS_PAIRS = {  # (index, label) -> (control index, control label): no same-index control exists
    ("index-air-h100", "nonsi-airtail-m1-r1-i2.82843"): ("index-elr-j12165", LGT_CTRL_LABEL),  # j12156 (9754d58a2)
    ("index-air-h100", "nonsi-air-m1-r1-i2.82843"): ("index-elr-j12165", LGT_CTRL_LABEL),
}
CONTROL_LABELS = (CTRL_LABEL, LGT_CTRL_LABEL)
WIN, MIN_SEEDS, MAX_PICK = -0.001, 3, 3
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228]


def stats(diffs: dict) -> dict:
    d = [diffs[s] for s in sorted(diffs)]
    out: dict = {"n": len(d), "per_seed": {str(s): diffs[s] for s in sorted(diffs)}}
    if d:
        out["mean"] = statistics.fmean(d)
        out["wins"] = sum(x < 0 for x in d)
    if len(d) > 1:
        sd = statistics.stdev(d)
        half = T975[min(len(d) - 2, len(T975) - 1)] * sd / math.sqrt(len(d))
        out.update(sd=sd, lo95=out["mean"] - half, hi95=out["mean"] + half)
    return out


def ls_index(index: str) -> dict[str, dict]:
    """Every full-length d512 summary in an index, by tag (no listing error is swallowed silently: it is logged)."""
    from rigging.filesystem.storage_path import StoragePath  # as ladder_read.load

    out = {}
    try:
        paths = [p for p in StoragePath(f"{ROOT}/{index}").ls() if str(p).endswith(".json")]
    except FileNotFoundError:  # no arm has written to this index yet
        log(f"{index}: not found")
        return out
    for p in paths:
        tag = str(p).rsplit("/", 1)[-1][: -len(".json")]
        if not tag.startswith("d512-") or "-n" in tag.rsplit("-s", 1)[-1]:
            continue
        e = json.loads(p.read_bytes())
        if e.get("num_steps", STEPS) != STEPS:
            continue
        out[tag] = e
    return out


def by_label(entries: dict[str, dict]) -> dict[str, dict[int, dict]]:
    out: dict = {}
    for tag, e in entries.items():
        body, seed = tag.removeprefix("d512-").rsplit("-s", 1)
        out.setdefault(body, {})[int(seed)] = e
    return out


def loss(e: dict) -> float:
    return float(e["paloma_macro_loss"])


def wait_for_own(deadline: float) -> dict[str, dict[str, dict[int, dict]]]:
    want = {b: {(c, s) for c in D5S_LABELS for s in seeds} for b, (_, seeds) in BLOCKS.items()}
    while True:
        got = {b: by_label(ls_index(idx)) for b, (idx, _) in BLOCKS.items()}
        missing = [(b, c, s) for b in BLOCKS for (c, s) in want[b] if s not in got[b].get(D5S_LABELS[c], {})]
        if not missing or time.time() > deadline:
            if missing:
                log(f"d5s entries still missing at the deadline: {sorted(missing)}")
            return got
        log(f"waiting for {len(missing)} d5s entries, e.g. {sorted(missing)[:4]}")
        time.sleep(600)


def own_read(got: dict) -> tuple[dict, dict]:
    tables: dict = {"per_block": {}, "pooled": {}}
    metrics: dict = {}
    pooled: dict = {c: {"vs_control": {}, "vs_bar": {}, "loss": {}} for c in D5S_LABELS}
    for b, (idx, seeds) in BLOCKS.items():
        rows = got[b]
        ctrl, bar = rows.get(CTRL_LABEL, {}), rows.get(BAR_LABEL, {})
        blk: dict = {}
        for c, lab in D5S_LABELS.items():
            mine = rows.get(lab, {})
            vc = {s: loss(mine[s]) - loss(ctrl[s]) for s in seeds if s in mine and s in ctrl}
            vb = {s: loss(mine[s]) - loss(bar[s]) for s in seeds if s in mine and s in bar}
            blk[c] = {"vs_control": stats(vc), "vs_bar": stats(vb),
                      "loss": {str(s): loss(mine[s]) for s in seeds if s in mine},
                      "hardware": sorted({str(mine[s].get("hardware")) for s in mine})}  # fmt: skip
            pooled[c]["vs_control"].update({s: v for s, v in vc.items()})
            pooled[c]["vs_bar"].update({s: v for s, v in vb.items()})
            pooled[c]["loss"].update({s: loss(mine[s]) for s in seeds if s in mine})
            for k in ("vs_control", "vs_bar"):
                if "mean" in blk[c][k]:
                    metrics[f"{b}/{c}_{k.removeprefix('vs_')}_diff"] = blk[c][k]["mean"]
        tables["per_block"][b] = {"index": idx, "seeds": list(seeds), "cells": blk}
    for c in D5S_LABELS:
        vc, vb = stats(pooled[c]["vs_control"]), stats(pooled[c]["vs_bar"])
        tables["pooled"][c] = {"vs_control": vc, "vs_bar": vb,
                               "mean_loss": statistics.fmean(pooled[c]["loss"].values()) if pooled[c]["loss"] else None,
                               "n_loss": len(pooled[c]["loss"])}  # fmt: skip
        for k, st in (("control", vc), ("bar", vb)):
            for f in ("mean", "n", "wins", "lo95", "hi95"):
                if f in st:
                    metrics[f"{c}_minus_{k}_{f}"] = float(st[f])
        if pooled[c]["loss"]:
            metrics[f"{c}_mean_loss"] = tables["pooled"][c]["mean_loss"]
        path = elr_knob_metrics(elr_knobs_from_env(CELL_ENV.get(c, {})), STEPS) if c != "control-bar" else {}
        tables["pooled"][c]["designed_path"] = path
    shape_means = {c: tables["pooled"][c]["vs_control"].get("mean") for c in CELL_ENV}
    have = {c: m for c, m in shape_means.items() if m is not None}
    if have:
        best = min(have, key=have.get)
        metrics["best_shape_minus_control"] = have[best]
        tables["best_shape"] = best
    if "mean" in tables["pooled"]["control-tld"]["vs_bar"]:
        metrics["control_minus_bar"] = tables["pooled"]["control-tld"]["vs_bar"]["mean"]
    if "mean" in tables["pooled"]["as0.6"]["vs_control"]:
        metrics["as06_minus_control"] = tables["pooled"]["as0.6"]["vs_control"]["mean"]
    return tables, metrics


def source_table() -> list[dict]:
    rows = []
    cache: dict = {}

    def idx(i):
        if i not in cache:
            cache[i] = by_label(ls_index(i))
        return cache[i]

    for index, desc in SOURCE_INDEXES.items():
        labels = idx(index)
        bar = labels.get(BAR_LABEL, {})
        for lab, entries in sorted(labels.items()):
            ctrl_lab = next((c for c in CONTROL_LABELS if lab.startswith(c + "-")), None)
            if ctrl_lab is None:
                continue
            ctrl = labels.get(ctrl_lab, {})
            vc = {s: loss(e) - loss(ctrl[s]) for s, e in entries.items() if s in ctrl}
            vb = {s: loss(e) - loss(bar[s]) for s, e in entries.items() if s in bar}
            rows.append({"source": index, "desc": desc, "cell": lab.removeprefix(ctrl_lab + "-"), "label": lab,
                         "control": ctrl_lab, "same_index_control": True, "vs_control": stats(vc), "vs_bar": stats(vb),
                         "commits": sorted({str(e.get("source_commit")) for e in entries.values()})})  # fmt: skip
    for (index, lab), (cidx, clab) in CROSS_PAIRS.items():
        entries, ctrl = idx(index).get(lab, {}), idx(cidx).get(clab, {})
        vc = {s: loss(e) - loss(ctrl[s]) for s, e in entries.items() if s in ctrl}
        rows.append({"source": index, "desc": "cross-commit control " + cidx, "cell": lab, "label": lab,
                     "control": f"{cidx}/{clab}", "same_index_control": False, "vs_control": stats(vc),
                     "vs_bar": {}})  # fmt: skip
    return rows


def select(own: dict, sources: list[dict]) -> list[dict]:
    cands = []
    for c in CELL_ENV:
        st = own["pooled"][c]["vs_control"]
        if st.get("n", 0) >= MIN_SEEDS and st["mean"] <= WIN:
            cands.append({"source": "d5s", "cell": c, "mean": st["mean"], "n": st["n"], "wins": st["wins"],
                          "hi95": st.get("hi95")})  # fmt: skip
    for r in sources:
        st = r["vs_control"]
        if r["same_index_control"] and st.get("n", 0) >= MIN_SEEDS and st["mean"] <= WIN:
            cands.append({"source": r["source"], "cell": r["cell"], "mean": st["mean"], "n": st["n"],
                          "wins": st["wins"], "hi95": st.get("hi95")})  # fmt: skip
    return sorted(cands, key=lambda x: x["mean"])[:MAX_PICK]


def angles(got: dict) -> dict:
    """Measured hidden-matrix and head angles per d5s cell (elrs_read's reader over each entry's angle .jsonl)."""
    from experiments.belay_loop.elrs_read import measured_angles

    entries = {}
    for b in BLOCKS:
        for c, lab in D5S_LABELS.items():
            for s, e in got[b].get(lab, {}).items():
                entries[(c, s)] = e
    out, errors = measured_angles(entries)
    ctrl = out.get("control-tld", {})
    for c, v in out.items():
        if ctrl.get("hidden_median_mean") and v.get("hidden_median_mean"):
            v["hidden_mean_ratio_vs_control"] = v["hidden_median_mean"] / ctrl["hidden_median_mean"]
        if ctrl.get("head_mean") and v.get("head_mean"):
            v["head_mean_ratio_vs_control"] = v["head_mean"] / ctrl["head_mean"]
    return {"cells": out, "errors": errors}


def main() -> None:
    run_dir = os.environ.get("LOOP_RUN_DIR", ".")
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "12")) * 3600
    got = wait_for_own(deadline)
    own, metrics = own_read(got)
    complete = all(own["pooled"][c]["vs_control"].get("n", 0) >= 1 for c in CELL_ENV) and own["pooled"][
        "control-bar"]["vs_control"].get("n", 0) >= 1
    sources = source_table()
    picks = select(own, sources)
    ang = angles(got)
    metrics.update(n_selected=float(len(picks)), own_complete=float(complete),
                   n_source_rows=float(len(sources)))  # fmt: skip
    for i, p in enumerate(picks):
        metrics[f"pick{i + 1}_mean"] = p["mean"]
    for c, v in ang["cells"].items():
        for k in ("hidden_median_mean", "head_mean", "hidden_mean_ratio_vs_control", "head_mean_ratio_vs_control"):
            if v.get(k) is not None:
                metrics[f"angle/{c}/{k}"] = v[k]
    decision = ("d5t gets: " + ", ".join(f"{p['source']}:{p['cell']} ({p['mean']:+.4f}, n={p['n']})" for p in picks)
                if picks else "no d512 schedule from any source reaches <= -0.001 on >= 3 seeds; the recipe path stands")
    state = {"own": own, "sources": sources, "picks": picks, "decision": decision, "angles": ang,
             "labels": D5S_LABELS, "blocks": {b: list(v[1]) for b, v in BLOCKS.items()}}  # fmt: skip
    with open(os.path.join(run_dir, "result.json"), "w") as f:
        json.dump({"metrics": metrics, "state": state, "cost": 0.0}, f, indent=1, default=str)
    log(decision)
    for c in D5S_LABELS:
        p = own["pooled"][c]
        log(f"{c:12s} vs ctrl {p['vs_control'].get('mean', float('nan')):+.4f} (n={p['vs_control'].get('n', 0)}) "
            f"vs bar {p['vs_bar'].get('mean', float('nan')):+.4f} (n={p['vs_bar'].get('n', 0)})")
    for r in sources:
        log(f"{r['source']:20s} {r['cell']:14s} vs {r['control']}: {r['vs_control'].get('mean', float('nan')):+.4f} "
            f"(n={r['vs_control'].get('n', 0)})")
    if not complete:
        log("d5s's own cells are incomplete (a cell or the bar has no pair): not a result")
        sys.exit(3)


if __name__ == "__main__":
    main()
