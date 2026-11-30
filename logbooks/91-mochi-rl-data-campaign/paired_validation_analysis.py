# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
args = parser.parse_args()
p = args.input
labels = ["low50", "S50", "L350", "L3r50", "S100", "L3r75", "L3r100"]
data = {k: json.loads((p / f"{k}.json").read_text()) for k in labels}
rows = {
    k: {
        json.dumps([r["data_source"], r["task_id"]]): r
        for r in d["rows"]
        if r["verification"].get("status") == "verified"
    }
    for k, d in data.items()
}
for k, d in data.items():
    assert len(rows[k]) == d["metrics"]["eval/all/num_scored"]
    assert abs(np.mean([r["score"] for r in rows[k].values()]) - d["metrics"]["eval/all/avg_score"]) < 1e-12
h = json.loads((p / "L3r-exposure-history.json").read_text())["trained_prompt_steps"]
for step in (50, 75, 100):
    selected = [r for key, r in rows[f"L3r{step}"].items() if h.get(key, step + 1) > step]
    metrics = data[f"L3r{step}"]["metrics"]
    assert len(selected) == metrics["eval/exposure/unseen_so_far/num_scored"]
    assert abs(np.mean([r["score"] for r in selected]) - metrics["eval/exposure/unseen_so_far/avg_score"]) < 1e-12

pairs = (
    list(itertools.combinations(labels[:4], 2))
    + [("S50", "S100")]
    + list(itertools.combinations(["L3r50", "L3r75", "L3r100"], 2))
)
rng = np.random.default_rng(20261130)
summary = []
details = []
for a, b in pairs:
    keys = sorted(rows[a].keys() & rows[b].keys())
    for stratum in ["scored_intersection", "unseen_at_both"]:
        if stratum == "unseen_at_both":
            if not (a.startswith("L3r") and b.startswith("L3r")):
                summary.append(
                    {
                        "a": a,
                        "b": b,
                        "stratum": stratum,
                        "available": False,
                        "reason": "complete exposure history not logged for S/L3/low arms",
                    }
                )
                continue
            keys = [k for k in keys if h.get(k, 100000) > max(int(a[3:]), int(b[3:]))]
        delta = np.array([rows[b][k]["score"] - rows[a][k]["score"] for k in keys], dtype=float)
        draws = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(axis=1)
        lo, hi = np.quantile(draws, [0.025, 0.975])
        item = {
            "a": a,
            "b": b,
            "stratum": stratum,
            "available": True,
            "n": len(delta),
            "delta": float(delta.mean()),
            "ci95": [float(lo), float(hi)],
            "a_mean": float(np.mean([rows[a][k]["score"] for k in keys])),
            "b_mean": float(np.mean([rows[b][k]["score"] for k in keys])),
        }
        summary.append(item)
        for k, d in zip(keys, delta, strict=True):
            details.append(
                {
                    "a": a,
                    "b": b,
                    "stratum": stratum,
                    "task_key": k,
                    "a_score": rows[a][k]["score"],
                    "b_score": rows[b][k]["score"],
                    "delta": float(d),
                }
            )
result = {
    "seed": 20261130,
    "resamples": 10000,
    "delta_direction": "B minus A",
    "method": (
        "percentile paired row bootstrap, replacement, equal row weighting; verification.status=verified; dumped reward equals normalized verifier reward for each included row; no multiplicity correction"
    ),
    "comparisons": summary,
    "sources": {k: d["uri"] for k, d in data.items()},
    "exposure_source": json.loads((p / "L3r-exposure-history.json").read_text())["uri"],
}
(p / "paired-summary.json").write_text(json.dumps(result, indent=2))
with (p / "per-row-deltas.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(details[0]))
    w.writeheader()
    w.writerows(details)
for r in summary:
    if r["available"]:
        print(r["a"], r["b"], r["stratum"], r["n"], round(r["delta"], 6), [round(x, 6) for x in r["ci95"]])
