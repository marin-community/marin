# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read of belay-wn node lad: pairs every ``speedrun_arm ladder`` summary left in ``LAD_INDEX`` by rung and seed.

Per rung: Paloma macro loss of MuonH (``control``), softcap and the tuned MuonW; the paired differences softcap -
MuonH, softcap - tuned MuonW and MuonW - MuonH (mean, sd, one-sided 95% t upper bound); each as a compute multiplier
through Belay's fit L(C) = 1.2 + 62.036 C^-0.08657; step times; softcap's per-family final radii.

Tuned MuonW (the node's rule): at d512, the (lr mult, matrix wd, aux wd) point with the lowest seed 0-1 mean among
points with both seeds. At larger rungs, that same point if it ran there, else the best point with both seeds there
(flagged by ``<rung>/muonw_is_d512_tuned_point`` = 0).

    python -m experiments.belay_loop.ladder_read
"""

import json
import math
import os
import statistics
import sys
from pathlib import Path

from experiments.belay_loop.speedrun_arm import LAD_INDEX

FIT_E, FIT_A, FIT_ALPHA = 1.2, 62.036, 0.08657
T95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812}


def compute_multiplier(loss_candidate: float, loss_baseline: float) -> float:
    """Compute the baseline would need to reach the candidate's loss, over its own, by Belay's fit."""
    return ((loss_candidate - FIT_E) / (loss_baseline - FIT_E)) ** (-1.0 / FIT_ALPHA)


def paired(a: dict[int, float], b: dict[int, float]) -> dict:
    seeds = sorted(set(a) & set(b))
    diffs = [a[s] - b[s] for s in seeds]
    if not diffs:
        return {}
    out = {"mean": statistics.fmean(diffs), "n": len(diffs), "seeds": seeds, "diffs": diffs}
    if len(diffs) > 1:
        sd = statistics.stdev(diffs)
        out["sd"] = sd
        out["upper95"] = out["mean"] + T95.get(len(diffs) - 1, 1.645) * sd / math.sqrt(len(diffs))
    out["compute_multiplier"] = compute_multiplier(
        statistics.fmean(a[s] for s in seeds), statistics.fmean(b[s] for s in seeds)
    )
    return out


def load() -> list[dict]:
    from rigging.filesystem.storage_path import StoragePath

    root = StoragePath(LAD_INDEX)
    rows = []
    for path in root.ls():
        if str(path).endswith(".json"):
            rows.append(json.loads(path.read_bytes()))
    return rows


def wait_for_tags() -> None:
    """``LAD_WAIT_FOR=tag1,tag2``: poll the index until ``<tag>.json`` exists for each, up to ``LAD_WAIT_H`` hours.

    A node's read is released when its own arms end, but it may pair them with another node's arms (ladw r1012: lad's
    softcap d512 seed 0, r0890, was still queued on H100), which the scheduler cannot see."""
    import time

    from rigging.filesystem.storage_path import StoragePath

    tags = [t for t in os.environ.get("LAD_WAIT_FOR", "").split(",") if t]
    if not tags:
        return
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "8")) * 3600
    root = StoragePath(LAD_INDEX)
    while True:
        present = {Path(str(p)).name for p in root.ls()}
        missing = [t for t in tags if f"{t}.json" not in present]
        if not missing:
            print(f"index has every awaited entry: {tags}", flush=True)
            return
        if time.time() > deadline:
            sys.exit(f"gave up waiting for index entries {missing} in {LAD_INDEX}")
        print(f"waiting for index entries {missing}", flush=True)
        time.sleep(300)


def main() -> None:
    wait_for_tags()
    rows = load()
    print(f"{len(rows)} ladder summaries in {LAD_INDEX}")
    by = {}  # rung -> label -> seed -> summary
    for row in rows:
        if row.get("num_steps") != row.get("rung_steps"):
            continue  # shortened runs (the speedrun-length control) are not ladder evidence
        by.setdefault(row["rung"], {}).setdefault(row["label"], {})[int(row["seed"])] = row
    metrics, state, report = {}, {}, {}
    tuned_label = None
    for rung in ("d512", "d768", "d1024", "d1280"):
        if rung not in by:
            continue
        labels = by[rung]
        loss = {label: {s: r["paloma_macro_loss"] for s, r in seeds.items()} for label, seeds in labels.items()}
        for label, seeds in loss.items():
            metrics[f"{rung}/{label}/mean"] = statistics.fmean(seeds.values())
            metrics[f"{rung}/{label}/n"] = len(seeds)
            metrics[f"{rung}/{label}/step_time_s"] = statistics.fmean(r["step_time_s"] for r in labels[label].values())
        both = {k: v for k, v in loss.items() if k.startswith("muonw") and {0, 1} <= set(v)}
        if rung == "d512" and both:
            tuned_label = min(both, key=lambda k: (v := both[k])[0] + v[1])
        muonw = None
        if tuned_label in loss:
            muonw = tuned_label
        elif both:
            muonw = min(both, key=lambda k: both[k][0] + both[k][1])
        metrics[f"{rung}/muonw_is_d512_tuned_point"] = float(muonw is not None and muonw == tuned_label)
        report[f"{rung}/muonw_tuned"] = muonw
        cmp = {}
        if "softcap" in loss and "control" in loss:
            cmp["softcap_vs_muonh"] = paired(loss["softcap"], loss["control"])
        if muonw:
            if "softcap" in loss:
                cmp["softcap_vs_muonw"] = paired(loss["softcap"], loss[muonw])
            if "control" in loss:
                cmp["muonw_vs_muonh"] = paired(loss[muonw], loss["control"])
        for name, value in cmp.items():
            for key in ("mean", "n", "sd", "upper95", "compute_multiplier"):
                if key in value:
                    metrics[f"{rung}/{name}/{key}"] = value[key]
        if muonw and "softcap" in loss and {0, 1} <= set(loss["softcap"]) and {0, 1} <= set(loss[muonw]):
            # node ladw: tuned MuonW minus softcap on the seed 0-1 means only (revision 219's selection seeds).
            gap = statistics.fmean(loss[muonw][s] - loss["softcap"][s] for s in (0, 1))
            metrics[f"paloma_macro_loss_best_W_minus_softcap_{rung}"] = gap
            report[f"{rung}/best_W_minus_softcap_seed01"] = {
                "tuned": muonw,
                "per_seed": {s: loss[muonw][s] - loss["softcap"][s] for s in (0, 1)},
            }
            aux_values = {
                label: (labels[label][0].get("optimizer") or {}).get("muonw_aux_weight_decay") for label in both
            }
            report[f"{rung}/muonw_seed01_means"] = {
                label: {"mean": (v[0] + v[1]) / 2, "aux_wd": aux_values.get(label)} for label, v in both.items()
            }
        if "softcap" in loss:
            baselines = {"muonh": "control", "muonw": muonw}
            means = {
                k: statistics.fmean(loss[v].values()) for k, v in baselines.items() if v is not None and v in loss
            }
            if means:
                best = min(means, key=means.get)
                result = cmp.get(f"softcap_vs_{best}", {})
                if "mean" in result:
                    metrics[f"paloma_macro_loss_diff_softcap_vs_best_baseline_{rung}"] = result["mean"]
                    report[f"{rung}/best_baseline"] = best
            radii = {}
            for seed, row in labels["softcap"].items():
                for family, value in (row.get("family_radius_ratio") or {}).items():
                    radii.setdefault(family, []).append(value)
            for family, values in radii.items():
                state[f"{rung}/softcap_radius_ratio/{family}"] = statistics.fmean(values)
        report[rung] = {"losses": loss, "comparisons": cmp}
    if "d768/softcap/mean" in metrics:
        metrics["validation_loss"] = metrics["d768/softcap/mean"]
    elif "d512/softcap/mean" in metrics:
        metrics["validation_loss"] = metrics["d512/softcap/mean"]
    report["d512_tuned_muonw"] = tuned_label
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "lad_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": "", "report": "lad_report.json"}
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(metrics, indent=1, sort_keys=True))
    if "validation_loss" not in metrics:
        sys.exit("no softcap ladder result found: nothing to read")
    required = [name for name in os.environ.get("LAD_REQUIRE", "").split(",") if name]
    missing = [name for name in required if name not in metrics]
    if missing:
        sys.exit(f"required metrics missing (seed 0-1 pairs incomplete?): {missing}")


if __name__ == "__main__":
    main()
