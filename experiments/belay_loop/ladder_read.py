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


# ---------------------------------------------------------------- node lad4 (the person's four-rung ladder, seed 1)

LAD4_SEED = 1
LAD4_MUONW = "muonw-m1-w0.05-a0.05"  # the best measured MuonW (d512 seed 0-1 mean 2.87699); no new grid
NOISE_BAND = 0.005


def main_lad4(extra: tuple[str, ...] = (), node: str = "lad4") -> None:
    """Per rung, seed 1 only: Paloma macro loss of MuonH (``control``), softcap, nonsi, MuonW at ``LAD4_MUONW`` and
    every MuonC point; the single-seed differences candidate - MuonH and candidate - MuonW (``outside_band`` when
    |diff| > 0.005, sign kept), each as a compute multiplier by Belay's fit; step times; per-family final radii of the
    radial families. Metric names: ``paloma_macro_loss_diff_<cand>_vs_<muonh|muonw>_<rung>`` (MuonC: ``muonc`` for
    the point named by ``LAD4_MUONC`` or, when unset, every point as ``muonc-w<wd>``)."""
    wait_for_tags()
    rows = load()
    by = {}  # rung -> label -> summary (seed 1, full rung length)
    for row in rows:
        if row.get("num_steps") != row.get("rung_steps") or int(row["seed"]) != LAD4_SEED:
            continue
        by.setdefault(row["rung"], {})[row["label"]] = row
    print(f"{len(rows)} ladder summaries in {LAD_INDEX}; seed-{LAD4_SEED} full-length: "
          f"{ {rung: sorted(labels) for rung, labels in by.items()} }")  # fmt: skip
    chosen_muonc = os.environ.get("LAD4_MUONC")  # e.g. muonc-m1-w0.1-a0.05 once mcd picks its setting
    metrics, state, report = {}, {}, {}
    for rung in ("d512", "d768", "d1024", "d1280"):
        labels = by.get(rung, {})
        if not labels:
            continue
        names = {"muonh": "control", "softcap": "softcap", "nonsi": "nonsi", "muonw": LAD4_MUONW}
        names.update({label.replace("-", ""): label for label in extra})  # node ltd: tld, tld-p1 -> tldp1
        for label in sorted(labels):
            if label.startswith("muonc-"):
                short = "muonc" if label == chosen_muonc else "muonc-w" + label.split("-w")[1].split("-")[0]
                names[short] = label
        present = {short: labels[label] for short, label in names.items() if label in labels}
        rung_report = {"labels": {short: names[short] for short in present}}
        for short, row in present.items():
            metrics[f"{rung}/{short}/paloma_macro_loss"] = row["paloma_macro_loss"]
            metrics[f"{rung}/{short}/step_time_s"] = row["step_time_s"]
            rung_report[short] = {
                "paloma_macro_loss": row["paloma_macro_loss"], "step_time_s": row["step_time_s"],
                "hardware": row.get("hardware"), "tracking_url": row.get("tracking_url"),
                "loop_run_id": row.get("loop_run_id"), "grad_accum": row.get("grad_accum_microbatches"),
            }  # fmt: skip
            if short in ("softcap", "nonsi") or short in names and names[short] in extra:
                for family, value in (row.get("family_radius_ratio") or {}).items():
                    state[f"{rung}/{short}_radius_ratio/{family}"] = value
        for cand in [c for c in present if c not in ("muonh", "muonw")]:
            for base in ("muonh", "muonw", *(("softcap",) if names[cand] in extra else ())):
                if base not in present:
                    continue
                diff = present[cand]["paloma_macro_loss"] - present[base]["paloma_macro_loss"]
                key = f"paloma_macro_loss_diff_{cand}_vs_{base}_{rung}"
                metrics[key] = diff
                metrics[f"{key}/compute_multiplier"] = compute_multiplier(
                    present[cand]["paloma_macro_loss"], present[base]["paloma_macro_loss"]
                )
                metrics[f"{key}/outside_band"] = float(abs(diff) > NOISE_BAND) * (1.0 if diff > 0 else -1.0)
                metrics[f"{key}/step_time_change"] = present[cand]["step_time_s"] / present[base]["step_time_s"] - 1
        if "muonw" in present and "muonh" in present:
            diff = present["muonw"]["paloma_macro_loss"] - present["muonh"]["paloma_macro_loss"]
            metrics[f"paloma_macro_loss_diff_muonw_vs_muonh_{rung}"] = diff
        report[rung] = rung_report
    lead = "tld" if "tld" in extra else "softcap"
    for rung in ("d1280", "d1024", "d768", "d512"):
        if f"{rung}/{lead}/paloma_macro_loss" in metrics:
            metrics["validation_loss"] = metrics[f"{rung}/{lead}/paloma_macro_loss"]
            metrics["validation_loss_rung"] = float(rung.removeprefix("d"))
            break
    if "tld" in extra:
        # node ltd's prediction ltdp1 (per-rung majority of tl-d - softcap <= -0.003): the per-rung values, how many
        # rungs reach -0.003 and how many are beyond the 0.005 band either way, and their median.
        for base in ("softcap", "muonh", "muonw"):
            diffs = {r: metrics[f"paloma_macro_loss_diff_tld_vs_{base}_{r}"] for r in ("d512", "d768", "d1024", "d1280")
                     if f"paloma_macro_loss_diff_tld_vs_{base}_{r}" in metrics}  # fmt: skip
            if not diffs:
                continue
            metrics[f"paloma_macro_loss_diff_tld_vs_{base}"] = statistics.median(diffs.values())
            metrics[f"tld_vs_{base}/rungs"] = len(diffs)
            metrics[f"tld_vs_{base}/rungs_le_-0.003"] = sum(v <= -0.003 for v in diffs.values())
            metrics[f"tld_vs_{base}/rungs_better_beyond_band"] = sum(v < -NOISE_BAND for v in diffs.values())
            metrics[f"tld_vs_{base}/rungs_worse_beyond_band"] = sum(v > NOISE_BAND for v in diffs.values())
            report[f"tld_vs_{base}"] = diffs
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{node}_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": "", "report": f"{node}_report.json"}
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(metrics, indent=1, sort_keys=True))
    if "validation_loss" not in metrics:
        sys.exit(f"no seed-1 {lead} ladder result found: nothing to read")
    required = [name for name in os.environ.get("LAD_REQUIRE", "").split(",") if name]
    missing = [name for name in required if name not in metrics]
    if missing:
        sys.exit(f"required metrics missing (rungs unfinished?): {missing}")


def main_ltd() -> None:
    """Node ltd: lad4's per-rung seed-1 read with tl-d (``tld``) and its power-1 control (``tld-p1``) added; tl-d is
    also compared with softcap (``paloma_macro_loss_diff_tld_vs_softcap_<rung>``)."""
    main_lad4(extra=("tld", "tld-p1"), node="ltd")


# ---------------------------------------------------------------- node lmca (tl-d's matched MuonC + anneals bar)

LMCA_LABEL = "muonc-tld-m1-w0.1-a0.05"  # lad4's MuonC (lambda 0.1, aux 0.05) with tl-d's head and matrix anneals


def main_lmca() -> None:
    """Node lmca, per rung, seed 1: tl-d minus MuonC + the same anneals (the prediction lmcap1, its median over the
    rungs and how many rungs are beyond the 0.005 band either way); the anneal gain on MuonC (MuonC+anneal - lad4's
    MuonC at lambda 0.1) beside the anneal gain on softcap (tl-d - softcap, ltd); the weight-normalization-specific
    part of tl-d's anneal gain (their difference); MuonC+anneal against MuonW and MuonH; compute multipliers by
    Belay's fit; step times; MuonC+anneal's per-family final weight-norm ratios."""
    wait_for_tags()
    rows = load()
    by = {}
    for row in rows:
        if row.get("num_steps") != row.get("rung_steps") or int(row["seed"]) != LAD4_SEED:
            continue
        by.setdefault(row["rung"], {})[row["label"]] = row
    names = {"mca": LMCA_LABEL, "tld": "tld", "muonc": "muonc-m1-w0.1-a0.05", "softcap": "softcap",
             "muonw": LAD4_MUONW, "muonh": "control"}  # fmt: skip
    pairs = (("tld", "mca"), ("mca", "muonc"), ("tld", "softcap"), ("mca", "muonw"), ("mca", "muonh"),
             ("muonc", "muonw"), ("tld", "muonw"))  # fmt: skip
    metrics, state, report, headline = {}, {}, {}, {}
    for rung in ("d512", "d768", "d1024", "d1280"):
        labels = by.get(rung, {})
        present = {short: labels[label] for short, label in names.items() if label in labels}
        rung_report = {}
        for short, row in present.items():
            metrics[f"{rung}/{short}/paloma_macro_loss"] = row["paloma_macro_loss"]
            metrics[f"{rung}/{short}/step_time_s"] = row["step_time_s"]
            rung_report[short] = {
                "label": names[short], "paloma_macro_loss": row["paloma_macro_loss"], "step_time_s": row["step_time_s"],
                "hardware": row.get("hardware"), "tracking_url": row.get("tracking_url"),
                "loop_run_id": row.get("loop_run_id"),
            }  # fmt: skip
        if "mca" in present:
            for family, value in (present["mca"].get("family_radius_ratio") or {}).items():
                state[f"{rung}/muonc_anneal_weight_norm_ratio/{family}"] = value
            if present["mca"].get("family_radius_ratio"):
                state[f"{rung}/weight_matrix_norm"] = statistics.median(present["mca"]["family_radius_ratio"].values())
            state[f"{rung}/tokens_per_second"] = present["mca"]["tokens_per_second"]
        for a, b in pairs:
            if a in present and b in present:
                la, lb = present[a]["paloma_macro_loss"], present[b]["paloma_macro_loss"]
                key = f"paloma_macro_loss_diff_{a}_minus_{b}_{rung}"
                metrics[key] = la - lb
                metrics[f"{key}/compute_multiplier"] = compute_multiplier(la, lb)
                metrics[f"{key}/outside_band"] = float(abs(la - lb) > NOISE_BAND) * (1.0 if la > lb else -1.0)
        if "tld" in present and "mca" in present:
            headline[rung] = present["tld"]["paloma_macro_loss"] - present["mca"]["paloma_macro_loss"]
            metrics[f"paloma_macro_loss_diff_tld_minus_muonc_anneal_{rung}"] = headline[rung]
        if all(k in present for k in ("tld", "softcap", "mca", "muonc")):
            # tl-d's anneal gain on softcap minus the same anneals' gain on MuonC (negative: WN-specific gain).
            metrics[f"anneal_gain_wn_specific_{rung}"] = (
                present["tld"]["paloma_macro_loss"] - present["softcap"]["paloma_macro_loss"]
            ) - (present["mca"]["paloma_macro_loss"] - present["muonc"]["paloma_macro_loss"])
        report[rung] = rung_report
    if headline:
        metrics["paloma_macro_loss_diff_tld_minus_muonc_anneal"] = statistics.median(headline.values())
        metrics["tld_minus_muonc_anneal/rungs"] = len(headline)
        metrics["tld_minus_muonc_anneal/rungs_tld_better_beyond_band"] = sum(v < -NOISE_BAND for v in headline.values())
        metrics["tld_minus_muonc_anneal/rungs_muonc_anneal_better_beyond_band"] = sum(
            v > NOISE_BAND for v in headline.values()
        )
        metrics["tld_minus_muonc_anneal/rungs_muonc_anneal_matches_or_beats"] = sum(
            v >= -NOISE_BAND for v in headline.values()
        )
        report["tld_minus_muonc_anneal"] = headline
    for rung in ("d1280", "d1024", "d768", "d512"):
        if f"{rung}/mca/paloma_macro_loss" in metrics:
            metrics["validation_loss"] = metrics[f"{rung}/mca/paloma_macro_loss"]
            metrics["validation_loss_rung"] = float(rung.removeprefix("d"))
            break
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "lmca_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": "", "report": "lmca_report.json"}
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(metrics, indent=1, sort_keys=True))
    if "validation_loss" not in metrics or not headline:
        sys.exit("no seed-1 MuonC + anneal ladder result paired with tl-d: nothing to read")
    required = [name for name in os.environ.get("LAD_REQUIRE", "").split(",") if name]
    missing = [name for name in required if name not in metrics]
    if missing:
        sys.exit(f"required metrics missing (rungs unfinished?): {missing}")
