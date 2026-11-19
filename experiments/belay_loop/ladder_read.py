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
        try:
            present = {Path(str(p)).name for p in root.ls()}
        except FileNotFoundError:  # no arm has written to a fresh index yet (lbt r1631)
            present = set()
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


# ---------------------------------------------------------------- node lwh (head-tuned MuonW on every rung, seed 1)

LWH_MUONW = LAD4_MUONW + "-h0.35"  # lad4's MuonW point with its AdamW head LR x0.35 (the best measured d768 head, L84)
LWH_CLOSE_THRESHOLD = -0.003  # prediction lwhp1: W035 - Wdefault <= -0.003 on a majority of rungs


def main_lwh() -> None:
    """Per rung, seed 1, full length: head-tuned MuonW (``LWH_MUONW``, the primary MuonW reference) against lad4's
    default-head MuonW (``LAD4_MUONW``, secondary), and every other seed-1 label in the index (MuonH ``control``,
    softcap, nonsi, tl-d, MuonC ...) against both. Metrics:

    - ``paloma_macro_loss_diff_W035_minus_Wdefault_<rung>`` and, over the rungs present, its mean as
      ``paloma_macro_loss_diff_W035_minus_Wdefault`` with ``.../rungs_le_-0.003`` and ``.../rungs`` (majority rule).
    - ``paloma_macro_loss_diff_<label>_vs_W035_<rung>`` and ``..._vs_Wdefault_<rung>`` (negative: the label is
      better), with ``/outside_band`` (sign of the diff when |diff| > 0.005) and ``/compute_multiplier``.
    - ``<rung>/<label>_margin_closed_fraction``: for a label that beats default-head MuonW, the share of that margin
      the head-tuned MuonW removes, (Wdefault - W035) / (Wdefault - label)."""
    wait_for_tags()
    rows = load()
    by = {}
    for row in rows:
        if row.get("num_steps") != row.get("rung_steps") or int(row["seed"]) != LAD4_SEED:
            continue
        by.setdefault(row["rung"], {})[row["label"]] = row
    print(f"{len(rows)} ladder summaries in {LAD_INDEX}; seed-{LAD4_SEED} full-length: "
          f"{ {rung: sorted(labels) for rung, labels in by.items()} }")  # fmt: skip
    metrics, state, report, closes = {}, {}, {}, []
    for rung in ("d512", "d768", "d1024", "d1280"):
        labels = by.get(rung, {})
        w35, wdef = labels.get(LWH_MUONW), labels.get(LAD4_MUONW)
        rung_report = {
            label: {"paloma_macro_loss": row["paloma_macro_loss"], "hardware": row.get("hardware"),
                    "tracking_url": row.get("tracking_url"), "loop_run_id": row.get("loop_run_id"),
                    "step_time_s": row.get("step_time_s")}
            for label, row in sorted(labels.items())
        }  # fmt: skip
        report[rung] = rung_report
        for label, row in labels.items():
            metrics[f"{rung}/{label}/paloma_macro_loss"] = row["paloma_macro_loss"]
        if w35 is None:
            continue
        if wdef is not None:
            d = w35["paloma_macro_loss"] - wdef["paloma_macro_loss"]
            metrics[f"paloma_macro_loss_diff_W035_minus_Wdefault_{rung}"] = d
            closes.append(d)
        refs = {"W035": w35, "Wdefault": wdef}
        for label, row in labels.items():
            if label in (LWH_MUONW, LAD4_MUONW):
                continue
            for ref_name, ref in refs.items():
                if ref is None:
                    continue
                d = row["paloma_macro_loss"] - ref["paloma_macro_loss"]
                key = f"paloma_macro_loss_diff_{label}_vs_{ref_name}_{rung}"
                metrics[key] = d
                metrics[f"{key}/outside_band"] = float(abs(d) > NOISE_BAND) * (1.0 if d > 0 else -1.0)
                metrics[f"{key}/compute_multiplier"] = compute_multiplier(row["paloma_macro_loss"], ref["paloma_macro_loss"])
            if wdef is not None and row["paloma_macro_loss"] < wdef["paloma_macro_loss"]:
                margin = wdef["paloma_macro_loss"] - row["paloma_macro_loss"]
                metrics[f"{rung}/{label}_margin_closed_fraction"] = (
                    wdef["paloma_macro_loss"] - w35["paloma_macro_loss"]
                ) / margin
        for family, value in (w35.get("family_radius_ratio") or {}).items():
            state[f"{rung}/W035_weight_norm_ratio/{family}"] = value
    if closes:
        metrics["paloma_macro_loss_diff_W035_minus_Wdefault"] = statistics.fmean(closes)
        metrics["paloma_macro_loss_diff_W035_minus_Wdefault/rungs"] = float(len(closes))
        metrics["paloma_macro_loss_diff_W035_minus_Wdefault/rungs_le_-0.003"] = float(
            sum(d <= LWH_CLOSE_THRESHOLD for d in closes)
        )
    for rung in ("d1280", "d1024", "d768", "d512"):
        if f"{rung}/{LWH_MUONW}/paloma_macro_loss" in metrics:
            metrics["validation_loss"] = metrics[f"{rung}/{LWH_MUONW}/paloma_macro_loss"]
            metrics["validation_loss_rung"] = float(rung.removeprefix("d"))
            break
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "lwh_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": "", "report": "lwh_report.json"}
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(metrics, indent=1, sort_keys=True))
    if "validation_loss" not in metrics:
        sys.exit(f"no seed-1 {LWH_MUONW} ladder result found: nothing to read")
    required = [name for name in os.environ.get("LAD_REQUIRE", "").split(",") if name]
    missing = [name for name in required if name not in metrics]
    if missing:
        sys.exit(f"required metrics missing (rungs unfinished?): {missing}")


# ---------------------------------------------------------------- node lmc (head-scaled MuonC on every rung, seed 1)

LMC_DEFAULT = "muonc-m1-w0.1-a0.05"  # lad4's MuonC at matrix decay 0.1 (the d768 KMA best lambda), default head
LMC_HEAD = LMC_DEFAULT + "-h0.35"  # the same with its AdamW head LR x0.35 (lwh's head flag)
LMC_CANDIDATES = ("softcap", "nonsi", "tld")  # the weight-normalized ladder candidates (tld: node ltd's tl-d)


def main_lmc() -> None:
    """Per rung, seed 1, full length. The MuonC bar is the lower final Paloma macro loss of lad4's default-head MuonC
    (``LMC_DEFAULT``) and the head-scaled MuonC (``LMC_HEAD``), since the KMA head multiplier does not transfer by
    construction (revision 248's rule, applied to MuonC). The MuonW-family bar is the lowest of those two, lad4's
    default-head MuonW and lwh's head x0.35 MuonW. Metrics (negative diffs: the candidate is better):

    - ``<rung>/<label>/paloma_macro_loss`` for every seed-1 label; ``<rung>/muonc_bar``, ``<rung>/muonc_bar_is_head_scaled``,
      ``<rung>/muonw_family_bar`` and ``<rung>/muonw_family_bar_label_is_muonc``.
    - ``paloma_macro_loss_diff_C035_minus_Cdefault_<rung>``; ``paloma_macro_loss_diff_Cbar_vs_Wbar_<rung>`` (MuonC bar
      minus the better of the two MuonW runs); ``paloma_macro_loss_diff_Cbar_vs_muonh_<rung>``.
    - ``paloma_macro_loss_diff_<cand>_vs_Cbar_<rung>`` and ``..._vs_Wfamily_<rung>`` for softcap, nonsi, tld, with
      ``/outside_band`` (sign of the diff when |diff| > 0.005) and ``/compute_multiplier`` by Belay's fit.
    - ``wn_best_vs_Cbar_<rung>``: the best weight-normalized candidate on the rung minus the MuonC bar; and over rungs
      ``wn_leads_Cbar_beyond_band_rungs`` / ``rungs_with_Cbar_and_wn`` (the node's outcome: a lead beyond the band on
      most rungs), and the same count per candidate."""
    wait_for_tags()
    rows = load()
    by = {}
    for row in rows:
        if row.get("num_steps") != row.get("rung_steps") or int(row["seed"]) != LAD4_SEED:
            continue
        by.setdefault(row["rung"], {})[row["label"]] = row
    print(f"{len(rows)} ladder summaries in {LAD_INDEX}; seed-{LAD4_SEED} full-length: "
          f"{ {rung: sorted(labels) for rung, labels in by.items()} }")  # fmt: skip
    metrics, state, report = {}, {}, {}
    leads, compared = {c: 0 for c in LMC_CANDIDATES + ("wn",)}, {c: 0 for c in LMC_CANDIDATES + ("wn",)}
    last_bar = None
    for rung in ("d512", "d768", "d1024", "d1280"):
        labels = by.get(rung, {})
        loss = {label: row["paloma_macro_loss"] for label, row in labels.items()}
        report[rung] = {
            label: {"paloma_macro_loss": row["paloma_macro_loss"], "hardware": row.get("hardware"),
                    "tracking_url": row.get("tracking_url"), "loop_run_id": row.get("loop_run_id"),
                    "step_time_s": row.get("step_time_s")}
            for label, row in sorted(labels.items())
        }  # fmt: skip
        for label, value in loss.items():
            metrics[f"{rung}/{label}/paloma_macro_loss"] = value
        cs = {k: loss[k] for k in (LMC_DEFAULT, LMC_HEAD) if k in loss}
        if not cs:
            continue
        if len(cs) == 2:
            metrics[f"paloma_macro_loss_diff_C035_minus_Cdefault_{rung}"] = loss[LMC_HEAD] - loss[LMC_DEFAULT]
        bar_label = min(cs, key=cs.get)
        bar = cs[bar_label]
        last_bar = bar
        metrics[f"{rung}/muonc_bar"] = bar
        metrics[f"{rung}/muonc_bar_is_head_scaled"] = float(bar_label == LMC_HEAD)
        metrics[f"{rung}/muonc_bar_from_both"] = float(len(cs) == 2)
        ws = {k: loss[k] for k in (LAD4_MUONW, LWH_MUONW) if k in loss}
        family = {**cs, **ws}
        fam_label = min(family, key=family.get)
        metrics[f"{rung}/muonw_family_bar"] = family[fam_label]
        metrics[f"{rung}/muonw_family_bar_label_is_muonc"] = float(fam_label.startswith("muonc-"))
        report[rung]["bars"] = {"muonc": bar_label, "muonw_family": fam_label, "muonw_runs": sorted(ws)}
        if ws:
            metrics[f"paloma_macro_loss_diff_Cbar_vs_Wbar_{rung}"] = bar - min(ws.values())
        if "control" in loss:
            metrics[f"paloma_macro_loss_diff_Cbar_vs_muonh_{rung}"] = bar - loss["control"]
        best_wn = None
        for cand in LMC_CANDIDATES:
            if cand not in loss:
                continue
            best_wn = cand if best_wn is None or loss[cand] < loss[best_wn] else best_wn
            for ref_name, ref in (("Cbar", bar), ("Wfamily", family[fam_label])):
                d = loss[cand] - ref
                key = f"paloma_macro_loss_diff_{cand}_vs_{ref_name}_{rung}"
                metrics[key] = d
                metrics[f"{key}/outside_band"] = float(abs(d) > NOISE_BAND) * (1.0 if d > 0 else -1.0)
                metrics[f"{key}/compute_multiplier"] = compute_multiplier(loss[cand], ref)
            compared[cand] += 1
            leads[cand] += int(loss[cand] - bar < -NOISE_BAND)
        if best_wn is not None:
            d = loss[best_wn] - bar
            metrics[f"wn_best_vs_Cbar_{rung}"] = d
            report[rung]["best_wn"] = best_wn
            compared["wn"] += 1
            leads["wn"] += int(d < -NOISE_BAND)
        for label in (LMC_HEAD, LMC_DEFAULT, LAD4_MUONW, LWH_MUONW):
            for fam, value in ((labels.get(label) or {}).get("family_radius_ratio") or {}).items():
                state[f"{rung}/{label}/weight_norm_ratio/{fam}"] = value
    metrics["wn_leads_Cbar_beyond_band_rungs"] = float(leads["wn"])
    metrics["rungs_with_Cbar_and_wn"] = float(compared["wn"])
    for cand in LMC_CANDIDATES:
        metrics[f"{cand}_leads_Cbar_beyond_band_rungs"] = float(leads[cand])
        metrics[f"{cand}_rungs_with_Cbar"] = float(compared[cand])
    if last_bar is not None:
        metrics["validation_loss"] = last_bar  # the MuonC bar at the largest rung that has one
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "lmc_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": "", "report": "lmc_report.json"}
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(metrics, indent=1, sort_keys=True))
    if "validation_loss" not in metrics:
        sys.exit(f"no seed-1 MuonC ({LMC_DEFAULT} or {LMC_HEAD}) ladder result found: nothing to read")
    required = [name for name in os.environ.get("LAD_REQUIRE", "").split(",") if name]
    missing = [name for name in required if name not in metrics]
    if missing:
        sys.exit(f"required metrics missing (rungs unfinished?): {missing}")


# Node d5s0 (revision 274): the person's d512 second seed. Seed 0's seven settings ran at one commit into their own
# index (``LAD_INDEX`` set by the arms, e.g. index-d5s0), so every seed-0 pair is same-commit. Seed 1 comes from the
# ledger (measured, Paloma macro loss at full length 10767 steps); those arms ran at several commits, so the two-seed
# means are flagged cross-commit. Where a seed-1 setting has several copies, their mean is used (revision 271).
D5S0_SEED1 = {
    "control": {"r0909": 2.8696916103363037},
    "softcap": {"r0910": 2.8593859672546387, "r1208": 2.8586411476135254, "r1287": 2.8622398376464844},
    "nonsi": {"r1128": 2.86042857170105},
    "tld": {"r1201": 2.8512842655181885},
    "muonw-m1-w0.05-a0.05-h0.35": {"r1190": 2.8730552196502686, "r1191": 2.8737149238586426},
    "muonc-m1-w0.1-a0.05-h0.35": {"r1249": 2.8638675212860107, "r1289": 2.861238956451416},
    "muonc-tld-m1-w0.1-a0.05": {"r1257": 2.856248378753662},
}
D5S0_NAMES = {
    "control": "muonh", "softcap": "softcap", "nonsi": "nonsi", "tld": "tld",
    "muonw-m1-w0.05-a0.05-h0.35": "muonw_h", "muonc-m1-w0.1-a0.05-h0.35": "muonc_h",
    "muonc-tld-m1-w0.1-a0.05": "muonc_anneal",
}  # fmt: skip
D5S0_PAIRS = (
    # (candidate, reference): the node's reads. softcap/nonsi vs MuonC-h; tl-d vs MuonC + anneals; each vs MuonH;
    # and against head-x0.35 MuonW, the MuonW reference.
    ("softcap", "muonc_h"), ("nonsi", "muonc_h"), ("tld", "muonc_anneal"),
    ("softcap", "muonh"), ("nonsi", "muonh"), ("tld", "muonh"), ("muonc_h", "muonh"), ("muonc_anneal", "muonh"),
    ("muonw_h", "muonh"), ("softcap", "muonw_h"), ("nonsi", "muonw_h"), ("tld", "muonw_h"), ("muonc_h", "muonw_h"),
    ("tld", "softcap"), ("muonc_anneal", "muonc_h"),
)  # fmt: skip


def main_d5s0() -> None:
    """Seed-0 same-commit gaps ``paloma_macro_loss_gap_<cand>_minus_<ref>`` (negative: candidate better) with
    ``/outside_band`` (+1/-1 beyond the 0.005 band, 0 a tie, revision 271) and ``/compute_multiplier``; the seed-1
    gaps (``..._s1``, copy means) and the two-seed mean gaps (``..._mean2``, flagged cross-commit by
    ``seed1_cross_commit`` = 1); per-setting losses; the outcome counts; radii and step times as state."""
    from experiments.belay_loop.speedrun_arm import D5S0_LABELS

    tags = [f"d512-{label}-s0" for label in D5S0_LABELS]
    os.environ.setdefault("LAD_WAIT_FOR", ",".join(tags))
    wait_for_tags()
    rows = {}
    for row in load():
        if row.get("rung") == "d512" and int(row.get("seed", -1)) == 0 and row.get("num_steps") == row.get("rung_steps"):
            rows[row["label"]] = row
    missing = [label for label in D5S0_LABELS if label not in rows]
    print(f"seed-0 d512 entries in {LAD_INDEX}: {sorted(rows)}; missing {missing}", flush=True)
    metrics, state, report = {"seed1_cross_commit": 1.0}, {}, {"seed0": {}, "seed1": D5S0_SEED1}
    s0 = {D5S0_NAMES[label]: rows[label]["paloma_macro_loss"] for label in D5S0_LABELS if label in rows}
    s1 = {D5S0_NAMES[label]: statistics.fmean(v.values()) for label, v in D5S0_SEED1.items()}
    commits = sorted({str(rows[label].get("source_commit")) for label in rows})
    metrics["seed0_commits"] = float(len(commits))
    report["seed0_commits"] = commits
    for label, row in rows.items():
        name = D5S0_NAMES[label]
        metrics[f"{name}/paloma_macro_loss_s0"] = row["paloma_macro_loss"]
        metrics[f"{name}/paloma_macro_loss_s1"] = s1[name]
        metrics[f"{name}/paloma_macro_loss_mean2"] = (row["paloma_macro_loss"] + s1[name]) / 2
        report["seed0"][label] = {k: row.get(k) for k in ("paloma_macro_loss", "hardware", "tracking_url", "loop_run_id",
                                                           "step_time_s", "source_commit")}  # fmt: skip
        if row.get("step_time_s") is not None:
            state[f"{name}/step_time_s"] = row["step_time_s"]
            state[f"{name}/tokens_per_second_rel"] = 1.0 / row["step_time_s"]
        for fam, value in (row.get("family_radius_ratio") or {}).items():
            state[f"{name}/weight_norm_ratio/{fam}"] = value
    leads = ties = losses = 0
    for cand, ref in D5S0_PAIRS:
        if cand not in s0 or ref not in s0:
            continue
        key = f"paloma_macro_loss_gap_{cand}_minus_{ref}"
        d0 = s0[cand] - s0[ref]
        metrics[key] = d0
        metrics[f"{key}/outside_band"] = float(abs(d0) > NOISE_BAND) * (1.0 if d0 > 0 else -1.0)
        metrics[f"{key}/compute_multiplier"] = compute_multiplier(s0[cand], s0[ref])
        d1 = s1[cand] - s1[ref]
        metrics[f"{key}_s1"] = d1
        metrics[f"{key}_mean2"] = (d0 + d1) / 2
        metrics[f"{key}_mean2/outside_band"] = float(abs((d0 + d1) / 2) > NOISE_BAND) * (1.0 if d0 + d1 > 0 else -1.0)
        if (cand, ref) in (("softcap", "muonc_h"), ("nonsi", "muonc_h"), ("tld", "muonc_anneal")):
            leads += int(d0 < -NOISE_BAND)
            losses += int(d0 > NOISE_BAND)
            ties += int(abs(d0) <= NOISE_BAND)
    metrics["wn_matched_leads_beyond_band_s0"] = float(leads)
    metrics["wn_matched_ties_s0"] = float(ties)
    metrics["wn_matched_losses_beyond_band_s0"] = float(losses)
    if "softcap" in s0:
        metrics["paloma_macro_loss"] = s0["softcap"]
        metrics["validation_loss"] = min(s0.values())
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "d5s0_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": "", "report": "d5s0_report.json"}
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(metrics, indent=1, sort_keys=True))
    if missing:
        sys.exit(f"seed-0 d512 entries missing from {LAD_INDEX}: {missing}")
    if len(commits) != 1:
        sys.exit(f"seed-0 arms ran at more than one commit: {commits}")


# Node lbt (t0065): the law-cap no-decay ball against the same-commit MuonC + tl-d's anneals, d512 and d768, seed 1.
LBT_CONTROL = "muonc-tld-m1-w0.1-a0.05"
LBT_BALLS = ("lawball", "lawball-k0.5", "lawball-k1")
LBT_RUNGS = ("d512", "d768")
# The same setting's earlier run (lmca, commit f2d0445118, GB200): the control arms' reproduction target.
LBT_LMCA = {"d512": 2.856248378753662, "d768": 2.6060054302215576}
LBT_PREREG_LOW, LBT_PREREG_HIGH, LBT_REFUTE = -0.004, 0.004, 0.006


def main_lbt() -> None:
    """``validation_loss_diff_vs_control`` = max over d512, d768 of (law-cap ball at kappa_mult 0.7071) - (same-commit
    MuonC + tl-d), the prediction lbtp1; each rung's diff with its band reading (revision 271: |d| <= 0.005 a tie) and
    t0065's pre-registered reading ([-0.004, +0.004] holds; >= +0.006 or <= -0.006 refutes); the cap bracket (k0.5,
    k1) against the same control; each control against its lmca run; cap occupancy and hidden-norm totals as state."""
    tags = [f"{rung}-{label}-s1" for rung in LBT_RUNGS for label in ("lawball", LBT_CONTROL)]
    os.environ.setdefault("LAD_WAIT_FOR", ",".join(tags))
    wait_for_tags()
    rows = {}
    for row in load():
        if int(row.get("seed", -1)) == 1 and row.get("num_steps") == row.get("rung_steps"):
            rows[(row.get("rung"), row.get("label"))] = row
    metrics, state, report = {}, {}, {}
    diffs, missing = [], []
    for rung in LBT_RUNGS:
        control = rows.get((rung, LBT_CONTROL))
        if control is None:
            missing.append(f"{rung}-{LBT_CONTROL}")
            continue
        c = control["paloma_macro_loss"]
        metrics[f"{rung}/muonc_tld_paloma_macro_loss"] = c
        metrics[f"{rung}/control_minus_lmca"] = c - LBT_LMCA[rung]
        report[f"{rung}/control"] = {k: control.get(k) for k in ("paloma_macro_loss", "hardware", "tracking_url",
                                                                  "loop_run_id", "step_time_s", "source_commit")}  # fmt: skip
        for label in LBT_BALLS:
            ball = rows.get((rung, label))
            if ball is None:
                if label == "lawball":
                    missing.append(f"{rung}-{label}")
                continue
            name = label.replace("-", "_")
            b = ball["paloma_macro_loss"]
            d = b - c
            metrics[f"{rung}/{name}_paloma_macro_loss"] = b
            metrics[f"{rung}/{name}_minus_muonc_tld"] = d
            metrics[f"{rung}/{name}_minus_muonc_tld/outside_band"] = float(abs(d) > NOISE_BAND) * (1.0 if d > 0 else -1.0)
            metrics[f"{rung}/{name}_minus_muonc_tld/compute_multiplier"] = compute_multiplier(b, c)
            opt = ball.get("optimizer") or {}
            metrics[f"{rung}/{name}_cap_in_U"] = opt.get("law_ball_kappa")
            report[f"{rung}/{label}"] = {k: ball.get(k) for k in ("paloma_macro_loss", "hardware", "tracking_url",
                                                                   "loop_run_id", "step_time_s", "source_commit")}  # fmt: skip
            series = ball.get("hidden_series") or {}
            for key, value in (series.get("final") or {}).items():
                if key.count("/") == 1:
                    state[f"{rung}/{name}/{key}_final"] = value
            for frac, row in (series.get("marks") or {}).items():
                for key in ("lawball/occupancy_mean", "lawball/frac_slices_on_cap", "hidden/norm_total"):
                    if key in row:
                        state[f"{rung}/{name}/{key}_at_{frac}"] = row[key]
            if label == "lawball":
                diffs.append(d)
                metrics[f"{rung}/prereg_holds"] = float(LBT_PREREG_LOW <= d <= LBT_PREREG_HIGH)
                metrics[f"{rung}/refuted"] = float(d >= LBT_REFUTE or d <= -LBT_REFUTE)
        cser = control.get("hidden_series") or {}
        if "hidden/norm_total" in (cser.get("final") or {}):
            state[f"{rung}/muonc_tld/hidden/norm_total_final"] = cser["final"]["hidden/norm_total"]
            state[f"{rung}/muonc_tld/hidden_norm_total_peak"] = cser.get("hidden_norm_total_peak")
        best = min((rows[(rung, lab)]["paloma_macro_loss"], lab) for lab in LBT_BALLS if (rung, lab) in rows) if any(
            (rung, lab) in rows for lab in LBT_BALLS) else None  # fmt: skip
        if best:
            metrics[f"{rung}/best_cap_label_is_default"] = float(best[1] == "lawball")
            metrics[f"{rung}/best_cap_minus_muonc_tld"] = best[0] - c
    if diffs:
        metrics["validation_loss_diff_vs_control"] = max(diffs)
        metrics["prereg_holds_both"] = float(len(diffs) == 2 and all(LBT_PREREG_LOW <= d <= LBT_PREREG_HIGH for d in diffs))
    if ("d768", "lawball") in rows:
        metrics["validation_loss"] = rows[("d768", "lawball")]["paloma_macro_loss"]
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "lbt_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": "", "report": "lbt_report.json"}
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(metrics, indent=1, sort_keys=True))
    if missing:
        sys.exit(f"lbt entries missing from {LAD_INDEX}: {missing}")


# Node lbx (q0143): lbt's design at the top two rungs. Same-commit pairs in this arm's LAD_INDEX (index-lbx); the
# ladder's earlier MuonC + tl-d (lmca) and tl-d (ltd) runs at each rung are read from the main ladder index, as
# cross-commit references. After the losses, j0004's / lbe's read-only cap check runs on each arm's final checkpoint.
LBX_RUNGS = ("d1024", "d1280")
LBX_MAIN_INDEX = "s3://marin-us-east-04a/kaiyuew/research-loop/index-lad"
LBX_CAP_PASS = 0.97  # every family's max |W|/cap at the end (the node's pass rule)
LBX_LAWBALL_MULT = 0.7071067811865476


def lbx_caps(specs: list[str], wait_h: float) -> dict:
    """Runs ``lbe_caps`` (read-only, CPU) in its own run dir and returns its result.json."""
    import subprocess

    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run")) / "caps"
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "LOOP_RUN_DIR": str(out), "JAX_PLATFORMS": "cpu"}
    command = [sys.executable, "-m", "experiments.belay_loop.lbe_caps", *specs, "--wait-final-h", str(wait_h)]
    print(f"cap check: {' '.join(command)}", flush=True)
    code = subprocess.call(command, env=env)
    if code != 0:
        raise RuntimeError(f"the cap check exited {code}")
    return json.loads((out / "result.json").read_text())


def main_lbx() -> None:
    """``<rung>/lawball_minus_muonc_tld`` (predictions lbxp1-3) = law-cap ball (kappa_mult 0.7071) - same-commit
    MuonC + tl-d's anneals, d1024 and d1280, seed 1, with the 0.005 band, the pre-registered reading and the compute
    multiplier; each ball against the ladder's earlier MuonC + anneals and tl-d at its rung (cross-commit); then the
    cap check (39/39 Muon leaves capped, every family's max |W|/cap >= 0.97, controls 0 capped). A ball that fails the
    cap check is void: its diffs are reported under ``void/`` and the arm exits non-zero."""
    from experiments.belay_loop.speedrun_arm import read_json

    tags = [f"{rung}-{label}-s1" for rung in LBX_RUNGS for label in ("lawball", LBT_CONTROL)]
    os.environ.setdefault("LAD_WAIT_FOR", ",".join(tags))
    wait_for_tags()
    rows = {}
    for row in load():
        if int(row.get("seed", -1)) == 1 and row.get("num_steps") == row.get("rung_steps"):
            rows[(row.get("rung"), row.get("label"))] = row
    metrics, state, report, missing = {}, {}, {}, []
    keys = ("paloma_macro_loss", "hardware", "layout", "tracking_url", "loop_run_id", "step_time_s", "source_commit",
            "store_dir", "resumed")  # fmt: skip
    for rung in LBX_RUNGS:
        control, ball = rows.get((rung, LBT_CONTROL)), rows.get((rung, "lawball"))
        if control is None or ball is None:
            missing += [f"{rung}-{lab}" for lab, r in (("lawball", ball), (LBT_CONTROL, control)) if r is None]
            continue
        b, c = ball["paloma_macro_loss"], control["paloma_macro_loss"]
        d = b - c
        metrics[f"{rung}/lawball_paloma_macro_loss"] = b
        metrics[f"{rung}/muonc_tld_paloma_macro_loss"] = c
        metrics[f"{rung}/lawball_minus_muonc_tld"] = d
        metrics[f"{rung}/lawball_minus_muonc_tld/outside_band"] = float(abs(d) > NOISE_BAND) * (1.0 if d > 0 else -1.0)
        metrics[f"{rung}/lawball_minus_muonc_tld/compute_multiplier"] = compute_multiplier(b, c)
        metrics[f"{rung}/prereg_holds"] = float(LBT_PREREG_LOW <= d <= LBT_PREREG_HIGH)
        metrics[f"{rung}/refuted"] = float(d >= LBT_REFUTE or d <= -LBT_REFUTE)
        opt = ball.get("optimizer") or {}
        metrics[f"{rung}/lawball_cap_in_U"] = opt.get("law_ball_kappa")
        metrics[f"{rung}/lawball_kappa_star_in_U"] = opt.get("law_ball_kappa_star")
        metrics[f"{rung}/lawball_step_time_s"] = ball.get("step_time_s")
        metrics[f"{rung}/muonc_tld_step_time_s"] = control.get("step_time_s")
        report[f"{rung}/lawball"] = {k: ball.get(k) for k in keys}
        report[f"{rung}/control"] = {k: control.get(k) for k in keys}
        for name, row in (("lawball", ball), ("muonc_tld", control)):
            series = row.get("hidden_series") or {}
            for key, value in (series.get("final") or {}).items():
                if key.count("/") == 1:
                    state[f"{rung}/{name}/{key}_final"] = value
            for frac, mark in (series.get("marks") or {}).items():
                for key in ("lawball/occupancy_mean", "lawball/frac_slices_on_cap", "hidden/norm_total"):
                    if key in mark:
                        state[f"{rung}/{name}/{key}_at_{frac}"] = mark[key]
            state[f"{rung}/{name}/tokens_per_second"] = row.get("tokens_per_second")
            state[f"{rung}/{name}/validation_loss"] = row.get("paloma_macro_loss")
        # Cross-commit: the ladder's earlier runs of MuonC + anneals (lmca) and tl-d (ltd) at this rung, seed 1.
        for ref, label in (("lmca_muonc_tld", LBT_CONTROL), ("ltd_tld", "tld")):
            try:
                other = read_json(f"{LBX_MAIN_INDEX}/{rung}-{label}-s1.json")
            except Exception as exc:  # noqa: BLE001
                print(f"cross-commit reference {rung}-{label} unreadable: {exc!r}", flush=True)
                other = None
            if not (other and other.get("num_steps") == other.get("rung_steps") and other.get("paloma_macro_loss")):
                print(f"cross-commit reference {rung}-{label} not finished; not reported", flush=True)
                continue
            o = other["paloma_macro_loss"]
            metrics[f"{rung}/xcommit/{ref}_paloma_macro_loss"] = o
            metrics[f"{rung}/xcommit/lawball_minus_{ref}"] = b - o
            metrics[f"{rung}/xcommit/lawball_minus_{ref}/compute_multiplier"] = compute_multiplier(b, o)
            if ref == "lmca_muonc_tld":
                metrics[f"{rung}/xcommit/control_minus_lmca"] = c - o
            report[f"{rung}/xcommit/{ref}"] = {k: other.get(k) for k in keys}
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    # The cap check on the final checkpoints (each arm's store from its index entry).
    void = []
    specs = []
    for rung in LBX_RUNGS:
        for label, suffix in (("lawball", ""), (LBT_CONTROL, ":control")):
            row = rows.get((rung, label))
            if row and row.get("store_dir"):
                specs.append(f"{row.get('loop_run_id')}:{rung}:{LBX_LAWBALL_MULT!r}:{row['store_dir']}{suffix}")
            elif row:
                missing.append(f"{rung}-{label} store_dir")
    caps = lbx_caps(specs, float(os.environ.get("LBX_CAP_WAIT_H", "2"))) if specs else {"metrics": {}, "state": {}}
    cm = caps.get("metrics", {})
    for rung in LBX_RUNGS:
        ball, control = rows.get((rung, "lawball")), rows.get((rung, LBT_CONTROL))
        if ball:
            rid = ball.get("loop_run_id")
            muon, capped = cm.get(f"{rid}_muon_leaves"), cm.get(f"{rid}_capped_leaves")
            low = cm.get(f"{rid}_lowest_family_max_ratio")
            metrics[f"{rung}/cap/muon_leaves"] = muon
            metrics[f"{rung}/cap/capped_leaves"] = capped
            metrics[f"{rung}/cap/lowest_family_max_ratio"] = low
            metrics[f"{rung}/cap/is_final"] = cm.get(f"{rid}_is_final")
            ok = bool(muon) and muon == capped and low is not None and low >= LBX_CAP_PASS and cm.get(f"{rid}_is_final")
            metrics[f"{rung}/cap/pass"] = float(ok)
            if not ok:
                void.append(rung)
        if control:
            rid = control.get("loop_run_id")
            metrics[f"{rung}/cap/control_capped_leaves"] = cm.get(f"{rid}_capped_leaves")
            if cm.get(f"{rid}_capped_leaves") not in (0, 0.0):
                void.append(f"{rung} (control reads as capped: the reader cannot tell a ball from no ball)")
    for key, value in (caps.get("state") or {}).items():
        state[f"cap/{key}"] = value
    for rung in void:
        r = rung.split(" ")[0]
        for key in [k for k in metrics if k.startswith(f"{r}/lawball_minus") or k.startswith(f"{r}/xcommit/lawball")]:
            metrics[f"void/{key}"] = metrics.pop(key)
    diffs = [metrics[f"{r}/lawball_minus_muonc_tld"] for r in LBX_RUNGS if f"{r}/lawball_minus_muonc_tld" in metrics]
    if diffs:
        metrics["validation_loss_diff_vs_control"] = max(diffs)
        metrics["prereg_holds_both"] = float(len(diffs) == 2 and all(LBT_PREREG_LOW <= d <= LBT_PREREG_HIGH for d in diffs))
    if ("d1280", "lawball") in rows:
        metrics["validation_loss"] = rows[("d1280", "lawball")]["paloma_macro_loss"]
    report["void"] = void
    report["missing"] = missing
    (out / "lbx_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": "", "report": "lbx_report.json",
              "kind": "read-only (index entries and checkpoints; no training, so no W&B run)"}  # fmt: skip
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    print(json.dumps(metrics, indent=1, sort_keys=True, default=str))
    if missing or void:
        sys.exit(f"lbx: missing {missing}; void {void}")


LNA_RUNGS = ("d512", "d768", "d1024", "d1280")
LNA_VARIANT = "nonsi-tld"
LNA_PREREG_HIGH, LNA_REFUTE = 0.005, 0.006  # pre-registered: d1024/d1280 <= +0.005; refuted if >= +0.006
# r1624: the d512 same-commit control this node's own d512 control arm must reproduce (expected, tolerance 0.004).
LNA_D512_CONTROL = 2.8568575382232666


def _wait_for_urls(urls: list[str], wait_h: float) -> dict:
    """Poll each index entry (any index) until it exists, up to ``wait_h`` hours; returns those found."""
    import time

    from experiments.belay_loop.speedrun_arm import read_json

    deadline = time.time() + wait_h * 3600
    found = {}
    while True:
        for url in urls:
            if url in found:
                continue
            try:
                row = read_json(url)
            except Exception as exc:  # noqa: BLE001
                print(f"{url} unreadable now: {exc!r}", flush=True)
                row = None
            if row and row.get("num_steps") == row.get("rung_steps") and row.get("paloma_macro_loss") is not None:
                found[url] = row
        missing = [u for u in urls if u not in found]
        if not missing or time.time() > deadline:
            return found
        print(f"waiting for {missing}", flush=True)
        time.sleep(300)


def main_lna() -> None:
    """``<rung>/nonsi_tld_minus_muonc_tld`` (predictions lnap1-3) = nonsi + tl-d's head s^2 and late matrix anneal
    minus the same-commit MuonC + tl-d control (lbt's index at d512/d768, lbx's at d1024/d1280), seed 1, each rung,
    with the 0.005 band, the pre-registered reading and the compute multiplier. Also: the schedule's gain on nonsi
    (nonsi + tl-d minus the ladder's unscheduled nonsi) beside MuonC's (MuonC + tl-d minus default MuonC), both
    cross-commit from the ladder's main index; the per-family final/initial radius of nonsi + tl-d against the
    control's; and this node's d512 control repeat against r1624."""
    from experiments.belay_loop.speedrun_arm import LNA_CONTROL_INDEX, LNA_CONTROL_LABEL, read_json

    wait_h = float(os.environ.get("LAD_WAIT_H", "30"))
    mine = {r: f"{LAD_INDEX}/{r}-{LNA_VARIANT}-s1.json" for r in LNA_RUNGS}
    ctrl = {r: f"{LNA_CONTROL_INDEX[r]}/{r}-{LNA_CONTROL_LABEL}-s1.json" for r in LNA_RUNGS}
    repeat = f"{LAD_INDEX}/d512-{LNA_CONTROL_LABEL}-s1.json"
    found = _wait_for_urls([*mine.values(), *ctrl.values(), repeat], wait_h)
    metrics, state, report, missing = {}, {}, {}, []
    keys = ("paloma_macro_loss", "hardware", "layout", "tracking_url", "loop_run_id", "step_time_s", "source_commit",
            "store_dir", "resumed", "num_steps")  # fmt: skip
    for rung in LNA_RUNGS:
        cand, control = found.get(mine[rung]), found.get(ctrl[rung])
        if cand is None or control is None:
            missing += [u for u in (mine[rung], ctrl[rung]) if u not in found]
            continue
        a, c = cand["paloma_macro_loss"], control["paloma_macro_loss"]
        d = a - c
        metrics[f"{rung}/nonsi_tld_paloma_macro_loss"] = a
        metrics[f"{rung}/muonc_tld_paloma_macro_loss"] = c
        metrics[f"{rung}/nonsi_tld_minus_muonc_tld"] = d
        metrics[f"{rung}/nonsi_tld_minus_muonc_tld/outside_band"] = float(abs(d) > NOISE_BAND) * (1.0 if d > 0 else -1.0)
        metrics[f"{rung}/nonsi_tld_minus_muonc_tld/compute_multiplier"] = compute_multiplier(a, c)
        metrics[f"{rung}/prereg_holds"] = float(d <= LNA_PREREG_HIGH)
        metrics[f"{rung}/refuted"] = float(d >= LNA_REFUTE)
        metrics[f"{rung}/lead_needs_fresh_seeds"] = float(d <= -LNA_REFUTE)
        metrics[f"{rung}/nonsi_tld_step_time_s"] = cand.get("step_time_s")
        metrics[f"{rung}/muonc_tld_step_time_s"] = control.get("step_time_s")
        report[f"{rung}/nonsi_tld"] = {k: cand.get(k) for k in keys}
        report[f"{rung}/control"] = {k: control.get(k) for k in keys}
        ra, rc = cand.get("family_radius_ratio") or {}, control.get("family_radius_ratio") or {}
        for fam in sorted(set(ra) | set(rc)):
            if fam in ra:
                state[f"{rung}/nonsi_tld/radius_ratio/{fam}"] = ra[fam]
            if fam in rc:
                state[f"{rung}/muonc_tld/radius_ratio/{fam}"] = rc[fam]
            if fam in ra and fam in rc and rc[fam]:
                state[f"{rung}/radius_ratio_nonsi_tld_over_muonc_tld/{fam}"] = ra[fam] / rc[fam]
        for name, row in (("nonsi_tld", cand), ("muonc_tld", control)):
            state[f"{rung}/{name}/tokens_per_second"] = row.get("tokens_per_second")
            state[f"{rung}/{name}/validation_loss"] = row.get("paloma_macro_loss")
            final = (row.get("hidden_series") or {}).get("final") or {}
            if "hidden/norm_total" in final:
                state[f"{rung}/{name}/hidden_norm_total_final"] = final["hidden/norm_total"]
        # Cross-commit (the person's git check: commit drift 0.002-0.004 is noise): the schedule's gain on nonsi
        # beside MuonC's, and nonsi + tl-d against tl-d.
        refs = {}
        for ref, label in (("nonsi", "nonsi"), ("tld", "tld"), ("lmca_muonc_tld", LNA_CONTROL_LABEL),
                           ("muonc", "muonc-m1-w0.1-a0.05")):  # fmt: skip
            try:
                other = read_json(f"{LBX_MAIN_INDEX}/{rung}-{label}-s1.json")
            except Exception as exc:  # noqa: BLE001
                print(f"cross-commit reference {rung}-{label} unreadable: {exc!r}", flush=True)
                other = None
            if other and other.get("num_steps") == other.get("rung_steps") and other.get("paloma_macro_loss"):
                refs[ref] = other["paloma_macro_loss"]
                metrics[f"{rung}/xcommit/{ref}_paloma_macro_loss"] = refs[ref]
                report[f"{rung}/xcommit/{ref}"] = {k: other.get(k) for k in keys}
            else:
                print(f"cross-commit reference {rung}-{label} not finished; not reported", flush=True)
        if "nonsi" in refs:
            metrics[f"{rung}/xcommit/schedule_gain_on_nonsi"] = a - refs["nonsi"]
        if "muonc" in refs:
            metrics[f"{rung}/xcommit/schedule_gain_on_muonc"] = c - refs["muonc"]
        if "tld" in refs:
            metrics[f"{rung}/xcommit/nonsi_tld_minus_tld"] = a - refs["tld"]
        if "lmca_muonc_tld" in refs:
            metrics[f"{rung}/xcommit/control_minus_lmca"] = c - refs["lmca_muonc_tld"]
    if repeat in found:
        metrics["d512/control_repeat_paloma_macro_loss"] = found[repeat]["paloma_macro_loss"]
        metrics["d512/control_repeat_minus_r1624"] = found[repeat]["paloma_macro_loss"] - LNA_D512_CONTROL
        report["d512/control_repeat"] = {k: found[repeat].get(k) for k in keys}
    else:
        missing.append(repeat)
    wide = [metrics[f"{r}/nonsi_tld_minus_muonc_tld"] for r in ("d1024", "d1280") if f"{r}/nonsi_tld_minus_muonc_tld" in metrics]
    if len(wide) == 2:
        metrics["prereg_holds_d1024_d1280"] = float(all(d <= LNA_PREREG_HIGH for d in wide))
        metrics["refuted_at_width"] = float(any(d >= LNA_REFUTE for d in wide))
    if "d1280/nonsi_tld_paloma_macro_loss" in metrics:
        metrics["validation_loss"] = metrics["d1280/nonsi_tld_paloma_macro_loss"]
    report["missing"] = missing
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "lna_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": "", "report": "lna_report.json",
              "kind": "read-only (index entries; no training, so no W&B run)"}  # fmt: skip
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    print(json.dumps(metrics, indent=1, sort_keys=True, default=str))
    if missing:
        sys.exit(f"lna: missing {missing}")


# ---------------------------------------------------------------- node bsn (the person's speedrun test, L113)

BSN_SEEDS_A = (0, 1, 2, 3, 4, 5)  # Stage A, equal data, GB200 (one hardware type for every arm of a seed)
BSN_SEEDS_B = (0, 1, 2)  # Stage B, equal time, one 8xH100 node per seed
# bs2's same-seed GB200 MuonH controls (r0767-r0772, commit 5258c5425): this node's control arms must reproduce them.
BSN_BS2_CONTROL = {0: 3.0460667610168457, 1: 3.0406413078308105, 2: 3.0457425117492676, 3: 3.040236473083496,
                   4: 3.0413382053375244, 5: 3.044593572616577}  # fmt: skip
BSN_BS2_NONSI = {0: 3.038231372833252, 1: 3.031423568725586, 2: 3.037456512451172, 3: 3.0361552238464355,
                 4: 3.0305275917053223, 5: 3.0319814682006836}  # fmt: skip
BSN_PREREG = {"nonsi_tld_minus_control_equal_data": -0.010, "schedule_gain_on_nonsi": -0.004,
              "schedule_gain_muonc_minus_nonsi": 0.0}  # fmt: skip


def _paired_full(a: dict, b: dict) -> dict:
    """``paired`` plus the one-sided 95% lower bound and the reading against the 0.005 band."""
    out = paired(a, b)
    if out.get("sd") is not None:
        half = out["upper95"] - out["mean"]
        out["lower95"] = out["mean"] - half
        out["beyond_band_better"] = float(out["upper95"] < -NOISE_BAND)  # the whole one-sided interval below -0.005
        out["beyond_zero_better"] = float(out["upper95"] < 0)
        out["beyond_zero_worse"] = float(out["lower95"] > 0)
    return out


def _put(metrics: dict, name: str, stats: dict) -> None:
    for k in ("mean", "sd", "upper95", "lower95", "n", "beyond_band_better", "beyond_zero_better", "beyond_zero_worse"):
        if stats.get(k) is not None:
            metrics[name if k == "mean" else f"{name}/{k}"] = stats[k]
    for seed, d in zip(stats.get("seeds", []), stats.get("diffs", []), strict=True):
        metrics[f"{name}/s{seed}"] = d


def _contrasts(loss: dict, prefix: str, metrics: dict, report: dict) -> None:
    """Every contrast the node asks for, from ``loss[arm][seed]``."""
    ctrl = loss.get("control", {})
    for arm in ("nonsi-tld", "nonsi", "muonc-tld", "muonc"):
        stats = _paired_full(loss.get(arm, {}), ctrl)
        _put(metrics, f"{prefix}{arm.replace('-', '_')}_minus_control", stats)
        report[f"{prefix}{arm}_minus_control"] = stats
    gain_n = {s: loss["nonsi-tld"][s] - loss["nonsi"][s] for s in set(loss.get("nonsi-tld", {})) & set(loss.get("nonsi", {}))}
    gain_c = {s: loss["muonc-tld"][s] - loss["muonc"][s] for s in set(loss.get("muonc-tld", {})) & set(loss.get("muonc", {}))}
    for name, a, b in (("schedule_gain_on_nonsi", loss.get("nonsi-tld", {}), loss.get("nonsi", {})),
                       ("schedule_gain_on_muonc", loss.get("muonc-tld", {}), loss.get("muonc", {})),
                       ("schedule_gain_muonc_minus_nonsi", gain_c, gain_n),
                       ("nonsi_tld_minus_muonc_tld", loss.get("nonsi-tld", {}), loss.get("muonc-tld", {})),
                       ("nonsi_minus_muonc", loss.get("nonsi", {}), loss.get("muonc", {}))):  # fmt: skip
        stats = _paired_full(a, b)
        _put(metrics, f"{prefix}{name}", stats)
        report[f"{prefix}{name}"] = stats
    for arm, by_seed in loss.items():
        if by_seed:
            metrics[f"{prefix}{arm.replace('-', '_')}/paloma_macro_loss_mean"] = statistics.fmean(by_seed.values())


def main_bsn() -> None:
    """Node bsn. Stage A (equal data, the speedrun's 3030 steps, GB200, seeds 0-5): the five arms' ``ladder`` index
    entries ``d512-<label>-s<seed>-n3030``. Stage B (equal time, one 8xH100 node per seed, seeds 0-2): ``bsn_eqtime``'s
    entries ``bsn-eqtime-s<seed>``, whose equal-data half is also an H100 replicate of Stage A. Reports, per seed and
    as means with one-sided 95% t intervals against the 0.005 band: each arm minus the recipe's MuonH control,
    nonsi+schedule minus nonsi, MuonC+schedule minus MuonC, and the difference of those gains; step times; per-family
    final radii; the control's reproduction of bs2. The pre-registered metrics (bsnp1-3) are Stage A's six-seed means."""
    from experiments.belay_loop.speedrun_arm import BASELINE_STEPS, BSN_ARMS, bsn_label, read_json

    wait_h = float(os.environ.get("LAD_WAIT_H", "4"))
    labels = {arm: bsn_label(arm, BASELINE_STEPS)[0] for arm in BSN_ARMS}
    urls_a = {(arm, s): f"{LAD_INDEX}/d512-{labels[arm]}-s{s}-n{BASELINE_STEPS}.json" for arm in BSN_ARMS for s in BSN_SEEDS_A}
    urls_b = {s: f"{LAD_INDEX}/bsn-eqtime-s{s}.json" for s in BSN_SEEDS_B}
    import time

    deadline = time.time() + wait_h * 3600
    found: dict = {}
    while True:
        for url in [*urls_a.values(), *urls_b.values()]:
            if url in found:
                continue
            try:
                row = read_json(url)
            except Exception as exc:  # noqa: BLE001
                print(f"{url} unreadable now: {exc!r}", flush=True)
                row = None
            if row:
                found[url] = row
        missing = [u for u in [*urls_a.values(), *urls_b.values()] if u not in found]
        if not missing or time.time() > deadline:
            break
        print(f"waiting for {len(missing)} entries: {missing}", flush=True)
        time.sleep(300)
    metrics, state, report = {}, {}, {"missing": missing, "labels": labels}
    keys = ("paloma_macro_loss", "hardware", "layout", "tracking_url", "loop_run_id", "step_time_s", "source_commit",
            "resumed", "num_steps", "early_train_loss")  # fmt: skip
    # Stage A
    loss_a, step_a, rows_a = {}, {}, {}
    for (arm, s), url in urls_a.items():
        row = found.get(url)
        if not row or row.get("num_steps") != BASELINE_STEPS or row.get("paloma_macro_loss") is None:
            continue
        loss_a.setdefault(arm, {})[s] = row["paloma_macro_loss"]
        step_a.setdefault(arm, {})[s] = row["step_time_s"]
        rows_a[(arm, s)] = row
        report[f"A/{arm}/s{s}"] = {k: row.get(k) for k in keys}
        metrics[f"A/{arm.replace('-', '_')}/s{s}/paloma_macro_loss"] = row["paloma_macro_loss"]
    hw = {row.get("hardware") for row in rows_a.values()}
    report["A/hardware"] = sorted(str(h) for h in hw)
    for s in BSN_SEEDS_A:
        kinds = {rows_a[(a, s)].get("hardware") for a in BSN_ARMS if (a, s) in rows_a}
        metrics[f"A/s{s}/one_hardware_type"] = float(len(kinds) == 1)
    _contrasts(loss_a, "A/", metrics, report)
    for arm, by_seed in step_a.items():
        metrics[f"A/{arm.replace('-', '_')}/step_time_s_mean"] = statistics.fmean(by_seed.values())
        ctrl = step_a.get("control", {})
        common = sorted(set(by_seed) & set(ctrl))
        if arm != "control" and common:
            metrics[f"A/{arm.replace('-', '_')}/step_time_change_mean"] = statistics.fmean(
                by_seed[s] / ctrl[s] - 1 for s in common)
    # the control's reproduction of bs2 (same seed, GB200), and plain nonsi's
    for s, v in loss_a.get("control", {}).items():
        metrics[f"A/control_minus_bs2/s{s}"] = v - BSN_BS2_CONTROL[s]
    for s, v in loss_a.get("nonsi", {}).items():
        metrics[f"A/nonsi_minus_bs2/s{s}"] = v - BSN_BS2_NONSI[s]
    if loss_a.get("control"):
        metrics["A/control_minus_bs2_mean"] = statistics.fmean(
            v - BSN_BS2_CONTROL[s] for s, v in loss_a["control"].items())
    # per-family final/initial radius, mean over Stage A seeds, and the scheduled arm over its unscheduled one
    for arm in BSN_ARMS:
        fams: dict = {}
        for s in BSN_SEEDS_A:
            for fam, r in ((rows_a.get((arm, s)) or {}).get("family_radius_ratio") or {}).items():
                fams.setdefault(fam, []).append(r)
        for fam, rs in fams.items():
            state[f"A/{arm}/radius_ratio/{fam}"] = statistics.fmean(rs)
        if fams:
            state[f"A/{arm}/weight_matrix_norm"] = statistics.median(statistics.fmean(rs) for rs in fams.values())
        tps = [(rows_a.get((arm, s)) or {}).get("tokens_per_second") for s in BSN_SEEDS_A]
        tps = [t for t in tps if t]
        if tps:
            state[f"A/{arm}/tokens_per_second"] = statistics.fmean(tps)
        if loss_a.get(arm):
            state[f"A/{arm}/validation_loss"] = statistics.fmean(loss_a[arm].values())
    for sched, plain in (("nonsi-tld", "nonsi"), ("muonc-tld", "muonc"), ("nonsi-tld", "muonc-tld")):
        for key in [k for k in state if k.startswith(f"A/{sched}/radius_ratio/")]:
            fam = key.removeprefix(f"A/{sched}/radius_ratio/")
            other = state.get(f"A/{plain}/radius_ratio/{fam}")
            if other:
                state[f"A/radius_ratio_{sched}_over_{plain}/{fam}"] = state[key] / other
    # Stage B
    loss_d, loss_t = {}, {}
    for s, url in urls_b.items():
        entry = found.get(url)
        if not entry:
            continue
        report[f"B/s{s}"] = {"order": entry.get("order"), "equal_time_steps": entry.get("equal_time_steps"),
                             "loop_run_id": entry.get("loop_run_id")}  # fmt: skip
        for arm in BSN_ARMS:
            d, t = (entry.get("equal_data") or {}).get(arm), (entry.get("equal_time") or {}).get(arm)
            if d:
                loss_d.setdefault(arm, {})[s] = d["paloma_macro_loss"]
                metrics[f"B/{arm.replace('-', '_')}/s{s}/step_time_s"] = d["step_time_s"]
            if t:
                loss_t.setdefault(arm, {})[s] = t["paloma_macro_loss"]
                n = (entry.get("equal_time_steps") or {}).get(arm)
                metrics[f"B/{arm.replace('-', '_')}/s{s}/equal_time_steps"] = n
                metrics[f"B/{arm.replace('-', '_')}/s{s}/equal_time_train_time_s"] = n * t["step_time_s"] if n else None
                metrics[f"B/{arm.replace('-', '_')}/s{s}/equal_time_paloma_macro_loss"] = t["paloma_macro_loss"]
                report[f"B/{arm}/s{s}"] = {k: t.get(k) for k in ("paloma_macro_loss", "num_steps", "step_time_s",
                                                                  "tracking_url", "train_wall_s")}  # fmt: skip
    _contrasts(loss_t, "B_equal_time/", metrics, report)
    _contrasts(loss_d, "B_h100_equal_data/", metrics, report)
    # the predictions (bsnp1-3): Stage A's six-seed means
    for name, src in (("nonsi_tld_minus_control_equal_data", "A/nonsi_tld_minus_control"),
                      ("schedule_gain_on_nonsi", "A/schedule_gain_on_nonsi"),
                      ("schedule_gain_muonc_minus_nonsi", "A/schedule_gain_muonc_minus_nonsi")):  # fmt: skip
        if src in metrics:
            metrics[name] = metrics[src]
            metrics[f"{name}/n_seeds"] = metrics.get(f"{src}/n")
            metrics[f"{name}/prereg_holds"] = float(metrics[src] <= BSN_PREREG[name])
    for name, src in (("nonsi_tld_minus_control_equal_time", "B_equal_time/nonsi_tld_minus_control"),
                      ("schedule_gain_on_nonsi_equal_time", "B_equal_time/schedule_gain_on_nonsi"),
                      ("schedule_gain_on_muonc", "A/schedule_gain_on_muonc")):  # fmt: skip
        if src in metrics:
            metrics[name] = metrics[src]
    if "A/nonsi_tld/paloma_macro_loss_mean" in metrics:
        metrics["validation_loss"] = metrics["A/nonsi_tld/paloma_macro_loss_mean"]
    report["control_is"] = "the recipe's MuonH (flags off), not MuonW"
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "bsn_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": "", "report": "bsn_report.json",
              "kind": "read-only (index entries; no training, so no W&B run)",
              "note": "control = the recipe's MuonH (flags off), not MuonW"}  # fmt: skip
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    print(json.dumps(metrics, indent=1, sort_keys=True, default=str))
    if missing:
        sys.exit(f"bsn: missing {missing}")


# ---------------------------------------------------------------- node bmt (t0066: is MuonC + schedule under-tuned?)

BMT_REF_INDEX = os.environ.get("BMT_REF_INDEX", "s3://marin-us-east-04a/kaiyuew/research-loop/index-bsn")
SQ2 = math.sqrt(2.0)
# (matrix lambda, matrix LR mult). The centre (0.1, 1) is bsn's arm (index-bsn), reused.
BMT_CENTRE = (0.1, 1.0)
BMT_CORE = ((0.05, 1.0), (0.2, 1.0), (0.1, 1.0 / SQ2), (0.1, SQ2))
# The interior rule's outward step for each core cell (plan: lambda 0.025 / 0.4, LR x0.5 / x2), launched ahead.
BMT_EXT = {(0.05, 1.0): (0.025, 1.0), (0.2, 1.0): (0.4, 1.0), (0.1, 1.0 / SQ2): (0.1, 0.5), (0.1, SQ2): (0.1, 2.0)}
BMT_SELECT_SEEDS = (0, 1, 2)
BMT_ALL_SEEDS = (0, 1, 2, 3, 4, 5)
BMT_LEAD = -0.003  # the decision rule's lead threshold
BMT_NEAR_OPTIMAL = -0.0015  # refuted (bar near-optimal) if no cell beats the centre by more than this on 3 seeds


def bmt_cell_name(cell: tuple[float, float]) -> str:
    return f"lam{cell[0]:g}_lr{cell[1]:.3g}"


def main_bmt() -> None:
    """Node bmt (t0066). MuonC + tl-d's schedule on the d512 speedrun (3030 steps, GB200) at lambda 0.05 / 0.2 (LR x1)
    and LR x0.71 / x1.41 (lambda 0.1), seeds 0-2 for selection; the centre and nonsi + schedule are bsn's entries.
    Selection, as fixed in the plan: the best of the centre and the four core cells by 3-seed mean; if that is not the
    centre (so at an edge of its axis), the outward step on that axis (lambda 0.025 / 0.4, LR x0.5 / x2) joins, and the
    better of the two is chosen. Then nonsi + schedule minus the chosen cell on seeds 0-5, paired, one-sided 95% bound.
    Seeds 3-5 of non-chosen cells (launched ahead) are reported but never enter the selection."""
    from experiments.belay_loop.speedrun_arm import BASELINE_STEPS, LMCA_VARIANTS, bsn_label, ladder_label, read_json

    assert "muonc-tld" in LMCA_VARIANTS
    wait_h = float(os.environ.get("LAD_WAIT_H", "1"))
    n = BASELINE_STEPS

    def url_cell(cell, s):
        if cell == BMT_CENTRE:
            return f"{BMT_REF_INDEX}/d512-{bsn_label('muonc-tld', n)[0]}-s{s}-n{n}.json"
        label = ladder_label("muonc-tld", cell[1], cell[0], 0.05, n)[0]
        return f"{LAD_INDEX}/d512-{label}-s{s}-n{n}.json"

    url_nonsi = {s: f"{BMT_REF_INDEX}/d512-{bsn_label('nonsi-tld', n)[0]}-s{s}-n{n}.json" for s in BMT_ALL_SEEDS}
    cells = [BMT_CENTRE, *BMT_CORE, *BMT_EXT.values()]
    urls = {(c, s): url_cell(c, s) for c in cells for s in BMT_ALL_SEEDS}
    import time

    def fetch(url):
        try:
            row = read_json(url)
        except Exception as exc:  # noqa: BLE001
            print(f"{url} unreadable now: {exc!r}", flush=True)
            return None
        if row and row.get("num_steps") == n and row.get("paloma_macro_loss") is not None:
            return row
        return None

    deadline = time.time() + wait_h * 3600
    found: dict = {}
    while True:
        for url in [*urls.values(), *url_nonsi.values()]:
            if url not in found:
                row = fetch(url)
                if row:
                    found[url] = row
        missing = [u for u in [*urls.values(), *url_nonsi.values()] if u not in found]
        if not missing or time.time() > deadline:
            break
        print(f"waiting for {len(missing)} entries", flush=True)
        time.sleep(300)
    metrics, state, report = {}, {}, {"missing": missing}
    loss: dict = {}
    for (c, s), url in urls.items():
        row = found.get(url)
        if row:
            loss.setdefault(c, {})[s] = row["paloma_macro_loss"]
            name = bmt_cell_name(c)
            metrics[f"cell/{name}/s{s}"] = row["paloma_macro_loss"]
            report[f"{name}/s{s}"] = {k: row.get(k) for k in ("paloma_macro_loss", "hardware", "tracking_url",
                                                               "loop_run_id", "step_time_s", "label", "resumed")}
    nonsi = {s: found[u]["paloma_macro_loss"] for s, u in url_nonsi.items() if u in found}
    for s, v in nonsi.items():
        metrics[f"nonsi_tld/s{s}"] = v

    def mean3(c):
        by = loss.get(c, {})
        if all(s in by for s in BMT_SELECT_SEEDS):
            return statistics.fmean(by[s] for s in BMT_SELECT_SEEDS)
        return None

    for c in cells:
        m = mean3(c)
        name = bmt_cell_name(c)
        if m is not None:
            metrics[f"cell/{name}/mean_s0_2"] = m
        by = loss.get(c, {})
        if all(s in by for s in BMT_ALL_SEEDS):
            metrics[f"cell/{name}/mean_s0_5"] = statistics.fmean(by.values())
        # internal state, mean over the seeds that finished: per-family final/initial radius, throughput
        rows = [found[urls[(c, s)]] for s in BMT_ALL_SEEDS if urls[(c, s)] in found]
        fams: dict = {}
        for row in rows:
            for fam, r in (row.get("family_radius_ratio") or {}).items():
                fams.setdefault(fam, []).append(r)
        for fam, rs in fams.items():
            state[f"{name}/radius_ratio/{fam}"] = statistics.fmean(rs)
        if fams:
            state[f"{name}/weight_matrix_norm"] = statistics.median(statistics.fmean(rs) for rs in fams.values())
        tps = [row.get("tokens_per_second") for row in rows if row.get("tokens_per_second")]
        if tps:
            state[f"{name}/tokens_per_second"] = statistics.fmean(tps)
        if rows:
            state[f"{name}/validation_loss"] = statistics.fmean(r["paloma_macro_loss"] for r in rows)
    fail = []
    core_means = {c: mean3(c) for c in (BMT_CENTRE, *BMT_CORE)}
    if any(v is None for v in core_means.values()):
        fail.append(f"selection cells without seeds 0-2: {[bmt_cell_name(c) for c, v in core_means.items() if v is None]}")
    else:
        best0 = min(core_means, key=core_means.get)
        chosen, ext_used = best0, None
        if best0 != BMT_CENTRE:
            ext = BMT_EXT[best0]
            ext_mean = mean3(ext)
            if ext_mean is None:
                fail.append(f"interior step {bmt_cell_name(ext)} lacks seeds 0-2")
            else:
                ext_used = ext
                if ext_mean < core_means[best0]:
                    chosen = ext
        report["best_core_cell"] = bmt_cell_name(best0)
        report["interior_step"] = bmt_cell_name(ext_used) if ext_used else None
        report["chosen_cell"] = bmt_cell_name(chosen)
        metrics["chosen_lambda"], metrics["chosen_lr_mult"] = chosen
        metrics["chosen_is_centre"] = float(chosen == BMT_CENTRE)
        # still at an edge after the interior step (the chosen cell is the outermost one tried on its axis)
        metrics["chosen_at_outer_edge"] = float(chosen in BMT_EXT.values())
        centre3 = core_means[BMT_CENTRE]
        metrics["best_cell_minus_centre_3seed"] = mean3(chosen) - centre3
        metrics["best_core_minus_centre_3seed"] = core_means[best0] - centre3
        for c in cells:
            if mean3(c) is not None:
                metrics[f"cell/{bmt_cell_name(c)}/minus_centre_s0_2"] = mean3(c) - centre3
        all9 = {c: mean3(c) for c in cells if mean3(c) is not None}
        report["best_of_all_cells_unrestricted"] = bmt_cell_name(min(all9, key=all9.get))
        metrics["refuted_bar_near_optimal"] = float(
            all(v - centre3 > BMT_NEAR_OPTIMAL for c, v in all9.items() if c != BMT_CENTRE))
        chosen_loss = loss.get(chosen, {})
        if not all(s in chosen_loss for s in BMT_ALL_SEEDS) or not all(s in nonsi for s in BMT_ALL_SEEDS):
            fail.append(f"chosen cell {bmt_cell_name(chosen)} or nonsi + schedule lacks some of seeds 0-5")
        stats = paired(nonsi, chosen_loss)
        if stats.get("sd") is not None:
            metrics["nonsi_tld_minus_tuned_muonc_tld_6seed"] = stats["mean"]
            metrics["nonsi_tld_minus_tuned_muonc_tld_6seed/upper95"] = stats["upper95"]
            metrics["nonsi_tld_minus_tuned_muonc_tld_6seed/sd"] = stats["sd"]
            metrics["nonsi_tld_minus_tuned_muonc_tld_6seed/n"] = stats["n"]
            for s, d in zip(stats["seeds"], stats["diffs"], strict=True):
                metrics[f"nonsi_tld_minus_tuned_muonc_tld/s{s}"] = d
            lead, ub = stats["mean"], stats["upper95"]
            verdict = ("speedrun lead over tuned MuonC + schedule" if lead <= BMT_LEAD and ub < 0
                       else "small, unconfirmed lead" if lead < 0 else "tuning artifact: lead not claimed")
            report["verdict"] = verdict
            metrics["verdict_confirmed_lead"] = float(lead <= BMT_LEAD and ub < 0)
            metrics["verdict_small_lead"] = float(not (lead <= BMT_LEAD and ub < 0) and lead < 0)
            metrics["verdict_artifact"] = float(lead >= 0)
        centre_stats = paired(nonsi, loss.get(BMT_CENTRE, {}))
        if centre_stats.get("sd") is not None:
            metrics["nonsi_tld_minus_centre_6seed"] = centre_stats["mean"]
            metrics["nonsi_tld_minus_centre_6seed/upper95"] = centre_stats["upper95"]
        # every cell with all six seeds against nonsi + schedule (seeds 3-5 of non-chosen cells: report only)
        for c in cells:
            st = paired(nonsi, loss.get(c, {}))
            if st.get("n") == len(BMT_ALL_SEEDS) and st.get("sd") is not None:
                metrics[f"cell/{bmt_cell_name(c)}/nonsi_tld_minus_cell_6seed"] = st["mean"]
                metrics[f"cell/{bmt_cell_name(c)}/nonsi_tld_minus_cell_6seed/upper95"] = st["upper95"]
        metrics["validation_loss"] = statistics.fmean(chosen_loss.values()) if chosen_loss else None
    hw = sorted({str(found[u].get("hardware")) for u in found})
    report["hardware"] = hw
    metrics["one_hardware_type"] = float(len(hw) == 1)
    report["fail"] = fail
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "bmt_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": {k: v for k, v in metrics.items() if v is not None}, "state": state, "cost": 0.0,
              "tracking_url": "", "report": "bmt_report.json",
              "kind": "read-only (index entries; no training, so no W&B run)"}  # fmt: skip
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    print(json.dumps(result["metrics"], indent=1, sort_keys=True, default=str))
    if fail:
        sys.exit(f"bmt: {fail}")


# ---------------------------------------------------------------- node bm8 (bmt's interior check: lambda 0.8)

BM8_BMT_INDEX = os.environ.get("BM8_BMT_INDEX", "s3://marin-us-east-04a/kaiyuew/research-loop/index-bmt")
BM8_CELL = (0.8, 1.0)
BM8_LAMBDA_AXIS = (0.025, 0.05, 0.1, 0.2, 0.4, 0.8)  # matrix lambda at LR x1, for the reported curve


def main_bm8() -> None:
    """Node bm8. MuonC + tl-d's schedule on the d512 speedrun at matrix lambda 0.8 (LR x1, seeds 0-5, this node's
    index LAD_INDEX), read with all of bmt's cells (index-bmt; centre and nonsi + schedule from index-bsn) under bmt's
    fixed rule: the chosen cell is the best seed 0-2 mean over bmt's nine cells plus lambda 0.8. Primary score:
    nonsi + schedule minus the chosen cell on seeds 3-5 (paired; seeds 3-5 never select). Also reported: the
    in-sample six-seed pick and nonsi minus it on seeds 0-5, lambda 0.8 minus 0.4 / 0.2 (3-seed and paired 6-seed),
    and the lambda curve at LR x1. If lambda 0.8 is chosen, the bar may still be under-tuned: lambda 1.6 is named as
    the next point (not sent)."""
    from experiments.belay_loop.speedrun_arm import BASELINE_STEPS, LMCA_VARIANTS, bsn_label, ladder_label, read_json

    assert "muonc-tld" in LMCA_VARIANTS
    import time

    wait_h = float(os.environ.get("LAD_WAIT_H", "1"))
    n = BASELINE_STEPS

    def url_cell(cell, s):
        if cell == BMT_CENTRE:
            return f"{BMT_REF_INDEX}/d512-{bsn_label('muonc-tld', n)[0]}-s{s}-n{n}.json"
        label = ladder_label("muonc-tld", cell[1], cell[0], 0.05, n)[0]
        index = LAD_INDEX if cell == BM8_CELL else BM8_BMT_INDEX
        return f"{index}/d512-{label}-s{s}-n{n}.json"

    cells = [BMT_CENTRE, *BMT_CORE, *BMT_EXT.values(), BM8_CELL]
    urls = {(c, s): url_cell(c, s) for c in cells for s in BMT_ALL_SEEDS}
    url_nonsi = {s: f"{BMT_REF_INDEX}/d512-{bsn_label('nonsi-tld', n)[0]}-s{s}-n{n}.json" for s in BMT_ALL_SEEDS}
    every = [*urls.values(), *url_nonsi.values()]

    def fetch(url):
        try:
            row = read_json(url)
        except Exception as exc:  # noqa: BLE001
            print(f"{url} unreadable now: {exc!r}", flush=True)
            return None
        if row and row.get("num_steps") == n and row.get("paloma_macro_loss") is not None:
            return row
        return None

    deadline = time.time() + wait_h * 3600
    found: dict = {}
    while True:
        for url in every:
            if url not in found and (row := fetch(url)):
                found[url] = row
        missing = [u for u in every if u not in found]
        if not missing or time.time() > deadline:
            break
        print(f"waiting for {len(missing)} entries", flush=True)
        time.sleep(300)

    metrics, state, report, fail = {}, {}, {"missing": missing}, []
    loss: dict = {}
    for (c, s), url in urls.items():
        if row := found.get(url):
            loss.setdefault(c, {})[s] = row["paloma_macro_loss"]
            metrics[f"cell/{bmt_cell_name(c)}/s{s}"] = row["paloma_macro_loss"]
            report[f"{bmt_cell_name(c)}/s{s}"] = {k: row.get(k) for k in (
                "paloma_macro_loss", "hardware", "tracking_url", "loop_run_id", "step_time_s", "label", "resumed")}
    nonsi = {s: found[u]["paloma_macro_loss"] for s, u in url_nonsi.items() if u in found}
    for s, v in nonsi.items():
        metrics[f"nonsi_tld/s{s}"] = v

    def mean_over(c, seeds):
        by = loss.get(c, {})
        return statistics.fmean(by[s] for s in seeds) if all(s in by for s in seeds) else None

    m3 = {c: mean_over(c, BMT_SELECT_SEEDS) for c in cells}
    m6 = {c: mean_over(c, BMT_ALL_SEEDS) for c in cells}
    for c in cells:
        name = bmt_cell_name(c)
        if m3[c] is not None:
            metrics[f"cell/{name}/mean_s0_2"] = m3[c]
        if m6[c] is not None:
            metrics[f"cell/{name}/mean_s0_5"] = m6[c]
        rows = [found[urls[(c, s)]] for s in BMT_ALL_SEEDS if urls[(c, s)] in found]
        fams: dict = {}
        for row in rows:
            for fam, r in (row.get("family_radius_ratio") or {}).items():
                fams.setdefault(fam, []).append(r)
        for fam, rs in fams.items():
            state[f"{name}/radius_ratio/{fam}"] = statistics.fmean(rs)
        if fams:
            state[f"{name}/weight_matrix_norm"] = statistics.median(statistics.fmean(rs) for rs in fams.values())
        if tps := [row.get("tokens_per_second") for row in rows if row.get("tokens_per_second")]:
            state[f"{name}/tokens_per_second"] = statistics.fmean(tps)
        if rows:
            state[f"{name}/validation_loss"] = statistics.fmean(r["paloma_macro_loss"] for r in rows)
    report["lambda_curve_lr1_s0_2"] = {f"{lam:g}": m3.get((lam, 1.0)) for lam in BM8_LAMBDA_AXIS}
    report["lambda_curve_lr1_s0_5"] = {f"{lam:g}": m6.get((lam, 1.0)) for lam in BM8_LAMBDA_AXIS}

    # the prediction's metric and its neighbours on the lambda axis
    for other in (0.4, 0.2):
        a, b = m3[BM8_CELL], m3.get((other, 1.0))
        if a is not None and b is not None:
            metrics[f"lambda0.8_minus_lambda{other:g}_3seed"] = a - b
        st = paired(loss.get(BM8_CELL, {}), loss.get((other, 1.0), {}))
        if st.get("sd") is not None:
            metrics[f"lambda0.8_minus_lambda{other:g}_paired"] = st["mean"]
            metrics[f"lambda0.8_minus_lambda{other:g}_paired/sd"] = st["sd"]
            metrics[f"lambda0.8_minus_lambda{other:g}_paired/upper95"] = st["upper95"]
            metrics[f"lambda0.8_minus_lambda{other:g}_paired/n"] = st["n"]
    if m3[BM8_CELL] is None:
        fail.append("lambda 0.8 lacks seeds 0-2")

    lacking = [bmt_cell_name(c) for c in cells if m3[c] is None]
    if lacking:
        fail.append(f"cells without seeds 0-2 (the fixed rule needs all ten): {lacking}")
    else:
        chosen = min(cells, key=m3.get)
        report["chosen_cell"] = bmt_cell_name(chosen)
        metrics["chosen_lambda"], metrics["chosen_lr_mult"] = chosen
        metrics["chosen_is_lambda0.8"] = float(chosen == BM8_CELL)
        metrics["chosen_minus_centre_3seed"] = m3[chosen] - m3[BMT_CENTRE]
        lam_axis = [m3[(lam, 1.0)] for lam in BM8_LAMBDA_AXIS]
        best_lam = BM8_LAMBDA_AXIS[lam_axis.index(min(lam_axis))]
        metrics["best_lambda_lr1_3seed"] = best_lam
        metrics["lambda_optimum_interior"] = float(best_lam != BM8_LAMBDA_AXIS[-1])
        report["next_point"] = ("lambda 1.6 (LR x1), not sent: the bar may still be under-tuned"
                                if chosen == BM8_CELL or best_lam == BM8_LAMBDA_AXIS[-1] else None)
        # primary score: out-of-sample seeds 3-5
        held = (3, 4, 5)
        st = paired({s: nonsi[s] for s in held if s in nonsi}, {s: v for s, v in loss.get(chosen, {}).items() if s in held})
        if st.get("n") != len(held) or st.get("sd") is None:
            fail.append(f"chosen cell {bmt_cell_name(chosen)} or nonsi + schedule lacks some of seeds 3-5")
        else:
            metrics["nonsi_tld_minus_chosen_s3_5"] = st["mean"]
            metrics["nonsi_tld_minus_chosen_s3_5/sd"] = st["sd"]
            metrics["nonsi_tld_minus_chosen_s3_5/upper95"] = st["upper95"]
            for s, d in zip(st["seeds"], st["diffs"], strict=True):
                metrics[f"nonsi_tld_minus_chosen/s{s}"] = d
        st6 = paired(nonsi, loss.get(chosen, {}))
        if st6.get("n") == len(BMT_ALL_SEEDS) and st6.get("sd") is not None:
            metrics["nonsi_tld_minus_chosen_6seed"] = st6["mean"]
            metrics["nonsi_tld_minus_chosen_6seed/upper95"] = st6["upper95"]
        metrics["validation_loss"] = m6[chosen] if m6[chosen] is not None else m3[chosen]
    # in-sample six-seed pick (selection and score on the same seeds: optimistic for the bar)
    six = {c: v for c, v in m6.items() if v is not None}
    if six:
        pick6 = min(six, key=six.get)
        report["in_sample_six_seed_pick"] = bmt_cell_name(pick6)
        metrics["in_sample_pick_lambda"], metrics["in_sample_pick_lr_mult"] = pick6
        st = paired(nonsi, loss.get(pick6, {}))
        if st.get("sd") is not None:
            metrics["nonsi_tld_minus_in_sample_pick_6seed"] = st["mean"]
            metrics["nonsi_tld_minus_in_sample_pick_6seed/upper95"] = st["upper95"]
            metrics["nonsi_tld_minus_in_sample_pick_6seed/n"] = st["n"]
    hw = sorted({str(found[u].get("hardware")) for u in found})
    report["hardware"] = hw
    metrics["one_hardware_type"] = float(len(hw) == 1)
    report["fail"] = fail
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "bm8_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": {k: v for k, v in metrics.items() if v is not None}, "state": state, "cost": 0.0,
              "tracking_url": "", "report": "bm8_report.json",
              "kind": "read-only (index entries; no training, so no W&B run)"}  # fmt: skip
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    print(json.dumps(result["metrics"], indent=1, sort_keys=True, default=str))
    if fail:
        sys.exit(f"bm8: {fail}")


# ---------------------------------------------------------------- node bnt (equal tuning freedom for nonsi + schedule)

BNT_BM8_INDEX = os.environ.get("BNT_BM8_INDEX", "s3://marin-us-east-04a/kaiyuew/research-loop/index-bm8")
BNT_BAND = 0.003  # the decision rule: lead <= -0.003 with bound < 0; tie in [-0.003, +0.003]; loss >= +0.003


def bnt_cell_name(cell: tuple[float, float]) -> str:
    return f"lr{cell[0]:.3g}_rho{cell[1]:g}"


def main_bnt() -> None:
    """Node bnt. nonsi + tl-d's schedule on the d512 speedrun (3030 steps, GB200) at matrix LR x0.71 / x1.41 / x2
    (radius rate x1) and radius rate x0.5 / x2 (LR x1), seeds 0-5 (this node's index LAD_INDEX); the centre (1, 1) is
    bsn's arm. The bar, MuonC + schedule, is chosen by bmt's rule with bm8: the best seed 0-2 mean over bmt's nine
    cells and lambda 0.8. Fixed before any arm finished:
      (1) the candidate's cell is the best seed 0-2 mean over the centre and the plan's five cells;
      (2) primary score: tuned nonsi + schedule minus tuned MuonC + schedule on seeds 3-5 (paired, one-sided 95%);
      (3) also: the in-sample six-seed score with both picks made on all six seeds;
      decision: lead <= -0.003 with bound < 0 is a lead; [-0.003, +0.003] a tie; >= +0.003 a loss; a chosen nonsi cell
      at an edge (LR x0.71 or x2, radius x0.5 or x2) means the candidate may be under-tuned.
    The outward cells sent ahead (LR x0.5 / x2.83, radius x0.25 / x4) never enter (1)-(3); they are reported, with an
    extended pick over all ten nonsi cells scored the same way, as the answer to the edge question."""
    from experiments.belay_loop.speedrun_arm import (BASELINE_STEPS, BNT_CENTRE, BNT_EXT_CELLS, BNT_PLAN_CELLS,
                                                     bnt_label, bsn_label, ladder_label, read_json)  # fmt: skip
    import time

    wait_h = float(os.environ.get("LAD_WAIT_H", "1"))
    n = BASELINE_STEPS
    seeds, select, held = BMT_ALL_SEEDS, BMT_SELECT_SEEDS, (3, 4, 5)

    def url_bar(cell, s):
        if cell == BMT_CENTRE:
            return f"{BMT_REF_INDEX}/d512-{bsn_label('muonc-tld', n)[0]}-s{s}-n{n}.json"
        label = ladder_label("muonc-tld", cell[1], cell[0], 0.05, n)[0]
        index = BNT_BM8_INDEX if cell == BM8_CELL else BM8_BMT_INDEX
        return f"{index}/d512-{label}-s{s}-n{n}.json"

    def url_cand(cell, s):
        index = BMT_REF_INDEX if cell == BNT_CENTRE else LAD_INDEX
        return f"{index}/d512-{bnt_label(cell, n)[0]}-s{s}-n{n}.json"

    bar_cells = [BMT_CENTRE, *BMT_CORE, *BMT_EXT.values(), BM8_CELL]
    plan_cells = [BNT_CENTRE, *BNT_PLAN_CELLS]
    cand_cells = [*plan_cells, *BNT_EXT_CELLS]
    urls = {("bar", c, s): url_bar(c, s) for c in bar_cells for s in seeds}
    urls.update({("cand", c, s): url_cand(c, s) for c in cand_cells for s in seeds})

    def fetch(url):
        try:
            row = read_json(url)
        except Exception as exc:  # noqa: BLE001
            print(f"{url} unreadable now: {exc!r}", flush=True)
            return None
        if row and row.get("num_steps") == n and row.get("paloma_macro_loss") is not None:
            return row
        return None

    deadline = time.time() + wait_h * 3600
    found: dict = {}
    while True:
        for url in urls.values():
            if url not in found and (row := fetch(url)):
                found[url] = row
        missing = [u for u in urls.values() if u not in found]
        if not missing or time.time() > deadline:
            break
        print(f"waiting for {len(missing)} entries", flush=True)
        time.sleep(300)

    metrics, state, report, fail = {}, {}, {"missing": missing}, []
    loss: dict = {"bar": {}, "cand": {}}
    for (kind, c, s), url in urls.items():
        if row := found.get(url):
            loss[kind].setdefault(c, {})[s] = row["paloma_macro_loss"]
            name = bmt_cell_name(c) if kind == "bar" else bnt_cell_name(c)
            metrics[f"{kind}/{name}/s{s}"] = row["paloma_macro_loss"]
            report[f"{kind}/{name}/s{s}"] = {k: row.get(k) for k in (
                "paloma_macro_loss", "hardware", "tracking_url", "loop_run_id", "step_time_s", "label", "resumed")}

    def mean_over(kind, c, ss):
        by = loss[kind].get(c, {})
        return statistics.fmean(by[s] for s in ss) if all(s in by for s in ss) else None

    m3 = {k: {c: mean_over(k, c, select) for c in cells} for k, cells in (("bar", bar_cells), ("cand", cand_cells))}
    m6 = {k: {c: mean_over(k, c, seeds) for c in cells} for k, cells in (("bar", bar_cells), ("cand", cand_cells))}
    for kind, cells in (("bar", bar_cells), ("cand", cand_cells)):
        for c in cells:
            name = bmt_cell_name(c) if kind == "bar" else bnt_cell_name(c)
            if m3[kind][c] is not None:
                metrics[f"{kind}/{name}/mean_s0_2"] = m3[kind][c]
            if m6[kind][c] is not None:
                metrics[f"{kind}/{name}/mean_s0_5"] = m6[kind][c]
            if kind != "cand":
                continue
            # internal state of each nonsi cell, mean over the seeds that finished
            rows = [found[urls[("cand", c, s)]] for s in seeds if urls[("cand", c, s)] in found]
            fams: dict = {}
            for row in rows:
                for fam, r in (row.get("family_radius_ratio") or {}).items():
                    fams.setdefault(fam, []).append(r)
            for fam, rs in fams.items():
                state[f"{name}/radius_ratio/{fam}"] = statistics.fmean(rs)
            if fams:
                state[f"{name}/weight_matrix_norm"] = statistics.median(statistics.fmean(rs) for rs in fams.values())
            if tps := [row.get("tokens_per_second") for row in rows if row.get("tokens_per_second")]:
                state[f"{name}/tokens_per_second"] = statistics.fmean(tps)
            if rows:
                state[f"{name}/validation_loss"] = statistics.fmean(r["paloma_macro_loss"] for r in rows)
                lr_max = (rows[0].get("optimizer") or {}).get("learning_rate")
                if lr_max:
                    # the peak relative (angular) matrix step and the peak log-radius rate this cell ran at
                    state[f"{name}/effective_angular_step_peak"] = lr_max * c[0]
                    state[f"{name}/radius_rate_peak"] = lr_max * c[0] * c[1]
    for c in cand_cells:
        if m3["cand"][c] is not None and m3["cand"][BNT_CENTRE] is not None:
            metrics[f"cand/{bnt_cell_name(c)}/minus_centre_s0_2"] = m3["cand"][c] - m3["cand"][BNT_CENTRE]
    report["nonsi_lr_axis_s0_2"] = {f"{c[0]:.3g}": m3["cand"].get(c) for c in sorted(
        [c for c in cand_cells if c[1] == 1.0])}
    report["nonsi_rho_axis_s0_2"] = {f"{c[1]:g}": m3["cand"].get(c) for c in sorted(
        [c for c in cand_cells if c[0] == 1.0], key=lambda c: c[1])}

    def verdict(mean, ub):
        if mean <= -BNT_BAND and ub < 0:
            return "lead under equal tuning"
        if mean >= BNT_BAND:
            return "loss to tuned MuonC"
        if mean <= -BNT_BAND:
            return "tie (mean <= -0.003 but the bound is not < 0)"
        return "tie under equal tuning"

    def score(prefix, cand_cell, bar_cell, ss):
        st = paired({s: v for s, v in loss["cand"].get(cand_cell, {}).items() if s in ss},
                    {s: v for s, v in loss["bar"].get(bar_cell, {}).items() if s in ss})
        if st.get("n") != len(ss) or st.get("sd") is None:
            return None
        metrics[prefix] = st["mean"]
        metrics[f"{prefix}/sd"] = st["sd"]
        metrics[f"{prefix}/upper95"] = st["upper95"]
        metrics[f"{prefix}/lower95"] = 2 * st["mean"] - st["upper95"]
        metrics[f"{prefix}/n"] = st["n"]
        for s, d in zip(st["seeds"], st["diffs"], strict=True):
            metrics[f"{prefix}/s{s}"] = d
        report[f"{prefix}/verdict"] = verdict(st["mean"], st["upper95"])
        return st

    bar3 = {c: v for c, v in m3["bar"].items() if v is not None}
    cand3 = {c: v for c, v in m3["cand"].items() if c in plan_cells and v is not None}
    if len(bar3) < len(bar_cells):
        fail.append(f"bar cells without seeds 0-2: {[bmt_cell_name(c) for c in bar_cells if c not in bar3]}")
    if len(cand3) < len(plan_cells):
        fail.append(f"nonsi cells without seeds 0-2: {[bnt_cell_name(c) for c in plan_cells if c not in cand3]}")
    if bar3 and cand3:
        bar_pick, cand_pick = min(bar3, key=bar3.get), min(cand3, key=cand3.get)
        report["bar_pick_s0_2"], report["nonsi_pick_s0_2"] = bmt_cell_name(bar_pick), bnt_cell_name(cand_pick)
        metrics["bar_pick_lambda"], metrics["bar_pick_lr_mult"] = bar_pick
        metrics["nonsi_pick_lr_mult"], metrics["nonsi_pick_rho_mult"] = cand_pick
        metrics["nonsi_pick_is_centre"] = float(cand_pick == BNT_CENTRE)
        metrics["nonsi_pick_minus_centre_s0_2"] = cand3[cand_pick] - cand3.get(BNT_CENTRE, cand3[cand_pick])
        edge = cand_pick[0] in (math.sqrt(0.5), 2.0) or cand_pick[1] in (0.5, 2.0)
        metrics["nonsi_pick_at_edge"] = float(edge)
        report["under_tuned_note"] = ("the chosen nonsi cell is at an edge of the plan's grid: the candidate may be "
                                      "under-tuned (see the extended pick)" if edge else None)
        st = score("tuned_nonsi_tld_minus_tuned_muonc_tld_s3_5", cand_pick, bar_pick, held)
        if st is None:
            fail.append(f"{bnt_cell_name(cand_pick)} or {bmt_cell_name(bar_pick)} lacks some of seeds 3-5")
        else:
            report["verdict"] = report["tuned_nonsi_tld_minus_tuned_muonc_tld_s3_5/verdict"]
            metrics["verdict_lead"] = float(report["verdict"] == "lead under equal tuning")
            metrics["verdict_loss"] = float(report["verdict"] == "loss to tuned MuonC")
            metrics["verdict_tie"] = float(report["verdict"].startswith("tie"))
        score("tuned_nonsi_tld_minus_tuned_muonc_tld_pick3_6seed", cand_pick, bar_pick, seeds)
        # the untuned centre against the same tuned bar on seeds 3-5 (bm8's primary score, for reference)
        score("centre_nonsi_tld_minus_tuned_muonc_tld_s3_5", BNT_CENTRE, bar_pick, held)
        metrics["validation_loss"] = m6["cand"][cand_pick] if m6["cand"][cand_pick] is not None else cand3[cand_pick]
    # (3) in-sample: both picks on all six seeds
    bar6 = {c: v for c, v in m6["bar"].items() if v is not None}
    cand6 = {c: v for c, v in m6["cand"].items() if c in plan_cells and v is not None}
    if bar6 and cand6:
        b6, c6 = min(bar6, key=bar6.get), min(cand6, key=cand6.get)
        report["bar_pick_6seed"], report["nonsi_pick_6seed"] = bmt_cell_name(b6), bnt_cell_name(c6)
        score("tuned_nonsi_tld_minus_tuned_muonc_tld_6seed_in_sample", c6, b6, seeds)
    # extended: the outward cells sent ahead join the nonsi pick (never the primary)
    ext3 = {c: v for c, v in m3["cand"].items() if v is not None}
    if bar3 and ext3:
        bar_pick, ext_pick = min(bar3, key=bar3.get), min(ext3, key=ext3.get)
        report["nonsi_extended_pick_s0_2"] = bnt_cell_name(ext_pick)
        metrics["nonsi_extended_pick_lr_mult"], metrics["nonsi_extended_pick_rho_mult"] = ext_pick
        metrics["nonsi_extended_pick_outside_plan_grid"] = float(ext_pick not in plan_cells)
        score("extended_tuned_nonsi_tld_minus_tuned_muonc_tld_s3_5", ext_pick, bar_pick, held)
    hw = sorted({str(found[u].get("hardware")) for u in found})
    report["hardware"] = hw
    metrics["one_hardware_type"] = float(len(hw) == 1)
    metrics["entries_found"] = len(found)
    metrics["entries_missing"] = len(missing)
    report["fail"] = fail
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "bnt_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": {k: v for k, v in metrics.items() if v is not None}, "state": state, "cost": 0.0,
              "tracking_url": "", "report": "bnt_report.json",
              "kind": "read-only (index entries; no training, so no W&B run)"}  # fmt: skip
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    print(json.dumps(result["metrics"], indent=1, sort_keys=True, default=str))
    if fail:
        sys.exit(f"bnt: {fail}")


BNR_BNT_INDEX = os.environ.get("BNR_BNT_INDEX", "s3://marin-us-east-04a/kaiyuew/research-loop/index-bnt")
BNR_HELP = -0.002  # the prediction's threshold: a smaller r0 helps by >= 0.002 on six seeds


def bnr_cell_name(cell: tuple[float, float, float]) -> str:
    return f"lr{cell[0]:.3g}_rho{cell[1]:g}_r0{cell[2]:.3g}"


def main_bnr() -> None:
    """Node bnr. nonsi + tl-d's schedule on the d512 speedrun (3030 steps, GB200) at LR x1, radius rate x1, with every
    learned-radius sphere's initial radius r0 times 0.5 / 0.71 / 1.41 (the plan's cells) and 0.25 / 2 (outward, sent
    ahead), seeds 0-5 (this node's index LAD_INDEX). The centre (r0 x1) is bsn's arm; bnt's ten cells (centre, five
    plan, four outward; index-bnt) are r0 x1 at their (LR, radius rate). The bar is bnt's: MuonC + schedule picked by
    bmt's rule with bm8. Fixed before any arm finished:
      (1) the candidate's cell is the best seed 0-2 mean over bnt's ten cells and the three plan r0 cells;
      (2) primary score: tuned nonsi + schedule minus tuned MuonC + schedule on seeds 3-5 (paired, one-sided 95%),
          bnt's decision band (lead <= -0.003 with bound < 0; tie within 0.003; loss >= +0.003);
      (3) also: the in-sample six-seed score with both picks made on all six seeds;
      (4) the prediction bnrp1: the best of the three plan r0 cells by six-seed mean minus the centre, six seeds paired;
          <= -0.002 means a smaller (or larger) r0 reaches the size lever; the outward r0 cells are reported beside it.
    State: per learned-radius family, the final norm's log-ratio to the centre's over log r0 (1 = the final size
    follows r0, 0 = it forgets r0), and each family's norm at steps 0 / 500 / end from the bnr runs' marks."""
    from experiments.belay_loop.speedrun_arm import (BASELINE_STEPS, BNR_EXT_R0, BNR_PLAN_R0, BNT_CENTRE,
                                                     BNT_EXT_CELLS, BNT_PLAN_CELLS, bnr_label, bnt_label, bsn_label,
                                                     ladder_label, read_json)  # fmt: skip
    import time

    wait_h = float(os.environ.get("LAD_WAIT_H", "1"))
    n = BASELINE_STEPS
    seeds, select, held = BMT_ALL_SEEDS, BMT_SELECT_SEEDS, (3, 4, 5)
    centre = (*BNT_CENTRE, 1.0)

    def url_bar(cell, s):
        if cell == BMT_CENTRE:
            return f"{BMT_REF_INDEX}/d512-{bsn_label('muonc-tld', n)[0]}-s{s}-n{n}.json"
        label = ladder_label("muonc-tld", cell[1], cell[0], 0.05, n)[0]
        index = BNT_BM8_INDEX if cell == BM8_CELL else BM8_BMT_INDEX
        return f"{index}/d512-{label}-s{s}-n{n}.json"

    def url_cand(cell, s):
        if cell == centre:
            return f"{BMT_REF_INDEX}/d512-{bsn_label('nonsi-tld', n)[0]}-s{s}-n{n}.json"
        if cell[2] == 1.0:
            return f"{BNR_BNT_INDEX}/d512-{bnt_label(cell[:2], n)[0]}-s{s}-n{n}.json"
        return f"{LAD_INDEX}/d512-{bnr_label(cell[2], n)[0]}-s{s}-n{n}.json"

    bar_cells = [BMT_CENTRE, *BMT_CORE, *BMT_EXT.values(), BM8_CELL]
    bnt_cells = [centre, *[(*c, 1.0) for c in (*BNT_PLAN_CELLS, *BNT_EXT_CELLS)]]
    r0_plan = [(1.0, 1.0, r) for r in BNR_PLAN_R0]
    r0_ext = [(1.0, 1.0, r) for r in BNR_EXT_R0]
    pick_cells = [*bnt_cells, *r0_plan]
    cand_cells = [*pick_cells, *r0_ext]
    urls = {("bar", c, s): url_bar(c, s) for c in bar_cells for s in seeds}
    urls.update({("cand", c, s): url_cand(c, s) for c in cand_cells for s in seeds})
    control_url = f"{LAD_INDEX}-control/d512-{bsn_label('nonsi-tld', n)[0]}-s0-n{n}.json"

    def fetch(url):
        try:
            row = read_json(url)
        except Exception as exc:  # noqa: BLE001
            print(f"{url} unreadable now: {exc!r}", flush=True)
            return None
        if row and row.get("num_steps") == n and row.get("paloma_macro_loss") is not None:
            return row
        return None

    deadline = time.time() + wait_h * 3600
    found: dict = {}
    while True:
        for url in [*urls.values(), control_url]:
            if url not in found and (row := fetch(url)):
                found[url] = row
        missing = [u for u in urls.values() if u not in found]
        if (not missing and control_url in found) or time.time() > deadline:
            break
        print(f"waiting for {len(missing)} entries (control found: {control_url in found})", flush=True)
        time.sleep(300)

    metrics, state, report, fail = {}, {}, {"missing": missing}, []
    loss: dict = {"bar": {}, "cand": {}}
    for (kind, c, s), url in urls.items():
        if row := found.get(url):
            loss[kind].setdefault(c, {})[s] = row["paloma_macro_loss"]
            name = bmt_cell_name(c) if kind == "bar" else bnr_cell_name(c)
            metrics[f"{kind}/{name}/s{s}"] = row["paloma_macro_loss"]
            report[f"{kind}/{name}/s{s}"] = {k: row.get(k) for k in (
                "paloma_macro_loss", "hardware", "tracking_url", "loop_run_id", "step_time_s", "label", "resumed")}

    # the control: r0 x1 rerun at this commit, seed 0, against bsn's centre seed 0
    crow = found.get(control_url)
    if crow and centre in loss["cand"] and 0 in loss["cand"][centre]:
        metrics["control_r0x1_s0"] = crow["paloma_macro_loss"]
        metrics["control_minus_bsn_centre_s0"] = crow["paloma_macro_loss"] - loss["cand"][centre][0]
    else:
        report["control_note"] = "control (r0 x1 at this commit, seed 0) or bsn's centre seed 0 not found"

    def mean_over(kind, c, ss):
        by = loss[kind].get(c, {})
        return statistics.fmean(by[s] for s in ss) if all(s in by for s in ss) else None

    m3 = {k: {c: mean_over(k, c, select) for c in cells} for k, cells in (("bar", bar_cells), ("cand", cand_cells))}
    m6 = {k: {c: mean_over(k, c, seeds) for c in cells} for k, cells in (("bar", bar_cells), ("cand", cand_cells))}
    for kind, cells in (("bar", bar_cells), ("cand", cand_cells)):
        for c in cells:
            name = bmt_cell_name(c) if kind == "bar" else bnr_cell_name(c)
            if m3[kind][c] is not None:
                metrics[f"{kind}/{name}/mean_s0_2"] = m3[kind][c]
            if m6[kind][c] is not None:
                metrics[f"{kind}/{name}/mean_s0_5"] = m6[kind][c]

    def rows_of(c):
        return {s: found[urls[("cand", c, s)]] for s in seeds if urls[("cand", c, s)] in found}

    def end_norms(row) -> dict:
        final = (row.get("hidden_series") or {}).get("final") or {}
        return {k.removeprefix("hidden/norm/"): v for k, v in final.items() if k.startswith("hidden/norm/")}

    # r0 retention, per learned family: log(final norm / the centre's, same seed) / log(r0); the family set is the
    # one the bnr runs scaled (their step-0 norm over the control's step-0 norm is r0), read from the marks.
    centre_rows = rows_of(centre)
    control_marks = (crow or {}).get("family_norm_marks") or {}
    r0_axis = {}
    for c in [*r0_plan, *r0_ext]:
        r0, name = c[2], bnr_cell_name(c)
        rows = rows_of(c)
        if rows:
            state[f"{name}/validation_loss"] = statistics.fmean(r["paloma_macro_loss"] for r in rows.values())
            if tps := [r.get("tokens_per_second") for r in rows.values() if r.get("tokens_per_second")]:
                state[f"{name}/tokens_per_second"] = statistics.fmean(tps)
        marks: dict = {}
        for row in rows.values():
            for fam, m in (row.get("family_norm_marks") or {}).items():
                for mark, v in m.items():
                    marks.setdefault(fam, {}).setdefault(mark, []).append(v["norm"])
        learned = set()
        for fam, m in marks.items():
            for mark, vs in m.items():
                state[f"{name}/weight_matrix_norm/{fam}/{mark}"] = statistics.fmean(vs)
            c0 = (control_marks.get(fam) or {}).get("step0", {}).get("norm")
            if c0 and m.get("step0"):
                ratio0 = statistics.fmean(m["step0"]) / c0
                state[f"{name}/start_ratio_vs_r0x1/{fam}"] = ratio0
                if abs(math.log(ratio0)) > 0.5 * abs(math.log(r0)):
                    learned.add(fam)
        retention: dict = {}
        for s, row in rows.items():
            mine, ref = end_norms(row), end_norms(centre_rows[s]) if s in centre_rows else {}
            for fam in (learned or mine):
                if fam in mine and fam in ref and mine[fam] > 0 and ref[fam] > 0:
                    retention.setdefault(fam, []).append(math.log(mine[fam] / ref[fam]) / math.log(r0))
        for fam, vs in retention.items():
            state[f"{name}/r0_retention/{fam}"] = statistics.fmean(vs)
        if retention and learned:
            med = statistics.median(statistics.fmean(v) for f, v in retention.items() if f in learned)
            state[f"{name}/r0_retention_median_learned"] = med
            metrics[f"r0_retention_median_learned/r0_{r0:.3g}"] = med
            state[f"{name}/weight_matrix_norm"] = statistics.median(
                statistics.fmean(math.exp(x * math.log(r0)) for x in retention[f]) for f in learned if f in retention)
        r0_axis[f"{r0:.3g}"] = {"mean_s0_5": m6["cand"].get(c), "mean_s0_2": m3["cand"].get(c),
                                "learned_families": sorted(learned)}  # fmt: skip
    r0_axis["1"] = {"mean_s0_5": m6["cand"].get(centre), "mean_s0_2": m3["cand"].get(centre)}
    report["r0_axis"] = dict(sorted(r0_axis.items(), key=lambda kv: float(kv[0])))

    # (4) the prediction: best plan r0 cell by six-seed mean minus the centre, paired on six seeds
    plan6 = {c: m6["cand"][c] for c in r0_plan if m6["cand"][c] is not None}
    for c in [*r0_plan, *r0_ext]:
        st = paired(loss["cand"].get(c, {}), loss["cand"].get(centre, {}))
        if st.get("n") == len(seeds):
            pre = f"r0_{c[2]:.3g}_minus_r0x1_6seed"
            metrics[pre] = st["mean"]
            metrics[f"{pre}/sd"] = st["sd"]
            metrics[f"{pre}/upper95"] = st["upper95"]
            metrics[f"{pre}/lower95"] = 2 * st["mean"] - st["upper95"]
    if len(plan6) == len(r0_plan) and m6["cand"][centre] is not None:
        best = min(plan6, key=plan6.get)
        diff = plan6[best] - m6["cand"][centre]
        metrics["best_r0_cell_minus_r0x1_6seed"] = diff
        metrics["best_r0_cell_r0"] = best[2]
        if diff <= BNR_HELP:
            report["outcome"] = ("a smaller r0 helps by >= 0.002 (the size lever reaches nonsi)" if best[2] < 1 else
                                 "a larger r0 helps by >= 0.002")
        elif all(plan6[c] - m6["cand"][centre] >= -BNR_HELP for c in r0_plan if c[2] < 1):
            report["outcome"] = "a smaller r0 hurts (every smaller r0 cell >= +0.002)"
        else:
            report["outcome"] = "r0 makes no difference within 0.002"
    else:
        fail.append(f"r0 cells or the centre lack some of seeds 0-5: {[bnr_cell_name(c) for c in r0_plan if c not in plan6]}")

    def verdict(mean, ub):
        if mean <= -BNT_BAND and ub < 0:
            return "lead under equal tuning"
        if mean >= BNT_BAND:
            return "loss to tuned MuonC"
        if mean <= -BNT_BAND:
            return "tie (mean <= -0.003 but the bound is not < 0)"
        return "tie under equal tuning"

    def score(prefix, cand_cell, bar_cell, ss):
        st = paired({s: v for s, v in loss["cand"].get(cand_cell, {}).items() if s in ss},
                    {s: v for s, v in loss["bar"].get(bar_cell, {}).items() if s in ss})
        if st.get("n") != len(ss) or st.get("sd") is None:
            return None
        metrics[prefix] = st["mean"]
        metrics[f"{prefix}/sd"] = st["sd"]
        metrics[f"{prefix}/upper95"] = st["upper95"]
        metrics[f"{prefix}/lower95"] = 2 * st["mean"] - st["upper95"]
        metrics[f"{prefix}/n"] = st["n"]
        for s, d in zip(st["seeds"], st["diffs"], strict=True):
            metrics[f"{prefix}/s{s}"] = d
        report[f"{prefix}/verdict"] = verdict(st["mean"], st["upper95"])
        return st

    bar3 = {c: v for c, v in m3["bar"].items() if v is not None}
    cand3 = {c: v for c, v in m3["cand"].items() if c in pick_cells and v is not None}
    if len(bar3) < len(bar_cells):
        fail.append(f"bar cells without seeds 0-2: {[bmt_cell_name(c) for c in bar_cells if c not in bar3]}")
    if len(cand3) < len(pick_cells):
        fail.append(f"nonsi cells without seeds 0-2: {[bnr_cell_name(c) for c in pick_cells if c not in cand3]}")
    if bar3 and cand3:
        bar_pick, cand_pick = min(bar3, key=bar3.get), min(cand3, key=cand3.get)
        report["bar_pick_s0_2"], report["nonsi_pick_s0_2"] = bmt_cell_name(bar_pick), bnr_cell_name(cand_pick)
        metrics["bar_pick_lambda"], metrics["bar_pick_lr_mult"] = bar_pick
        metrics["nonsi_pick_lr_mult"], metrics["nonsi_pick_rho_mult"], metrics["nonsi_pick_r0_mult"] = cand_pick
        metrics["nonsi_pick_is_r0_cell"] = float(cand_pick in r0_plan)
        metrics["nonsi_pick_minus_centre_s0_2"] = cand3[cand_pick] - cand3.get(centre, cand3[cand_pick])
        edge = cand_pick[2] in (0.5, math.sqrt(2.0))
        metrics["nonsi_pick_at_r0_edge"] = float(edge)
        report["under_tuned_note"] = ("the chosen nonsi cell is at an edge of the r0 grid: see the outward r0 cells"
                                      if edge else None)  # fmt: skip
        st = score("tuned_nonsi_tld_minus_tuned_muonc_tld_s3_5", cand_pick, bar_pick, held)
        if st is None:
            fail.append(f"{bnr_cell_name(cand_pick)} or {bmt_cell_name(bar_pick)} lacks some of seeds 3-5")
        else:
            report["verdict"] = report["tuned_nonsi_tld_minus_tuned_muonc_tld_s3_5/verdict"]
            metrics["verdict_lead"] = float(report["verdict"] == "lead under equal tuning")
            metrics["verdict_loss"] = float(report["verdict"] == "loss to tuned MuonC")
            metrics["verdict_tie"] = float(report["verdict"].startswith("tie"))
        score("tuned_nonsi_tld_minus_tuned_muonc_tld_pick3_6seed", cand_pick, bar_pick, seeds)
        metrics["validation_loss"] = m6["cand"][cand_pick] if m6["cand"][cand_pick] is not None else cand3[cand_pick]
        for c in r0_plan:  # each plan r0 cell against the same tuned bar on seeds 3-5
            score(f"r0_{c[2]:.3g}_minus_tuned_muonc_tld_s3_5", c, bar_pick, held)
    bar6 = {c: v for c, v in m6["bar"].items() if v is not None}
    cand6 = {c: v for c, v in m6["cand"].items() if c in pick_cells and v is not None}
    if bar6 and cand6:
        b6, c6 = min(bar6, key=bar6.get), min(cand6, key=cand6.get)
        report["bar_pick_6seed"], report["nonsi_pick_6seed"] = bmt_cell_name(b6), bnr_cell_name(c6)
        score("tuned_nonsi_tld_minus_tuned_muonc_tld_6seed_in_sample", c6, b6, seeds)
    ext3 = {c: v for c, v in m3["cand"].items() if v is not None}
    if bar3 and ext3:
        bar_pick, ext_pick = min(bar3, key=bar3.get), min(ext3, key=ext3.get)
        report["nonsi_extended_pick_s0_2"] = bnr_cell_name(ext_pick)
        metrics["nonsi_extended_pick_r0_mult"] = ext_pick[2]
        metrics["nonsi_extended_pick_outside_pick_cells"] = float(ext_pick not in pick_cells)
        score("extended_tuned_nonsi_tld_minus_tuned_muonc_tld_s3_5", ext_pick, bar_pick, held)
    hw = sorted({str(found[u].get("hardware")) for u in found})
    report["hardware"] = hw
    metrics["one_hardware_type"] = float(len(hw) == 1)
    metrics["entries_found"] = len(found)
    metrics["entries_missing"] = len(missing)
    report["fail"] = fail
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "bnr_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": {k: v for k, v in metrics.items() if v is not None}, "state": state, "cost": 0.0,
              "tracking_url": "", "report": "bnr_report.json",
              "kind": "read-only (index entries; no training, so no W&B run)"}  # fmt: skip
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    print(json.dumps(result["metrics"], indent=1, sort_keys=True, default=str))
    if fail:
        sys.exit(f"bnr: {fail}")


# ---------------------------------------------------------------- node bn3 (the r0 axis beyond bnr's edge)

BN3_BNR_INDEX = os.environ.get("BN3_BNR_INDEX", "s3://marin-us-east-04a/kaiyuew/research-loop/index-bnr")
BN3_BNR_CONTROL_INDEX = os.environ.get(
    "BN3_BNR_CONTROL_INDEX", "s3://marin-us-east-04a/kaiyuew/research-loop/index-bnr-control"
)


def main_bn3() -> None:
    """Node bn3. nonsi + tl-d's schedule on the d512 speedrun (3030 steps, GB200) at LR x1, radius rate x1, with every
    learned-radius sphere's initial radius r0 x2.83 and x4 (this node's index LAD_INDEX), seeds 0-5. Read under bnt's
    rule, fixed before any bn3 arm finished:
      (1) the candidate's pick is the best seed 0-2 mean over every nonsi + schedule cell: bnt's ten (r0 x1; bsn's
          centre, index-bnt), bnr's five r0 cells (x0.25, 0.5, 0.71, 1.41, 2; index-bnr) and bn3's two;
      (2) primary score (bn3p1, best_nonsi_cell_minus_tuned_muonc_s3_5): that pick minus the bar's pick (bmt's rule
          with bm8: best seed 0-2 mean of MuonC + schedule) on seeds 3-5, paired, one-sided 95% bound;
      (3) also the in-sample score, both picks made and scored on all six seeds;
      decision: a lead needs both <= -0.003 with the bound < 0; within 0.003 a tie; >= +0.003 a loss. If x4 is the
      pick, the edge flag stands (r0 may still be under-tuned) and no further point is sent without a new decision.
    Also: each bn3 cell minus bnr's x2 on six seeds (paired), and per-family r0 retention and norm marks (steps
    0 / 500 / end) for the r0 cells x2, x2.83, x4."""
    from experiments.belay_loop.speedrun_arm import (BASELINE_STEPS, BN3_R0, BNR_EXT_R0, BNR_PLAN_R0, BNT_CENTRE,
                                                     BNT_EXT_CELLS, BNT_PLAN_CELLS, bnr_label, bnt_label, bsn_label,
                                                     ladder_label, read_json)  # fmt: skip
    import time

    wait_h = float(os.environ.get("LAD_WAIT_H", "1"))
    n = BASELINE_STEPS
    seeds, select, held = BMT_ALL_SEEDS, BMT_SELECT_SEEDS, (3, 4, 5)
    centre = (*BNT_CENTRE, 1.0)
    bnr_r0 = tuple(sorted((*BNR_PLAN_R0, *BNR_EXT_R0)))
    edge_r0 = max(BN3_R0)

    def url_bar(cell, s):
        if cell == BMT_CENTRE:
            return f"{BMT_REF_INDEX}/d512-{bsn_label('muonc-tld', n)[0]}-s{s}-n{n}.json"
        label = ladder_label("muonc-tld", cell[1], cell[0], 0.05, n)[0]
        index = BNT_BM8_INDEX if cell == BM8_CELL else BM8_BMT_INDEX
        return f"{index}/d512-{label}-s{s}-n{n}.json"

    def url_cand(cell, s):
        if cell == centre:
            return f"{BMT_REF_INDEX}/d512-{bsn_label('nonsi-tld', n)[0]}-s{s}-n{n}.json"
        if cell[2] == 1.0:
            return f"{BNR_BNT_INDEX}/d512-{bnt_label(cell[:2], n)[0]}-s{s}-n{n}.json"
        index = LAD_INDEX if cell[2] in BN3_R0 else BN3_BNR_INDEX
        return f"{index}/d512-{bnr_label(cell[2], n)[0]}-s{s}-n{n}.json"

    bar_cells = [BMT_CENTRE, *BMT_CORE, *BMT_EXT.values(), BM8_CELL]
    bnt_cells = [centre, *[(*c, 1.0) for c in (*BNT_PLAN_CELLS, *BNT_EXT_CELLS)]]
    bnr_cells = [(1.0, 1.0, r) for r in bnr_r0]
    bn3_cells = [(1.0, 1.0, r) for r in BN3_R0]
    x2 = (1.0, 1.0, 2.0)
    cand_cells = [*bnt_cells, *bnr_cells, *bn3_cells]
    urls = {("bar", c, s): url_bar(c, s) for c in bar_cells for s in seeds}
    urls.update({("cand", c, s): url_cand(c, s) for c in cand_cells for s in seeds})
    control_url = f"{BN3_BNR_CONTROL_INDEX}/d512-{bsn_label('nonsi-tld', n)[0]}-s0-n{n}.json"

    def fetch(url):
        try:
            row = read_json(url)
        except Exception as exc:  # noqa: BLE001
            print(f"{url} unreadable now: {exc!r}", flush=True)
            return None
        if row and row.get("num_steps") == n and row.get("paloma_macro_loss") is not None:
            return row
        return None

    deadline = time.time() + wait_h * 3600
    found: dict = {}
    while True:
        for url in [*urls.values(), control_url]:
            if url not in found and (row := fetch(url)):
                found[url] = row
        missing = [u for u in urls.values() if u not in found]
        if not missing or time.time() > deadline:
            break
        print(f"waiting for {len(missing)} entries", flush=True)
        time.sleep(300)

    metrics, state, report, fail = {}, {}, {"missing": missing}, []
    loss: dict = {"bar": {}, "cand": {}}
    for (kind, c, s), url in urls.items():
        if row := found.get(url):
            loss[kind].setdefault(c, {})[s] = row["paloma_macro_loss"]
            name = bmt_cell_name(c) if kind == "bar" else bnr_cell_name(c)
            metrics[f"{kind}/{name}/s{s}"] = row["paloma_macro_loss"]
            report[f"{kind}/{name}/s{s}"] = {k: row.get(k) for k in (
                "paloma_macro_loss", "hardware", "tracking_url", "loop_run_id", "step_time_s", "label", "resumed")}

    def mean_over(kind, c, ss):
        by = loss[kind].get(c, {})
        return statistics.fmean(by[s] for s in ss) if all(s in by for s in ss) else None

    m3 = {k: {c: mean_over(k, c, select) for c in cells} for k, cells in (("bar", bar_cells), ("cand", cand_cells))}
    m6 = {k: {c: mean_over(k, c, seeds) for c in cells} for k, cells in (("bar", bar_cells), ("cand", cand_cells))}
    for kind, cells in (("bar", bar_cells), ("cand", cand_cells)):
        for c in cells:
            name = bmt_cell_name(c) if kind == "bar" else bnr_cell_name(c)
            if m3[kind][c] is not None:
                metrics[f"{kind}/{name}/mean_s0_2"] = m3[kind][c]
            if m6[kind][c] is not None:
                metrics[f"{kind}/{name}/mean_s0_5"] = m6[kind][c]

    def rows_of(c):
        return {s: found[urls[("cand", c, s)]] for s in seeds if urls[("cand", c, s)] in found}

    def end_norms(row) -> dict:
        final = (row.get("hidden_series") or {}).get("final") or {}
        return {k.removeprefix("hidden/norm/"): v for k, v in final.items() if k.startswith("hidden/norm/")}

    # Internal state per r0 cell (x2 from bnr for reference): mean loss, throughput, per-family norm marks, the
    # start ratio against bnr's r0 x1 control, and r0 retention log(final / centre's, same seed) / log r0.
    centre_rows = rows_of(centre)
    control_marks = (found.get(control_url) or {}).get("family_norm_marks") or {}
    if not control_marks:
        report["control_note"] = "bnr's r0 x1 control (step-0 norms) not found; start ratios not computed"
    r0_axis = {}
    for c in [x2, *bn3_cells]:
        r0, name = c[2], bnr_cell_name(c)
        rows = rows_of(c)
        if rows:
            state[f"{name}/validation_loss"] = statistics.fmean(r["paloma_macro_loss"] for r in rows.values())
            if tps := [r.get("tokens_per_second") for r in rows.values() if r.get("tokens_per_second")]:
                state[f"{name}/tokens_per_second"] = statistics.fmean(tps)
                metrics[f"tokens_per_second/r0_{r0:.3g}"] = statistics.fmean(tps)
        marks: dict = {}
        for row in rows.values():
            for fam, m in (row.get("family_norm_marks") or {}).items():
                for mark, v in m.items():
                    marks.setdefault(fam, {}).setdefault(mark, []).append(v["norm"])
        learned = set()
        for fam, m in marks.items():
            for mark, vs in m.items():
                state[f"{name}/weight_matrix_norm/{fam}/{mark}"] = statistics.fmean(vs)
            c0 = (control_marks.get(fam) or {}).get("step0", {}).get("norm")
            if c0 and m.get("step0"):
                ratio0 = statistics.fmean(m["step0"]) / c0
                state[f"{name}/start_ratio_vs_r0x1/{fam}"] = ratio0
                if abs(math.log(ratio0)) > 0.5 * abs(math.log(r0)):
                    learned.add(fam)
        retention: dict = {}
        for s, row in rows.items():
            mine, ref = end_norms(row), end_norms(centre_rows[s]) if s in centre_rows else {}
            for fam in (learned or mine):
                if fam in mine and fam in ref and mine[fam] > 0 and ref[fam] > 0:
                    retention.setdefault(fam, []).append(math.log(mine[fam] / ref[fam]) / math.log(r0))
        for fam, vs in retention.items():
            state[f"{name}/r0_retention/{fam}"] = statistics.fmean(vs)
        if retention and learned:
            med = statistics.median(statistics.fmean(v) for f, v in retention.items() if f in learned)
            state[f"{name}/r0_retention_median_learned"] = med
            metrics[f"r0_retention_median_learned/r0_{r0:.3g}"] = med
        r0_axis[f"{r0:.3g}"] = {"learned_families": sorted(learned), "retention_median": state.get(
            f"{name}/r0_retention_median_learned")}  # fmt: skip
    for c in [centre, *bnr_cells, *bn3_cells]:
        r0_axis.setdefault(f"{c[2]:.3g}", {}).update({"mean_s0_5": m6["cand"].get(c), "mean_s0_2": m3["cand"].get(c)})
    report["r0_axis"] = dict(sorted(r0_axis.items(), key=lambda kv: float(kv[0])))

    def verdict(mean, ub):
        if mean <= -BNT_BAND and ub < 0:
            return "lead under equal tuning"
        if mean >= BNT_BAND:
            return "loss to tuned MuonC"
        if mean <= -BNT_BAND:
            return "tie (mean <= -0.003 but the bound is not < 0)"
        return "tie under equal tuning"

    def score(prefix, cand_cell, bar_cell, ss, kind_b="bar"):
        st = paired({s: v for s, v in loss["cand"].get(cand_cell, {}).items() if s in ss},
                    {s: v for s, v in loss[kind_b].get(bar_cell, {}).items() if s in ss})
        if st.get("n") != len(ss) or st.get("sd") is None:
            return None
        metrics[prefix] = st["mean"]
        metrics[f"{prefix}/sd"] = st["sd"]
        metrics[f"{prefix}/upper95"] = st["upper95"]
        metrics[f"{prefix}/lower95"] = 2 * st["mean"] - st["upper95"]
        metrics[f"{prefix}/n"] = st["n"]
        for s, d in zip(st["seeds"], st["diffs"], strict=True):
            metrics[f"{prefix}/s{s}"] = d
        if kind_b == "bar":
            report[f"{prefix}/verdict"] = verdict(st["mean"], st["upper95"])
        return st

    # each bn3 cell against bnr's x2 (the old pick) on six seeds, paired
    for c in bn3_cells:
        if score(f"r0_{c[2]:.3g}_minus_r0x2_6seed", c, x2, seeds, kind_b="cand") is None:
            fail.append(f"{bnr_cell_name(c)} or x2 lacks some of seeds 0-5")

    bar3 = {c: v for c, v in m3["bar"].items() if v is not None}
    cand3 = {c: v for c, v in m3["cand"].items() if v is not None}
    if len(bar3) < len(bar_cells):
        fail.append(f"bar cells without seeds 0-2: {[bmt_cell_name(c) for c in bar_cells if c not in bar3]}")
    if len(cand3) < len(cand_cells):
        fail.append(f"nonsi cells without seeds 0-2: {[bnr_cell_name(c) for c in cand_cells if c not in cand3]}")
    if bar3 and cand3:
        bar_pick, cand_pick = min(bar3, key=bar3.get), min(cand3, key=cand3.get)
        report["bar_pick_s0_2"], report["nonsi_pick_s0_2"] = bmt_cell_name(bar_pick), bnr_cell_name(cand_pick)
        metrics["bar_pick_lambda"], metrics["bar_pick_lr_mult"] = bar_pick
        metrics["nonsi_pick_lr_mult"], metrics["nonsi_pick_rho_mult"], metrics["nonsi_pick_r0_mult"] = cand_pick
        metrics["nonsi_pick_is_bn3_cell"] = float(cand_pick in bn3_cells)
        metrics["nonsi_pick_minus_r0x2_s0_2"] = cand3[cand_pick] - cand3.get(x2, cand3[cand_pick])
        edge = cand_pick[2] == edge_r0
        metrics["nonsi_pick_at_r0_edge"] = float(edge)
        report["under_tuned_note"] = ("x4, the largest r0 run, is the pick: the edge flag stands and r0 may still be "
                                      "under-tuned (no further point is sent without a new decision)" if edge else None)
        st = score("best_nonsi_cell_minus_tuned_muonc_s3_5", cand_pick, bar_pick, held)
        if st is None:
            fail.append(f"{bnr_cell_name(cand_pick)} or {bmt_cell_name(bar_pick)} lacks some of seeds 3-5")
        else:
            report["verdict"] = report["best_nonsi_cell_minus_tuned_muonc_s3_5/verdict"]
        score("best_nonsi_cell_minus_tuned_muonc_pick3_6seed", cand_pick, bar_pick, seeds)
        if cand_pick in m6["cand"] and m6["cand"][cand_pick] is not None:
            metrics["validation_loss"] = m6["cand"][cand_pick]
        else:
            metrics["validation_loss"] = cand3[cand_pick]
        for c in [x2, *bn3_cells]:  # each large-r0 cell against the same tuned bar on seeds 3-5
            score(f"r0_{c[2]:.3g}_minus_tuned_muonc_s3_5", c, bar_pick, held)
    bar6 = {c: v for c, v in m6["bar"].items() if v is not None}
    cand6 = {c: v for c, v in m6["cand"].items() if v is not None}
    if bar6 and cand6:
        b6, c6 = min(bar6, key=bar6.get), min(cand6, key=cand6.get)
        report["bar_pick_6seed"], report["nonsi_pick_6seed"] = bmt_cell_name(b6), bnr_cell_name(c6)
        metrics["nonsi_pick_6seed_r0_mult"] = c6[2]
        st6 = score("best_nonsi_cell_minus_tuned_muonc_6seed_in_sample", c6, b6, seeds)
        if st6 is None:
            fail.append("in-sample six-seed score not computable")
    # the decision: a lead needs both scores <= -0.003 with the bound < 0
    p, i = metrics.get("best_nonsi_cell_minus_tuned_muonc_s3_5"), metrics.get(
        "best_nonsi_cell_minus_tuned_muonc_6seed_in_sample")
    if p is not None and i is not None:
        lead = all(metrics[k] <= -BNT_BAND and metrics[f"{k}/upper95"] < 0 for k in (
            "best_nonsi_cell_minus_tuned_muonc_s3_5", "best_nonsi_cell_minus_tuned_muonc_6seed_in_sample"))
        loss_ = p >= BNT_BAND and i >= BNT_BAND
        metrics["decision_lead"] = float(lead)
        metrics["decision_loss"] = float(loss_)
        metrics["decision_tie"] = float(not lead and not loss_)
        report["decision"] = ("lead under equal tuning (both scores)" if lead else
                              "loss to tuned MuonC (both scores)" if loss_ else "tie under equal tuning")
        if cand3 and min(cand3, key=cand3.get) == x2:
            report["outcome_r0"] = "x2 stays the pick; x2.83 and x4 do not beat it on seeds 0-2"
    hw = sorted({str(found[u].get("hardware")) for u in found})
    report["hardware"] = hw
    metrics["one_hardware_type"] = float(len(hw) == 1)
    metrics["entries_found"] = len(found)
    metrics["entries_missing"] = len(missing)
    report["fail"] = fail
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "bn3_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": {k: v for k, v in metrics.items() if v is not None}, "state": state, "cost": 0.0,
              "tracking_url": "", "report": "bn3_report.json",
              "kind": "read-only (index entries; no training, so no W&B run)"}  # fmt: skip
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    print(json.dumps(result["metrics"], indent=1, sort_keys=True, default=str))
    if fail:
        sys.exit(f"bn3: {fail}")
