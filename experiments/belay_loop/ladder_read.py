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


def main_lad4() -> None:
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
            if short in ("softcap", "nonsi"):
                for family, value in (row.get("family_radius_ratio") or {}).items():
                    state[f"{rung}/{short}_radius_ratio/{family}"] = value
        for cand in [c for c in present if c not in ("muonh", "muonw")]:
            for base in ("muonh", "muonw"):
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
    for rung in ("d1280", "d1024", "d768", "d512"):
        if f"{rung}/softcap/paloma_macro_loss" in metrics:
            metrics["validation_loss"] = metrics[f"{rung}/softcap/paloma_macro_loss"]
            metrics["validation_loss_rung"] = float(rung.removeprefix("d"))
            break
    out = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "lad4_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": "", "report": "lad4_report.json"}
    (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(metrics, indent=1, sort_keys=True))
    if "validation_loss" not in metrics:
        sys.exit("no seed-1 softcap ladder result found: nothing to read")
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
