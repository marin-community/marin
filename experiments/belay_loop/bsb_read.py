# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read of belay-wn node bsb (L138): does the no-decay law ball, which rides MuonC's per-slice size path, tie tuned
MuonC + tl-d's schedule at the d512 speedrun (3030 steps, equal data), where end-size matching (bn3 x4, psn) lost?

Cells (index-bsb, ``d512-<label>-s<seed>-n3030.json``, seeds 0-5, GB200, this node's commit):
  ball_l0.2   lbx's law ball, tl-d's anneals, MuonC's LR (x1), cap = 0.5 x kappa*(lambda 0.1) = the law at lambda 0.2
  ball_l0.4   the same at cap 0.35355 x kappa*(lambda 0.1) = the law at lambda 0.4
  muonc_l0.4  the bar: MuonC + tl-d, lambda 0.4, LR x1, aux decay 0.05 (bmt/bm8's pick, L120)
  muonc_l0.2  MuonC + tl-d at lambda 0.2 (secondary: each ball cell's own-lambda partner)

Rule (bnt's, q0150, fixed before any bsb arm ran), Paloma macro loss, differences ball minus bar, paired by seed:
  pick       the ball cell with the lower seed 0-2 mean
  primary    pick - bar on seeds 3-5  -> bsb_ball_pick_minus_muonc_l04_s3_5
  six-seed   pick - bar on seeds 0-5  -> bsb_ball_pick_minus_muonc_l04_6seed
  lead       both <= -0.003 and the one-sided 95% t upper bound of the primary < 0
  tie        both within [-0.003, +0.003];  trail: either > +0.003 (reported as which)
Also: each ball cell - bar on 0-5; ball_l0.2 - muonc_l0.2 and ball_l0.4 - muonc_l0.4 (same-lambda pairs); the
bar against bmt's GB200 values (control); last-50-step train loss gaps (same seed = same batches).
Checks: every ball run's logged per-family caps equal kappa x |U_l| (closed form, eval_shape shapes) within 1%, and
the 50-step smokes' too; cap occupancy at 10% of the run (lawball/w_over_cap_min, frac_slices_on_cap) and each
family's |W|/cap at step 500 from the family norm marks. Mechanism (derived, W&B params/norm every 10 steps): per
slice |W_ball| / |W_bar| at the end and mean over the mid window (30-60%); with equal eta and Muon's fixed |O|, the
per-step angle ratio ball/bar is the inverse (rotation = eta |O| / |W| for both; the ball's projection is radial).

Run: ``env LAD_INDEX=.../index-bsb LAD_WAIT_H=10 ARM_MODULE=experiments.belay_loop.bsb_read bash experiments/belay_loop/arm.sh cpu``
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

from experiments.belay_loop.speedrun_arm import (BASELINE_STEPS, BSB_KAPPA_MULT, LAD_INDEX, SMOKE_INDEX, bsb_labels,
                                                 log, progress, read_json, run_dir)  # fmt: skip

ROOT = "s3://marin-us-east-04a/kaiyuew/research-loop"
SEEDS, PICK, OOS = (0, 1, 2, 3, 4, 5), (0, 1, 2), (3, 4, 5)
LABELS = {cell: label for cell, (_, label, _) in bsb_labels().items()}
BALLS, BAR = ("ball_l0.2", "ball_l0.4"), "muonc_l0.4"
BAND = 0.003
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201)
T95 = (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812, 1.796)
PRIMARY, SIX = "bsb_ball_pick_minus_muonc_l04_s3_5", "bsb_ball_pick_minus_muonc_l04_6seed"
MID, EARLY = (0.30, 0.60), (0.05, 0.15)


def stats(diffs: dict) -> dict:
    d = [diffs[s] for s in sorted(diffs)]
    out: dict = {"n": len(d), "per_seed": {str(s): diffs[s] for s in sorted(diffs)}}
    if d:
        out["mean"] = statistics.fmean(d)
    if len(d) > 1:
        sd, df = statistics.stdev(d), len(d) - 1
        se = sd / math.sqrt(len(d))
        out.update(sd=sd, lo95=out["mean"] - T975[df - 1] * se, hi95=out["mean"] + T975[df - 1] * se,
                   upper95_1s=out["mean"] + T95[df - 1] * se)  # fmt: skip
    return out


def family_shapes() -> dict:
    """family -> (|U_l| per slice, slices) for the Muon-group leaves, from eval_shape (no init)."""
    import equinox as eqx
    import jax
    import numpy as np
    from jax.sharding import AxisType, Mesh
    from levanter.utils.jax_utils import leaf_key_paths

    from experiments.belay_loop.speedrun_arm import build_config, store
    from experiments.grug.fast_track import law_ball
    from experiments.grug.fast_track.model import Transformer

    variant, label, extra = bsb_labels()["ball_l0.2"]
    config, _ = build_config(variant, 0, BASELINE_STEPS, f"bsbread-{label}", f"{store()}/bsbread/{label}", "d512", extra)
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        shapes = jax.eval_shape(lambda: Transformer.init(config.model, key=jax.random.key(0)))
    params = eqx.filter(shapes, lambda x: isinstance(x, jax.ShapeDtypeStruct))
    out: dict = {}
    for name, lab, leaf in zip(jax.tree.leaves(leaf_key_paths(params)), jax.tree.leaves(config.optimizer.create_mask(params)),
                               jax.tree.leaves(params), strict=True):  # fmt: skip
        if lab not in ("muonh", "kda_beta"):
            continue
        fam = law_ball.family(str(name))
        u = law_ball.muon_update_norm(leaf.shape)
        n = int(leaf.shape[0]) if leaf.ndim > 2 else 1
        prev = out.get(fam)
        out[fam] = (u, n + (prev[1] if prev else 0))
        if prev and abs(prev[0] - u) > 1e-9 * u:
            raise RuntimeError(f"family {fam} mixes slice shapes")
    return {"lr_max": float(config.optimizer.learning_rate), "kappa_star_l01": config.optimizer.law_ball_kappa_star,
            "families": out}  # fmt: skip


def cap_check(summary: dict, kappa: float, fams: dict) -> dict:
    """Logged per-family caps (median bound) against kappa |U_l|; |W|/cap per family at step 500 and the end."""
    final = (summary.get("hidden_series") or {}).get("final") or {}
    worst, n = 0.0, 0
    for fam, (u, _) in fams.items():
        logged = final.get(f"lawball/cap/{fam}")
        if logged is None:
            continue
        n += 1
        worst = max(worst, abs(logged / (kappa * u) - 1.0))
    out = {"families_checked": n, "families": len(fams), "max_rel_diff": worst if n else None}
    marks = summary.get("family_norm_marks") or {}
    for mark in ("step500", "end"):
        ratios = {}
        for fam, (u, slices) in fams.items():
            row = (marks.get(fam) or {}).get(mark)
            if row:
                ratios[fam] = row["norm"] / (kappa * u * math.sqrt(slices))  # rms |W|/cap over the family's slices
        if ratios:
            out[f"w_over_cap_rms_{mark}_min"] = min(ratios.values())
            out[f"w_over_cap_rms_{mark}_min_family"] = min(ratios, key=ratios.get)
    m10 = ((summary.get("hidden_series") or {}).get("marks") or {}).get("0.1000") or {}
    for key in ("lawball/w_over_cap_min", "lawball/frac_slices_on_cap", "lawball/occupancy_mean"):
        if key in m10:
            out[f"{key.split('/')[1]}_at_10pct"] = m10[key]
    return out


def wandb_norms(entries: dict) -> dict:
    """(cell, seed) -> {slice: (end |W|, mid-window mean |W|, early-window mean |W|)} from W&B, Muon families only."""
    import wandb

    from experiments.belay_loop.rot_read import read_run

    api = wandb.Api(timeout=120)
    out = {}
    for (cell, s), e in sorted(entries.items()):
        url = e.get("tracking_url") or ""
        if "/runs/" not in url:
            continue
        rec = {"wandb": url.rstrip("/").split("/runs/")[-1], "steps": BASELINE_STEPS, "ledger": e.get("loop_run_id"),
               "label": cell, "seed": s}  # fmt: skip
        try:
            data = read_run(api, rec)
        except Exception as exc:  # noqa: BLE001
            log(f"W&B norms for {cell} s{s} unavailable: {exc!r}")
            continue
        row = {}
        for k, hist in data["slices"].items():
            steps = sorted(hist)

            def window(lo, hi):
                v = [hist[t] for t in steps if lo * BASELINE_STEPS <= t <= hi * BASELINE_STEPS]
                return statistics.fmean(v) if v else None

            row[k] = (hist[steps[-1]], window(*MID), window(*EARLY))
        out[(cell, s)] = row
    return out


def main() -> None:
    if LAD_INDEX.rstrip("/").split("/")[-1] != "index-bsb":
        raise SystemExit(f"LAD_INDEX must be index-bsb, got {LAD_INDEX}")
    log(f"labels {LABELS}")
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "10")) * 3600
    entries: dict = {}
    keys = [(c, s) for c in LABELS for s in SEEDS]
    while True:
        for c, s in keys:
            if (c, s) in entries:
                continue
            url = f"{LAD_INDEX}/d512-{LABELS[c]}-s{s}-n{BASELINE_STEPS}.json"
            try:
                e = read_json(url)
            except Exception as exc:  # noqa: BLE001
                log(f"{url} unreadable now: {exc!r}")
                e = None
            if e and e.get("paloma_macro_loss") is not None and e.get("num_steps") == BASELINE_STEPS:
                entries[(c, s)] = e
        missing = [k for k in keys if k not in entries]
        progress(len(entries) / len(keys), found=len(entries), missing=len(missing))
        if not missing or time.time() > deadline:
            break
        log(f"waiting for {len(missing)} entries: {missing}")
        time.sleep(300)
    for (c, s), e in sorted(entries.items()):
        log(f"{c} s{s}: paloma {e['paloma_macro_loss']:.5f} train50 {e.get('train_loss_last50')} hw {e.get('hardware')} "
            f"run {e.get('loop_run_id')} resumed {e.get('resumed')}")

    hw_check: list = []

    def val(c, s, key="paloma_macro_loss"):
        e = entries.get((c, s))
        return None if e is None else e.get(key)

    def diffs(a, b, seeds, key="paloma_macro_loss") -> dict:
        out = {}
        for s in seeds:
            x, y = val(a, s, key), val(b, s, key)
            if x is None or y is None:
                continue
            ha, hb = entries[(a, s)].get("hardware"), entries[(b, s)].get("hardware")
            if ha != hb:  # L136: same-hardware pairs only
                if key == "paloma_macro_loss":
                    hw_check.append({"seed": s, "a": a, "b": b, "hw": [ha, hb], "diff": x - y})
                continue
            out[s] = x - y
        return out

    def mean_of(c, seeds):
        v = [val(c, s) for s in seeds if val(c, s) is not None]
        return statistics.fmean(v) if len(v) == len(seeds) else None

    pick_means = {c: mean_of(c, PICK) for c in BALLS}
    if any(v is None for v in pick_means.values()):
        raise SystemExit(f"bsb read: a ball cell lacks seeds 0-2 ({pick_means}); missing {missing}; no result")
    pick = min(BALLS, key=lambda c: pick_means[c])
    prim, six = stats(diffs(pick, BAR, OOS)), stats(diffs(pick, BAR, SEEDS))
    if prim.get("n", 0) < 2:
        raise SystemExit(f"bsb read: {prim.get('n')} primary pairs; missing {missing}; no result")
    lead = (prim["mean"] <= -BAND and six.get("mean", 1) <= -BAND and prim.get("upper95_1s", 1) < 0)
    tie = abs(prim["mean"]) <= BAND and abs(six.get("mean", 1)) <= BAND
    verdict = "lead" if lead else "tie" if tie else ("trail" if max(prim["mean"], six.get("mean", 0)) > BAND else "mixed")

    specs = {"pick_vs_bar_s3_5": (pick, BAR, OOS), "pick_vs_bar_6seed": (pick, BAR, SEEDS)}
    for c in BALLS:
        specs[f"{c}_vs_bar_6seed"] = (c, BAR, SEEDS)
        specs[f"{c}_vs_muonc_{c[5:]}_6seed"] = (c, f"muonc_{c[5:]}", SEEDS)  # same-lambda partner
    specs["muonc_l0.2_vs_bar_6seed"] = ("muonc_l0.2", BAR, SEEDS)
    paired = {k: stats(diffs(*v)) for k, v in specs.items()}
    paired_tl = {k: stats(diffs(*v, key="train_loss_last50")) for k, v in specs.items()}

    metrics: dict = {PRIMARY: prim["mean"], SIX: six.get("mean"), "pick_is_l0.4": float(pick == "ball_l0.4"),
                     "verdict_code": {"lead": -1.0, "tie": 0.0, "trail": 1.0, "mixed": 2.0}[verdict],
                     "entries_found": float(len(entries)), "entries_missing": float(len(missing))}  # fmt: skip
    for c in BALLS:
        metrics[f"{c}/mean_s0_2"] = pick_means[c]
    for name, p in paired.items():
        for st in ("mean", "sd", "lo95", "hi95", "upper95_1s", "n"):
            if st in p:
                metrics[f"{name}/{st}"] = float(p[st])
        if "mean" in paired_tl[name]:
            metrics[f"train_last50/{name}/mean"] = paired_tl[name]["mean"]
    for (c, s), e in entries.items():
        metrics[f"loss/{c}/s{s}"] = e["paloma_macro_loss"]
    for c in LABELS:
        if (m := mean_of(c, SEEDS)) is not None:
            metrics[f"{c}/mean_s0_5"] = m
    # control: the bar against bmt's GB200 values (index-bmt), same seeds
    bmt_diffs = {}
    for s in SEEDS:
        try:
            ref = read_json(f"{ROOT}/index-bmt/d512-{LABELS[BAR]}-s{s}-n{BASELINE_STEPS}.json")
        except Exception as exc:  # noqa: BLE001
            log(f"bmt bar s{s} unreadable: {exc!r}")
            continue
        if ref and val(BAR, s) is not None and ref.get("hardware") == entries[(BAR, s)].get("hardware"):
            bmt_diffs[s] = val(BAR, s) - ref["paloma_macro_loss"]
    if bmt_diffs:
        ctl = stats(bmt_diffs)
        metrics.update({f"control_bar_minus_bmt/{k}": float(v) for k, v in ctl.items() if k != "per_seed"})
    metrics["validation_loss"] = metrics.get(f"{pick}/mean_s0_5") or prim["mean"]

    state: dict = {"pick": pick, "hardware": {f"{c}/s{s}": e.get("hardware") for (c, s), e in entries.items()},
                   "hardware_check_pairs": hw_check}  # fmt: skip
    try:
        shp = family_shapes()
        fams = shp["families"]
        state["lr_max"], state["kappa_star_l01"] = shp["lr_max"], shp["kappa_star_l01"]
        for c in BALLS:
            kappa = BSB_KAPPA_MULT[float(c[6:])] * shp["kappa_star_l01"]
            state[f"{c}/cap_in_U"] = kappa
            checks = [cap_check(entries[(c, s)], kappa, fams) for s in SEEDS if (c, s) in entries]
            diffs_ = [ck["max_rel_diff"] for ck in checks if ck["max_rel_diff"] is not None]
            if diffs_:
                metrics[f"{c}/cap_max_rel_diff"] = max(diffs_)
            for key in ("w_over_cap_rms_step500_min", "w_over_cap_rms_end_min", "w_over_cap_min_at_10pct",
                        "frac_slices_on_cap_at_10pct", "occupancy_mean_at_10pct"):  # fmt: skip
                vals = [ck[key] for ck in checks if key in ck]
                if vals:
                    metrics[f"{c}/{key}"] = min(vals) if "min" in key or "frac" in key else statistics.fmean(vals)
            state[f"{c}/cap_checks"] = checks
            try:
                sm = read_json(f"{SMOKE_INDEX}/d512-{LABELS[c]}-s0-n{BASELINE_STEPS}-smoke50-a1.json")
                ck = cap_check(sm, kappa, fams)
                metrics[f"{c}/smoke_cap_max_rel_diff"] = ck["max_rel_diff"]
                final = (sm.get("hidden_series") or {}).get("final") or {}
                metrics[f"{c}/smoke_frac_slices_on_cap"] = final.get("lawball/frac_slices_on_cap")
            except Exception as exc:  # noqa: BLE001
                log(f"smoke entry for {c} unreadable: {exc!r}")
    except Exception as exc:  # noqa: BLE001
        log(f"cap check failed (scores unaffected): {exc!r}")
        state["cap_check_error"] = repr(exc)

    # per-slice size: end and mid-window |W| ratios ball / bar (and / muonc_l0.2), and derived rotation ratios
    try:
        norms = wandb_norms(entries)
        for c in (*BALLS, "muonc_l0.2"):
            for ref in (BAR, "muonc_l0.2"):
                if c == ref:
                    continue
                per = {"end": [], "mid": [], "early": []}
                fam_end: dict = {}
                for s in SEEDS:
                    a, b = norms.get((c, s)), norms.get((ref, s))
                    if not a or not b:
                        continue
                    common = [k for k in a if k in b]
                    for i, w in enumerate(("end", "mid", "early")):
                        r = [a[k][i] / b[k][i] for k in common if a[k][i] and b[k][i]]
                        if r:
                            per[w].append(statistics.median(r))
                    for k in common:
                        fam_end.setdefault(k, []).append(a[k][0] / b[k][0])
                for w, v in per.items():
                    if v:
                        state[f"weight_matrix_norm_ratio/{c}_over_{ref}/{w}_median"] = statistics.fmean(v)
                        # rotation per step = eta |O| / |W| for both, same eta: angle ratio is the inverse size ratio
                        state[f"effective_angular_step_ratio/{c}_over_{ref}/{w}"] = 1.0 / statistics.fmean(v)
                if fam_end:
                    vals = [statistics.fmean(v) for v in fam_end.values()]
                    state[f"weight_matrix_norm_ratio/{c}_over_{ref}/end_slice_min"] = min(vals)
                    state[f"weight_matrix_norm_ratio/{c}_over_{ref}/end_slice_max"] = max(vals)
                    state[f"weight_row_norm_note"] = "per-row norms are not logged; slice Frobenius norms only"
                    if ref == BAR:
                        metrics[f"{c}/end_norm_over_bar_median"] = state[
                            f"weight_matrix_norm_ratio/{c}_over_{ref}/end_median"] if per["end"] else None
                        if per["mid"]:
                            metrics[f"{c}/mid_angle_over_bar"] = 1.0 / statistics.fmean(per["mid"])
    except Exception as exc:  # noqa: BLE001
        log(f"W&B norm read failed (scores unaffected): {exc!r}")
        state["wandb_norm_error"] = repr(exc)
    for c in LABELS:
        rows = [entries[(c, s)] for s in SEEDS if (c, s) in entries]
        if tps := [r["tokens_per_second"] for r in rows if r.get("tokens_per_second")]:
            state[f"{c}/tokens_per_second"] = statistics.fmean(tps)
        if rows:
            state[f"{c}/validation_loss"] = statistics.fmean(r["paloma_macro_loss"] for r in rows)

    urls = [entries[k].get("tracking_url") for k in sorted(entries)]
    result = {"metrics": {k: v for k, v in metrics.items() if v is not None}, "state": state, "cost": 0.0,
              "tracking_url": urls[0] if urls else "", "verdict": verdict, "paired": paired,
              "paired_train_last50": paired_tl, "missing": [list(k) for k in missing], "tracking_urls": urls}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    print(json.dumps(result, indent=1, sort_keys=True, default=str))
    log(f"pick {pick} (s0-2 {pick_means}); primary s3-5 {prim['mean']:+.5f} (1-sided upper "
        f"{prim.get('upper95_1s', float('nan')):+.5f}); six-seed {six.get('mean', float('nan')):+.5f}: {verdict}; "
        f"missing {len(missing)}; hw-check pairs {len(hw_check)}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
