# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node uhs2 (L143/L144, w0012): the unnormalized hyperball (UH) against tuned MuonC at the d512 speedrun.

UH (``experiments/grug/fast_track/unnorm_hyperball.py``): every Muon matrix takes MuonH's relative step
-eta_t |W| O/|O| (eta_t MuonH's group LR, tl-d-annealed in the schedule cells) with no rescale to the sphere, plus
MuonC-form (lambda_t = lambda lr'_t / lr_max) or MuonW-form (constant lambda) decay -eta_t lambda_t W. Head and Adam
groups are the MuonC bar's AdamW (head x1, aux decay 0.05), tl-d's head anneal in the schedule cells.

Commands (``ARM_MODULE=experiments.belay_loop.uhs2 bash experiments/belay_loop/arm.sh <gpu|cpu> <command>``):
  smoke   GPU: the config check, then short runs on the full 3030-step schedule (no eval, no checkpoints): UH +
          MuonC-form at lambda 0 and at lambda_eq(formula), UH + MuonW-form at lambda_eq(formula) (300 steps each,
          step stats every 10), plain UH + MuonW-form (50 steps) and the MuonC + tl-d bar with step stats (100 steps).
          Checks: UH's logged matrix LR equals MuonH's schedule (built from the muonh-tld / control configs) within
          1% at every read, kda_beta at exactly 2x; |direction part of the step| / |W| = eta within 1% on every
          slice; no projection (the norm drifts at lambda 0); decay coefficient eta lambda_t in each form. Measures
          the lambda = 0 drift per family over steps 30-300 and lambda_eq from it.
  read    CPU: the node's read from ``LAD_INDEX`` (index-uhs2) with the cells in ``uhs2_cells.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

from experiments.belay_loop.speedrun_arm import (BASELINE_STEPS, LAD_INDEX, build_config, check_recipe_assumptions,
                                                 ladder_label, log, progress, read_json, run_dir, store, tld_start,
                                                 train_child, write_json, write_result)  # fmt: skip

CELLS_FILE = Path(__file__).with_name("uhs2_cells.json")
AUX_WD = 0.05
ANNEAL = ("head_anneal_power", "matrix_anneal_power", "matrix_anneal_start", "matrix_anneal_continuous")
SMOKE_STEPS = 300
SMOKE_EVERY = 10
DRIFT_FROM = 30  # end of the 1% warmup


def _differs(a, b) -> set:
    return {f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}


def config_check(lam_probe: float = 0.01) -> dict:
    """Every cell kind as its arms build it. UH differs from the same-schedule MuonC bar only in ``muonw_uh``, the decay
    value and (MuonW form) ``muonc``; the bars with step stats only in ``muon_step_stats``; MuonH + tl-d differs from
    the recipe's MuonH only in the anneal fields; MuonH's peak LR equals UH's / MuonC's matrix peak LR (x1)."""
    steps = BASELINE_STEPS

    def build(variant, lam=0.4, stats=False):
        label, extra = ladder_label(variant, 1.0, lam, AUX_WD, steps)
        if stats:
            extra += ("muon_step_stats=true",)
        cfg, _ = build_config(variant, 0, steps, f"checkuhs2-{label}", f"{store()}/checkuhs2/{label}", "d512", extra)
        check_recipe_assumptions(cfg)
        return label, cfg

    built = {
        "muonc_tld": build("muonc-tld", 0.4, True), "muonc": build("muonc", 0.4, True),
        "muonc_tld_nostats": build("muonc-tld", 0.4, False),
        "uhc_tld": build("uhc-tld", lam_probe), "uhw_tld": build("uhw-tld", lam_probe),
        "uhc": build("uhc", lam_probe), "uhw": build("uhw", lam_probe),
        "muonh_tld": build("muonh-tld"), "muonh": build("control"),
    }  # fmt: skip
    out: dict = {"cells": {k: v[0] for k, v in built.items()}}
    bar = built["muonc_tld"][1]
    for name, (_, cfg) in built.items():
        t, tb = cfg.trainer.trainer, bar.trainer.trainer
        if not (cfg.model == bar.model and t.train_batch_size == tb.train_batch_size and t.num_train_steps == steps
                and sorted(cfg.data.components) == sorted(bar.data.components)):  # fmt: skip
            raise RuntimeError(f"uhs2 {name} changes the model, batch, steps or data")
    o = {k: v[1].optimizer for k, v in built.items()}
    want = {
        ("uhc_tld", "muonc_tld"): {"muonw_uh", "muonw_matrix_weight_decay"},
        ("uhw_tld", "muonc_tld"): {"muonw_uh", "muonw_matrix_weight_decay", "muonc"},
        ("uhc", "muonc"): {"muonw_uh", "muonw_matrix_weight_decay"},
        ("uhw", "muonc"): {"muonw_uh", "muonw_matrix_weight_decay", "muonc"},
        ("muonc_tld", "muonc_tld_nostats"): {"muon_step_stats"},
    }
    for (a, b), fields in want.items():
        got = _differs(o[a], o[b])
        if got != fields:
            raise RuntimeError(f"uhs2: {a} vs {b} differ in {got}, expected {fields}")
    got = _differs(o["muonh_tld"], o["muonh"])
    if not got or not got <= set(ANNEAL):
        raise RuntimeError(f"uhs2: muonh-tld vs control differ in {got}")
    for name in ("uhc_tld", "uhw_tld", "muonc_tld", "muonh_tld"):
        if o[name].matrix_anneal_start != tld_start(steps) or o[name].head_anneal_power != 2.0:
            raise RuntimeError(f"uhs2: {name} lacks tl-d's anneals")
    for name in ("uhc", "uhw", "muonc", "muonh"):
        if o[name].anneal_on:
            raise RuntimeError(f"uhs2: {name} has anneals on")
    lrs = {name: float(opt.learning_rate) for name, opt in o.items()}
    if len(set(lrs.values())) != 1:
        raise RuntimeError(f"uhs2: peak matrix LRs differ: {lrs}")
    for name in ("uhc_tld", "uhw_tld", "uhc", "uhw"):
        opt = o[name]
        if not (opt.muonw and opt.muonw_uh and opt.muon_step_stats and opt.muonw_lr_mult == 1.0
                and opt.muonw_head_lr_mult == 1.0 and opt.muonw_aux_weight_decay == AUX_WD):  # fmt: skip
            raise RuntimeError(f"uhs2: {name} is not UH on MuonC's head and fallbacks")
    out.update(lr_max=lrs["muonc_tld"], anneal_start=tld_start(steps), muonh_decay_power=o["muonh"].muonh_decay_power,
               warmup=o["muonh"].warmup, min_lr_ratio=o["muonh"].min_lr_ratio)  # fmt: skip
    out["muonh_tld_vs_control"] = sorted(got)
    return out


def muonh_angle_schedules():
    """MuonH's matrix LR at each step, from the recipe's MuonH configs (independent of the UH code path)."""
    from experiments.grug.fast_track.optimizer import power_anneal_schedule

    steps = BASELINE_STEPS
    out = {}
    for name, variant in (("tld", "muonh-tld"), ("plain", "control")):
        label, extra = ladder_label(variant, 1.0, 0.4, AUX_WD, steps)
        cfg, _ = build_config(variant, 0, steps, f"checkuhs2-sched-{label}", f"{store()}/checkuhs2/sched-{label}", "d512",
                              extra)  # fmt: skip
        opt = cfg.optimizer
        lr = opt.muonh_schedule(steps)
        peak = float(opt.learning_rate)
        if opt.anneal_on:
            fn = power_anneal_schedule(lr, peak, opt.matrix_anneal_power, opt.matrix_anneal_start,
                                       opt.matrix_anneal_continuous)  # fmt: skip
        else:
            fn = lr
        out[name] = (fn, peak)
    return out


def _series(summary, key) -> dict:
    return {int(s): float(v) for s, v in ((summary.get("series_full") or {}).get(key) or {}).items()}


def unit_check() -> dict:
    """CPU, tiny arrays: UH at lambda 0 plus MuonH's rescale reproduces MuonH's own update (same grads, same Muon
    state), UH's direction step is eta |W| per slice, the decay term is -eta lambda W, and the logged stats match
    their closed forms. Raises on failure."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from experiments.grug.fast_track.optimizer import scale_with_grug_muonh
    from experiments.grug.fast_track.unnorm_hyperball import muon_matrix_step

    k = jax.random.split(jax.random.key(0), 4)
    params = {"a": jax.random.normal(k[0], (24, 40)) * 0.3, "b": jax.random.normal(k[1], (3, 32, 16)) * 0.2}
    grads = {"a": jax.random.normal(k[2], (24, 40)), "b": jax.random.normal(k[3], (3, 32, 16))}
    lr, wd = 0.02, 0.5
    kw = dict(momentum=0.95, nesterov=True, steps=5, muon_eps=1e-8, coefficient_type="quintic")
    h = scale_with_grug_muonh(learning_rate=lr, pre_norm="none", **kw)
    u0 = muon_matrix_step(learning_rate=lr, weight_decay=0.0, unnormalized_hyperball=True, **kw)
    ud = muon_matrix_step(learning_rate=lr, weight_decay=wd, unnormalized_hyperball=True, **kw)
    upd_h, _ = h.update(grads, h.init(params), params)
    upd_0, st0 = u0.update(grads, u0.init(params), params)
    upd_d, _ = ud.update(grads, ud.init(params), params)
    out = {}
    for name, p in params.items():
        axes = (0, 1) if p.ndim == 2 else tuple(range(1, p.ndim))
        n = lambda x: np.sqrt(np.sum(np.square(np.asarray(x, np.float64)), axis=axes, keepdims=True))  # noqa: E731
        w = np.asarray(p, np.float64)
        new = w + np.asarray(upd_0[name], np.float64)
        rescaled = new / n(new) * n(w) - w
        out[f"{name}/uh_rescaled_vs_muonh"] = float(np.max(np.abs(rescaled - np.asarray(upd_h[name]))) /
                                                   np.max(np.abs(np.asarray(upd_h[name]))))  # fmt: skip
        out[f"{name}/dir_rel_over_lr"] = float(np.max(np.abs(n(upd_0[name]) / n(w) / lr - 1.0)))
        decay = np.asarray(upd_d[name], np.float64) - np.asarray(upd_0[name], np.float64)
        out[f"{name}/decay_vs_formula"] = float(np.max(np.abs(decay + lr * wd * w)) / np.max(np.abs(lr * wd * w)))
        growth = np.asarray(st0.growth[name], np.float64)
        out[f"{name}/growth_vs_exact"] = float(np.max(np.abs(growth - (n(new) / n(w) - 1.0))))
        c = np.asarray(st0.align[name], np.float64)
        out[f"{name}/growth_vs_alignment_law"] = float(np.max(np.abs(n(new) / n(w) - np.sqrt(1 + lr**2 - 2 * lr * c))))
        ang = np.asarray(st0.angle[name], np.float64)
        cos = np.sum(w * new, axis=axes, keepdims=True) / (n(w) * n(new))
        out[f"{name}/angle_vs_exact"] = float(np.max(np.abs(ang - np.arccos(np.clip(cos, -1, 1)))))
    bad = {k: v for k, v in out.items() if v > (1e-5 if "growth" in k else 1e-4)}
    if bad:
        raise RuntimeError(f"uhs2 unit check failed: {bad}")
    return out


def smoke(args) -> None:
    import jax

    # The parent only builds configs and evaluates schedules; the training children (own processes, env unchanged)
    # hold the GPUs. Keep this process's JAX on CPU so it never preallocates GPU memory.
    jax.config.update("jax_platforms", "cpu")
    os.environ["LOOP_HIDDEN_NORM_EVERY"] = str(SMOKE_EVERY)
    os.environ.setdefault("MARIN_PREFIX", "s3://marin-us-east-02a/marin")
    unit = unit_check()
    log(f"unit check passed: {unit}")
    check = config_check()
    check["unit"] = unit
    lr_max = check["lr_max"]
    lam_f = lr_max / 2.0  # formula: lambda_eq lr_max = eta_peak^2 / 2 with eta_peak = lr_max (muonh group)
    log(f"config check passed: {check}; lambda_eq(formula) {lam_f:.6g}")
    sched = muonh_angle_schedules()
    tables = {k: [float(fn(t)) for t in range(SMOKE_STEPS + 2)] for k, (fn, _) in sched.items()}
    runs = {
        "uhc_tld_l0": ("uhc-tld", 0.0, SMOKE_STEPS),
        "uhc_tld_lf": ("uhc-tld", lam_f, SMOKE_STEPS),
        "uhw_tld_lf": ("uhw-tld", lam_f, SMOKE_STEPS),
        "uhw_lf": ("uhw", lam_f, 50),
        "muonc_tld_l04_stats": ("muonc-tld", 0.4, 100),
    }
    summaries = {}
    for i, (name, (variant, lam, stop)) in enumerate(runs.items()):
        label, extra = ladder_label(variant, 1.0, lam, AUX_WD, BASELINE_STEPS)
        if variant == "muonc-tld":
            extra += ("muon_step_stats=true",)
        tag = f"uhs2smoke-d512-{label}-s0-stop{stop}"
        if getattr(args, "analyze_only", False):
            summaries[name] = read_json(f"{LAD_INDEX}-smoke/{tag}.json")
            if summaries[name] is None:
                raise SystemExit(f"--analyze-only: no smoke summary {tag}")
            continue
        summaries[name] = train_child(variant, 0, BASELINE_STEPS, tag, i / len(runs), 1 / len(runs), extra_opt=extra,
                                      stop_after=stop)  # fmt: skip
        write_json(f"{LAD_INDEX}-smoke/{tag}.json", summaries[name])
    metrics: dict = {"lr_max": lr_max, "lambda_eq_formula_muonh": lam_f, "lambda_eq_formula_kda_beta": lr_max,
                     "eta_peak_muonh": lr_max, "eta_peak_kda_beta": 2 * lr_max}  # fmt: skip
    state: dict = {"config_check": check}
    failures = []

    # (1) eta = MuonH's matrix LR at every read (muonh exact schedule; kda_beta 2x), and dir_rel / eta per slice.
    for name, (variant, lam, stop) in runs.items():
        if not variant.startswith("uh"):
            continue
        fn = tables["tld" if variant.endswith("tld") else "plain"].__getitem__
        etas = _series(summaries[name], "muonstep/eta/muonh")
        kdas = _series(summaries[name], "muonstep/eta/kda_beta")
        if not etas:
            failures.append(f"{name}: no muonstep/eta rows logged")
            continue
        best = None
        for off in (-1, 0, 1):
            ref = {s: float(fn(max(s + off, 0))) for s in etas}
            dev = max(abs(v / ref[s] - 1.0) if ref[s] > 0 else abs(v) / lr_max for s, v in etas.items())
            if best is None or dev < best[1]:
                best = (off, dev)
        metrics[f"{name}/eta_vs_muonh_max_rel_dev"] = best[1]
        metrics[f"{name}/eta_step_offset"] = float(best[0])
        if kdas:
            metrics[f"{name}/kda_over_muonh_eta_max_dev"] = max(abs(kdas[s] / etas[s] / 2.0 - 1.0) for s in kdas if etas.get(s))
        dr = [v for key in ("muonstep/dir_rel_over_eta_maxdev/muonh", "muonstep/dir_rel_over_eta_maxdev/kda_beta")
              for v in _series(summaries[name], key).values()]  # fmt: skip
        metrics[f"{name}/dir_rel_over_eta_max_dev"] = max(dr) if dr else None
        if best[1] > 0.01 or not dr or max(dr) > 0.01 or metrics.get(f"{name}/kda_over_muonh_eta_max_dev", 0) > 0.01:
            failures.append(f"{name}: step size check failed ({best}, dir_rel {max(dr) if dr else None})")
        # (3) decay coefficient eta lambda_t in each form
        decays = _series(summaries[name], "muonstep/decay/muonh")
        worst = 0.0
        for s, d in decays.items():
            eta = etas.get(s)
            if eta is None:
                continue
            expect = eta * lam * (eta / lr_max if variant.startswith("uhc") else 1.0)
            worst = max(worst, abs(d - expect) / max(abs(expect), 1e-30) if expect else abs(d))
        metrics[f"{name}/decay_max_rel_dev"] = worst
        if worst > 1e-3:
            failures.append(f"{name}: decay coefficient off by {worst}")
    # the bar's decay too (MuonC form at 0.4) and its step stats are present
    bar = summaries["muonc_tld_l04_stats"]
    etas, decays = _series(bar, "muonstep/eta/muonh"), _series(bar, "muonstep/decay/muonh")
    if not etas:
        failures.append("muonc bar: no step stats logged")
    else:
        metrics["muonc_bar/decay_max_rel_dev"] = max(abs(decays[s] - etas[s] * 0.4 * etas[s] / lr_max)
                                                     / (etas[s] * 0.4 * etas[s] / lr_max) for s in decays if etas.get(s))
        for key in ("angle_median", "align_median", "growth_median"):
            v = _series(bar, f"muonstep/{key}")
            if v:
                metrics[f"muonc_bar/{key}_last"] = v[max(v)]

    # (2) no projection: norms move at lambda 0; (4) the drift and lambda_eq from it, per family, steps 30-300.
    a = summaries["uhc_tld_l0"]
    fn = tables["tld"].__getitem__
    tot = _series(a, "hidden/norm_total")
    if len(tot) < 3:
        failures.append("uhc_tld_l0: hidden-norm rows missing")
    else:
        steps_ = sorted(tot)
        metrics["l0/norm_total_ratio_end_over_start"] = tot[steps_[-1]] / tot[steps_[0]]
        if abs(metrics["l0/norm_total_ratio_end_over_start"] - 1.0) < 1e-4:
            failures.append("uhc_tld_l0: the norm did not move (projection still on?)")
    fam_keys = [k for k in (a.get("series_full") or {}) if k.startswith("hidden/norm/")]
    rows = {}
    for key in fam_keys + ["hidden/norm_total"]:
        ser = _series(a, key)
        ss = [s for s in sorted(ser) if s >= DRIFT_FROM]
        if len(ss) < 2:
            continue
        s0, s1 = ss[0], ss[-1]
        g = (math.log(ser[s1]) - math.log(ser[s0])) / (s1 - s0)  # mean per-step log growth
        kda = "w_beta" in key
        mult = 2.0 if kda else 1.0
        etas_w = [mult * float(fn(t)) for t in range(s0, s1)]
        unit = statistics.fmean(e * (e / mult) / lr_max for e in etas_w)  # MuonC-form decay per step per unit lambda
        g_formula = statistics.fmean(e * e / 2.0 for e in etas_w)
        rows[key.removeprefix("hidden/norm/")] = {
            "g_per_step": g, "g_formula": g_formula, "lambda_eq": g / unit, "kda_beta": kda,
            "implied_alignment": (g_formula - g) / statistics.fmean(etas_w),
            "norm_ratio": ser[s1] / ser[s0], "steps": [s0, s1],
        }  # fmt: skip
    state["l0_drift_by_family"] = rows
    fams = {k: v for k, v in rows.items() if k != "hidden/norm_total" and not v["kda_beta"]}
    if fams:
        lams = sorted(v["lambda_eq"] for v in fams.values())
        metrics["lambda_eq_measured_family_median"] = statistics.median(lams)
        metrics["lambda_eq_measured_family_q25"] = lams[len(lams) // 4]
        metrics["lambda_eq_measured_family_q75"] = lams[(3 * len(lams)) // 4]
        metrics["lambda_eq_measured_family_min"], metrics["lambda_eq_measured_family_max"] = lams[0], lams[-1]
        metrics["implied_alignment_family_median"] = statistics.median(v["implied_alignment"] for v in fams.values())
    if "hidden/norm_total" in rows:
        metrics["lambda_eq_measured_total"] = rows["hidden/norm_total"]["lambda_eq"]
        metrics["g_per_step_total"] = rows["hidden/norm_total"]["g_per_step"]
        metrics["g_formula_total"] = rows["hidden/norm_total"]["g_formula"]
    for k in ("align_median", "angle_median", "growth_median", "radial_median", "tangent_median"):
        v = _series(a, f"muonstep/{k}")
        if v:
            metrics[f"l0/{k}_mean_from{DRIFT_FROM}"] = statistics.fmean(x for s, x in v.items() if s >= DRIFT_FROM)
    # lambda_f runs: drift there (should be about the lambda 0 drift minus lambda_f x unit)
    for name in ("uhc_tld_lf", "uhw_tld_lf"):
        ser = _series(summaries[name], "hidden/norm_total")
        ss = [s for s in sorted(ser) if s >= DRIFT_FROM]
        if len(ss) >= 2:
            metrics[f"{name}/g_per_step_total"] = (math.log(ser[ss[-1]]) - math.log(ser[ss[0]])) / (ss[-1] - ss[0])
    for name, sm in summaries.items():
        metrics[f"{name}/step_time_s"] = sm.get("step_time_s")
        metrics[f"{name}/train_loss_last"] = sm.get("train_loss_final")
        state[f"{name}/tracking_url"] = sm.get("tracking_url")
    metrics["checks_passed"] = float(not failures)
    metrics["tokens_per_second"] = summaries["uhc_tld_l0"].get("tokens_per_second")
    state["failures"] = failures
    state["validation_loss"] = None
    write_json(f"{LAD_INDEX}-smoke/uhs2-smoke-result.json", {"metrics": metrics, "state": state})
    write_result(metrics, state, summaries["uhc_tld_l0"]["tracking_url"], {"runs": list(runs)})
    if failures:
        log(f"uhs2 smoke FAILED: {failures}")
        raise SystemExit(1)
    log("uhs2 smoke passed")


# ---------------------------------------------------------------- read


SEEDS, PICK, OOS = (0, 1, 2, 3, 4, 5), (0, 1, 2), (3, 4, 5)
BAND = 0.003
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201)
T95 = (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812, 1.796)
MID = (0.30, 0.60)


def loss_of(entry) -> float | None:
    """Paloma macro loss of a finished index entry; a diverged run (NaN or inf) counts as +inf, not as missing."""
    if not entry or entry.get("num_steps") != BASELINE_STEPS or entry.get("last_step") is None:
        return None
    v = entry.get("paloma_macro_loss")
    if v is None:
        return math.inf if entry.get("train_loss_final") is not None and not math.isfinite(entry["train_loss_final"]) else None
    v = float(v)
    return v if math.isfinite(v) else math.inf


def load_cells() -> dict:
    """cell -> {variant, lam, form, sched, role, mult, label}; role grid / ext / bar."""
    cells = json.loads(CELLS_FILE.read_text())["cells"]
    for c in cells.values():
        c["label"] = ladder_label(c["variant"], 1.0, c["lam"], AUX_WD, BASELINE_STEPS)[0]
    return cells


def stats(diffs: dict) -> dict:
    d = [diffs[s] for s in sorted(diffs)]
    out: dict = {"n": len(d), "per_seed": {str(s): diffs[s] for s in sorted(diffs)}}
    if d:
        out["mean"] = statistics.fmean(d)
    if len(d) > 1 and all(math.isfinite(x) for x in d):
        sd, df = statistics.stdev(d), len(d) - 1
        se = sd / math.sqrt(len(d))
        out.update(sd=sd, lo95=out["mean"] - T975[df - 1] * se, hi95=out["mean"] + T975[df - 1] * se,
                   upper95_1s=out["mean"] + T95[df - 1] * se)  # fmt: skip
    return out


def mid_mean(entry: dict, key: str) -> float | None:
    ser = (entry.get("muonstep_series") or {}).get(key) or {}
    v = [x for s, x in ser.items() if MID[0] * BASELINE_STEPS <= int(s) <= MID[1] * BASELINE_STEPS]
    return statistics.fmean(v) if v else None


def end_norm_total(entry: dict) -> float | None:
    return ((entry.get("hidden_series") or {}).get("final") or {}).get("hidden/norm_total")


def slice_ratio_median(a: dict, b: dict) -> float | None:
    na, nb = a.get("param_norms_last") or {}, b.get("param_norms_last") or {}
    r = [na[k] / nb[k] for k in na if k in nb and nb[k]]
    return statistics.median(r) if r else None


def read(args) -> None:
    if LAD_INDEX.rstrip("/").split("/")[-1] != "index-uhs2":
        raise SystemExit(f"LAD_INDEX must be index-uhs2, got {LAD_INDEX}")
    cells = load_cells()
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "6")) * 3600
    need = [(c, s) for c, d in cells.items() for s in (SEEDS if d["role"] == "bar" else PICK) if d["role"] != "ext"]
    optional = [(c, s) for c, d in cells.items() for s in SEEDS if (c, s) not in need]
    entries: dict = {}
    while True:
        for c, s in need + optional:
            if (c, s) in entries:
                continue
            try:
                e = read_json(f"{LAD_INDEX}/d512-{cells[c]['label']}-s{s}-n{BASELINE_STEPS}.json")
            except Exception as exc:  # noqa: BLE001
                log(f"{c} s{s} unreadable now: {exc!r}")
                e = None
            if (v := loss_of(e)) is not None:
                entries[(c, s)] = {**e, "paloma_macro_loss": v}
        missing = [k for k in need if k not in entries]
        progress(len(entries) / max(len(need), 1), found=len(entries), missing=len(missing))
        if not missing or time.time() > deadline:
            break
        log(f"waiting for {len(missing)} entries: {missing[:12]}")
        time.sleep(300)
    if missing:
        raise SystemExit(f"uhs2 read: {len(missing)} required entries missing: {missing}; no result")

    def mean0(c):
        v = [entries.get((c, s), {}).get("paloma_macro_loss") for s in PICK]
        return statistics.fmean(v) if all(x is not None for x in v) else None

    # the pick arms train each (form, schedule)'s pick on seeds 3-5; wait for those too
    try:
        want = sorted({(pick_cell(cells, k, mean0)[0], s) for k in ("uhc_plain", "uhw_plain", "uhc_tld", "uhw_tld")
                       for s in OOS})  # fmt: skip
    except RuntimeError as exc:
        raise SystemExit(f"uhs2 read: a pick needs an extension cell that has no seed 0-2 result: {exc}; no result")
    while True:
        for c, s in want:
            if (c, s) in entries:
                continue
            try:
                e = read_json(f"{LAD_INDEX}/d512-{cells[c]['label']}-s{s}-n{BASELINE_STEPS}.json")
            except Exception as exc:  # noqa: BLE001
                log(f"{c} s{s} unreadable now: {exc!r}")
                e = None
            if (v := loss_of(e)) is not None:
                entries[(c, s)] = {**e, "paloma_macro_loss": v}
        left = [k for k in want if k not in entries]
        if not left or time.time() > deadline:
            break
        log(f"waiting for {len(left)} pick entries on seeds 3-5: {left}")
        time.sleep(300)
    if left:
        raise SystemExit(f"uhs2 read: the picks' seeds 3-5 are missing {left}; no result")
    hw_pairs: list = []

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
                hw_pairs.append({"seed": s, "a": a, "b": b, "hw": [ha, hb], "diff": x - y})
                continue
            out[s] = x - y
        return out

    def mean_of(c, seeds):
        v = [val(c, s) for s in seeds]
        return statistics.fmean(v) if all(x is not None for x in v) else None

    metrics: dict = {}
    state: dict = {"cells": cells}
    picks: dict = {}
    for sched in ("plain", "tld"):
        bars_c = [c for c, d in cells.items() if d["role"] == "bar" and d["form"] == "muonc" and d["sched"] == sched]
        bar_means = {c: mean_of(c, PICK) for c in bars_c}
        best_bar = min(bar_means, key=bar_means.get)
        state[f"{sched}/better_muonc_on_s0_2"] = best_bar
        muonh = next(c for c, d in cells.items() if d["role"] == "bar" and d["form"] == "muonh" and d["sched"] == sched)
        for form in ("uhc", "uhw"):
            key = f"{form}_{sched}"
            pick, note = pick_cell(cells, key, lambda c: mean_of(c, PICK))
            grid = [c for c, d in cells.items() if d["role"] in ("grid", "ext") and d["form"] == form and d["sched"] == sched]
            ext = {}
            picks[key] = {"cell": pick, "lam": cells[pick]["lam"], "mult": cells[pick]["mult"], "note": note,
                          "mean_s0_2": mean_of(pick, PICK), "vs_bar": best_bar}  # fmt: skip
            for c in grid + list(ext.values()):
                m = mean_of(c, PICK)
                if m is not None:
                    metrics[f"{c}/mean_s0_2"] = m
                    metrics[f"{c}/minus_{best_bar}_s0_2"] = stats(diffs(c, best_bar, PICK)).get("mean")
                    metrics[f"{c}/minus_{muonh}_s0_2"] = stats(diffs(c, muonh, PICK)).get("mean")
            prim = stats(diffs(pick, best_bar, OOS))
            six = stats(diffs(pick, best_bar, SEEDS))
            if prim.get("n", 0) >= 2:
                metrics[f"{key}/pick_minus_muonc_s3_5"] = prim["mean"]
                metrics[f"{key}/pick_minus_muonc_s3_5_upper95_1s"] = prim.get("upper95_1s")
                metrics[f"{key}/pick_minus_muonc_6seed"] = six.get("mean")
                metrics[f"{key}/pick_minus_muonh_s3_5"] = stats(diffs(pick, muonh, OOS)).get("mean")
                tl = stats(diffs(pick, best_bar, SEEDS, "train_loss_last50"))
                metrics[f"{key}/pick_minus_muonc_train_last50_6seed"] = tl.get("mean")
                beats = prim["mean"] <= -BAND and six.get("mean", 1) <= -BAND and prim.get("upper95_1s", 1) < 0
                metrics[f"{key}/beats_muonc"] = float(beats)
                state[f"{key}/paired_s3_5"], state[f"{key}/paired_6seed"] = prim, six
        for c in bars_c + [muonh]:
            if (m := mean_of(c, SEEDS)) is not None:
                metrics[f"{c}/mean_s0_5"] = m
            metrics[f"{c}/mean_s0_2"] = mean_of(c, PICK)
        if len(bars_c) == 2:
            metrics[f"{sched}/muonc_l0.2_minus_l0.4_6seed"] = stats(diffs(*sorted(bars_c), SEEDS)).get("mean")
        metrics[f"{sched}/muonh_minus_better_muonc_6seed"] = stats(diffs(muonh, best_bar, SEEDS)).get("mean")
    # the node's prediction metric: the better tl-d pick (seeds 0-2) minus the better MuonC + tl-d cell, seeds 3-5
    tld = [k for k in ("uhc_tld", "uhw_tld") if k in picks]
    best = min(tld, key=lambda k: picks[k]["mean_s0_2"])
    state["best_tld_pick"] = best
    if f"{best}/pick_minus_muonc_s3_5" in metrics:
        metrics["uhs_best_pick_with_tld_minus_muonc_tld_s3_5"] = metrics[f"{best}/pick_minus_muonc_s3_5"]
        metrics["uhs_best_pick_with_tld_minus_muonc_tld_6seed"] = metrics[f"{best}/pick_minus_muonc_6seed"]
        metrics["phase"] = 2.0
    else:
        metrics["phase"] = 1.0  # seeds 3-5 of the picks not run yet: picks only
        metrics["uhs_best_pick_with_tld_minus_muonc_tld_s0_2_insample"] = (
            picks[best]["mean_s0_2"] - mean_of(picks[best]["vs_bar"], PICK))
    # mechanism: mid-run rotation (median slice angle per step, reads at 30-60%) and end norms, against the bar
    for c, d in cells.items():
        rows = [entries[(c, s)] for s in SEEDS if (c, s) in entries]
        if not rows:
            continue
        bar = state[f"{d['sched']}/better_muonc_on_s0_2"]
        ang = [x for r in rows if (x := mid_mean(r, "muonstep/angle_median")) is not None]
        if ang:
            metrics[f"{c}/mid_angle"] = statistics.fmean(ang)
        for k in ("align_median", "growth_median", "radial_median"):
            v = [x for r in rows if (x := mid_mean(r, f"muonstep/{k}")) is not None]
            if v:
                state[f"{c}/mid_{k}"] = statistics.fmean(v)
        ends = [x for r in rows if (x := end_norm_total(r)) is not None]
        if ends:
            state[f"{c}/end_norm_total"] = statistics.fmean(ends)
        ratios = [x for s in SEEDS if (c, s) in entries and (bar, s) in entries
                  and (x := slice_ratio_median(entries[(c, s)], entries[(bar, s)])) is not None]  # fmt: skip
        if ratios:
            metrics[f"{c}/end_slice_norm_over_{bar}_median"] = statistics.fmean(ratios)
        tps = [r["tokens_per_second"] for r in rows if r.get("tokens_per_second")]
        if tps:
            state[f"{c}/tokens_per_second"] = statistics.fmean(tps)
    for (c, s), e in entries.items():
        metrics[f"loss/{c}/s{s}"] = e["paloma_macro_loss"]
    for c, d in cells.items():
        bar = state[f"{d['sched']}/better_muonc_on_s0_2"]
        if f"{c}/mid_angle" in metrics and f"{bar}/mid_angle" in metrics:
            metrics[f"{c}/mid_angle_over_{bar}"] = metrics[f"{c}/mid_angle"] / metrics[f"{bar}/mid_angle"]
    metrics["validation_loss"] = picks[best]["mean_s0_2"]
    metrics["entries_found"] = float(len(entries))
    state["picks"] = picks
    state["hardware"] = {f"{c}/s{s}": e.get("hardware") for (c, s), e in entries.items()}
    state["hardware_check_pairs"] = hw_pairs
    try:
        write_json(f"{store()}/uhs2_picks.json", picks)
    except Exception as exc:  # noqa: BLE001
        log(f"could not write picks to the store: {exc!r}")
    urls = [entries[k].get("tracking_url") for k in sorted(entries)]
    result = {"metrics": {k: v for k, v in metrics.items() if v is not None}, "state": state, "cost": 0.0,
              "tracking_url": urls[0] if urls else "", "tracking_urls": urls, "picks": picks}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    print(json.dumps(result, indent=1, sort_keys=True, default=str))
    log(f"picks: {json.dumps(picks, default=str)}")


def pick_cell(cells: dict, key: str, entries_of) -> tuple[str, str]:
    """The node's pick rule for one (form, schedule): the best grid cell on the seed 0-2 mean; at a grid edge (other
    than lambda 0) the next x4 point in that direction is consulted. ``entries_of(cell)`` -> seed 0-2 mean or None."""
    form, sched = key.rsplit("_", 1)
    grid = sorted((c for c, d in cells.items() if d["role"] == "grid" and d["form"] == form and d["sched"] == sched),
                  key=lambda c: cells[c]["lam"])  # fmt: skip
    ext = {cells[c]["side"]: c for c, d in cells.items() if d["role"] == "ext" and d["form"] == form and d["sched"] == sched}
    means = {c: entries_of(c) for c in grid}
    if any(v is None for v in means.values()):
        raise RuntimeError(f"{key}: grid incomplete {means}")
    pick = min(means, key=means.get)
    edge = "low" if pick == grid[0] else "high" if pick == grid[-1] else None
    if edge and cells[pick]["lam"] == 0.0:
        return pick, "edge at lambda 0 (no lower point)"
    if not edge:
        return pick, "interior"
    x = ext.get(edge)
    xm = entries_of(x) if x else None
    if xm is None:
        raise RuntimeError(f"{key}: edge {edge} extension {x} incomplete")
    if xm < means[pick]:
        return x, f"edge {edge}: extension {x} better; edge again (the next x4 point is not run)"
    return pick, f"edge {edge}: extension {x} worse; pick stands"


def pick_arm(args) -> None:
    """Seeds 3-5 of a picked UH cell, in this node: wait for every grid and extension cell of ``--key`` on seeds 0-2
    (the index), apply ``pick_cell``, then train the pick at ``--seed`` as an ordinary ladder arm (same tag scheme)."""
    from experiments.belay_loop import speedrun_arm

    if args.seed not in OOS:
        raise SystemExit("pick arms are the held-out seeds 3-5")
    cells = load_cells()
    form, sched = args.key.rsplit("_", 1)
    mine = [c for c, d in cells.items() if d["role"] in ("grid", "ext") and d["form"] == form and d["sched"] == sched]
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "8")) * 3600
    got: dict = {}

    def mean(c):
        v = [got.get((c, s)) for s in PICK]
        return statistics.fmean(v) if all(x is not None for x in v) else None

    while True:
        for c in mine:
            for s in PICK:
                if (c, s) in got:
                    continue
                try:
                    v = loss_of(read_json(f"{LAD_INDEX}/d512-{cells[c]['label']}-s{s}-n{BASELINE_STEPS}.json"))
                except Exception as exc:  # noqa: BLE001
                    log(f"{c} s{s} unreadable now: {exc!r}")
                    v = None
                if v is not None:
                    got[(c, s)] = v
        try:
            cell, note = pick_cell(cells, args.key, mean)  # needs the grid, and the extension only at an edge
            break
        except RuntimeError as exc:
            if time.time() > deadline:
                raise SystemExit(f"pick {args.key}: seeds 0-2 incomplete after the wait: {exc}")
            log(f"pick {args.key}: waiting ({exc})")
            time.sleep(120)
    d = cells[cell]
    log(f"pick {args.key}: {cell} (lambda {d['lam']}, x{d['mult']} lambda_eq) -- {note}; "
        f"seed 0-2 means {[(c, mean(c)) for c in mine]}")
    (run_dir() / "uhs2_pick.json").write_text(json.dumps({"key": args.key, "cell": cell, "note": note,
                                                         "means": {c: mean(c) for c in mine}}, indent=1))
    ns = argparse.Namespace(rung="d512", num_steps=BASELINE_STEPS, variant=d["variant"], lr_mult=1.0, matrix_wd=d["lam"],
                            aux_wd=AUX_WD, seed=args.seed, twin=False, step_stats=False)  # fmt: skip
    speedrun_arm.ladder(ns)
    path = run_dir() / "result.json"
    result = json.loads(path.read_text())
    result["metrics"].update({"uhs2_pick_lambda": d["lam"], "uhs2_pick_lambda_mult": d["mult"],
                              "uhs2_pick_mean_s0_2": mean(cell)})  # fmt: skip
    result["uhs2_pick"] = {"key": args.key, "cell": cell, "note": note}
    path.write_text(json.dumps(result, indent=1, sort_keys=True))


STOPPED_SENTINEL = 99.0


def mark_stopped(args) -> None:
    """Early read (uhs2): index entries for grid arms stopped as clearly dominated, so the pick arms and the read
    (which need every grid cell on seeds 0-2) rank them last instead of waiting. Each entry is labelled
    ``stopped_dominated`` with the reason; its loss is a sentinel (99.0), not a measurement. An existing real entry is
    never overwritten."""
    cells = load_cells()
    written, kept = [], []
    for item in args.cells:
        cell, seed = item.rsplit(":", 1)
        url = f"{LAD_INDEX}/d512-{cells[cell]['label']}-s{seed}-n{BASELINE_STEPS}.json"
        if read_json(url) is not None:
            kept.append(item)
            continue
        write_json(url, {"stopped_dominated": True, "reason": args.reason, "paloma_macro_loss": STOPPED_SENTINEL,
                         "paloma_macro_loss_is_sentinel": True, "num_steps": BASELINE_STEPS, "last_step": -1,
                         "label": cells[cell]["label"], "seed": int(seed), "hardware": "GB200",
                         "train_loss_last50": STOPPED_SENTINEL, "tracking_url": ""})  # fmt: skip
        written.append(item)
    log(f"wrote {len(written)} stopped-dominated entries; kept {len(kept)} real ones: {kept}")
    write_result({"entries_written": float(len(written)), "entries_kept_real": float(len(kept))},
                 {"written": written, "kept": kept, "reason": args.reason}, "", {})  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("smoke")
    p.add_argument("--analyze-only", action="store_true", help="read the smoke runs' summaries from the index")
    sub.add_parser("check")
    sub.add_parser("read")
    p = sub.add_parser("mark-stopped")
    p.add_argument("--reason", required=True)
    p.add_argument("cells", nargs="+", help="cell:seed")
    p = sub.add_parser("pick")
    p.add_argument("--key", choices=("uhc_plain", "uhw_plain", "uhc_tld", "uhw_tld"), required=True)
    p.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.command == "check":
        out = config_check()
        write_result({"lr_max": out["lr_max"], "checks_passed": 1.0}, {"config_check": out}, "", {})
    else:
        {"smoke": smoke, "read": read, "pick": pick_arm, "mark-stopped": mark_stopped}[args.command](args)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
