# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node lgd (L165): is the head's logit scale a WN-specific lever that beats tuned MuonC + tl-d once MuonC gets
the same head freedom, and what dose does it need?

d512 speedrun (3030 steps, equal data), GB200, one commit (lgs's 18175fe23 / 508fb3317 + the lgd variants, flag-only).
A fixed scalar logit multiplier c (model ``logit_mult``, z = c * (h @ W_head)), held constant through training.
Doses are powers of lgs's c0 = 2.2043 (``lgd_mult(k)`` = c0 ** k): k -1 / 0 / 1 / 2 / 3 = 0.454 / 1 / 2.204 / 4.859 / 10.71.
Cells (index entries ``d512-<label>-s<seed>-n3030.json`` in ``LAD_INDEX`` = index-lgd), seeds 0-5:
  wn_k0..wn_k3   nonsi + tl-d, r0 x2.83, LR x1, rho x1 (bsx's cell, lgs's control) at c0**k, k = 0, 1, 2, 3
                 (k = 1 is lgs's ``nonsi-tld-lgs`` exactly). The head stays norm-constrained (AdamH).
  mc2_km1..k2    MuonC + tl-d, lambda 0.2, aux decay 0.05, LR x1 (the tuned bar, L164) at c0**k, k = -1, 0, 1, 2.
  mc1_k0         MuonC + tl-d, lambda 0.1, c = 1 (brackets the bar's decay below 0.2).
  wn_law         revision 430 (t0096): nonsi + tl-d with the law head, c = 1: the AdamH head stays on a sphere whose
                 radius follows r_t = r0 sqrt(rho_t), rho_{t+1} = (1 - 0.05 eta_t)^2 rho_t + eta_t^2 / sigma0^2, rho_0 = 1
                 (eta_t the head's tl-d LR, sigma0 its init RMS; ``head_law_decay``). A WN pick candidate like each c.
Equal search budget: four head-multiplier values per carrier; MuonC also gets the lambda 0.1 cell.

Read (rule fixed before any arm ran; bnt's rule), paired by seed (same seed = same batches), same-hardware pairs only:
  WN pick           the WN cell with the lowest mean Paloma on seeds 0-2 (all five WN cells: k0-k3 and wn_law)
  MuonC pick        the lowest of the five MuonC cells on seeds 0-2
  MuonC best c      the lowest of the four lambda 0.2 cells on seeds 0-2
  lgd_wn_pick_minus_wn_c1_6seed        WN pick - wn_k0, six seeds (0 if the pick is wn_k0)
  lgd_wn_pick_minus_best_muonc_s3_5    WN pick - MuonC pick, seeds 3-5 (out of sample)
  lgd_muonc_best_c_minus_c1_6seed      MuonC best c - mc2_k0, six seeds (0 if the pick is mc2_k0)
  lgd_lawhead_minus_wn_c22_6seed       wn_law - wn_k1 (c = 2.2), six seeds; also its head_norm_end/start beside MuonC's
  also: WN pick - MuonC pick over six seeds (mean, 95% t interval); every cell minus mc2_k0 and minus its carrier's c = 1
  cell; the train-over-Paloma offset of every cell against mc2_k0; end effective logit scale E = c x |W_head| x |g|,
  head norm and final-norm gain per cell; the share of log c the final-norm gain gave back per dose.
  outcome code  0  lead: WN pick - MuonC pick <= -0.003 on seeds 3-5 and over six seeds, six-seed hi95 < 0 (-> lgc, lgl)
                1  joint: not 0, WN gain over wn_k0 <= -0.003, and MuonC best c's gain <= 2/3 of WN's (bar rises)
                2  tie: not 0/1, |WN pick - MuonC pick| <= 0.003 on seeds 3-5
                3  trails: WN pick - MuonC pick > +0.003 on seeds 3-5
                4  out-of-sample lead < -0.003 that the six-seed rule does not confirm

Modes (``ARM_MODULE=experiments.belay_loop.lgd bash experiments/belay_loop/arm.sh <gpu|cpu> <mode> [wn|mc]``):
  smoke wn|mc  (GPU) the carrier's c = 1 cell and two doses, seed 0, stopped after 50 steps: E at step 0 must be c x the
               c = 1 cell's within 1%, and every logged train loss finite. Reports the ratio at the last read <= 50 too.
  read         (CPU) the node's read, waiting up to LAD_WAIT_H hours for the 54 index entries.
  check        (CPU) pytest (test_logit_mult.py, test_lgd_read.py) and every cell's config as the arms build it.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

from experiments.belay_loop.lgs import HEAD, GAIN, _series, eff_series, scale_report, stats
from experiments.belay_loop.speedrun_arm import (BASELINE_STEPS, LAD_INDEX, LGD_MUONC, LGD_NONSI, ladder_label, lgd_mult,
                                                 log, progress, read_json, run_dir, train_child, write_result)  # fmt: skip

R0 = 2.8284271247461903
SEEDS = (0, 1, 2, 3, 4, 5)
TUNE, SCORE = (0, 1, 2), (3, 4, 5)
WN_VARIANT = {0: "nonsi-tld", 1: "nonsi-tld-lgs", **LGD_NONSI}
MC_VARIANT = {0: "muonc-tld", **LGD_MUONC}
# cell -> (variant, dose power k, ladder_label args)
SPEC: dict = {}
for _k in (0, 1, 2, 3):
    SPEC[f"wn_k{_k}"] = (WN_VARIANT[_k], _k, dict(matrix_wd=0.1, aux_wd=0.1, r0_mult=R0))
for _k in (-1, 0, 1, 2):
    SPEC[f"mc2_k{'m1' if _k < 0 else _k}"] = (MC_VARIANT[_k], _k, dict(matrix_wd=0.2, aux_wd=0.05))
SPEC["mc1_k0"] = ("muonc-tld", 0, dict(matrix_wd=0.1, aux_wd=0.05))
SPEC["wn_law"] = ("nonsi-tld-lawhead", 0, dict(matrix_wd=0.1, aux_wd=0.1, r0_mult=R0))
CELLS = {
    cell: ladder_label(v, 1.0, a["matrix_wd"], a["aux_wd"], BASELINE_STEPS, r0_mult=a.get("r0_mult", 1.0))
    for cell, (v, _, a) in SPEC.items()
}
WN_CELLS = tuple(c for c in SPEC if c.startswith("wn_"))
MC_CELLS = tuple(c for c in SPEC if c.startswith("mc"))
MC2_CELLS = tuple(c for c in SPEC if c.startswith("mc2_"))
WN_REF, MC_REF = "wn_k0", "mc2_k0"
BAND = 0.003
JOINT_SHARE = 2.0 / 3.0
SMOKE_STEPS = 50
SMOKE_TOL = 0.01
SMOKE_CELLS = {"wn": ("wn_k0", "wn_k2", "wn_k3", "wn_law"), "mc": ("mc2_k0", "mc2_km1", "mc2_k2")}
READ_INDEXES = {"index-lgd": "GB200"}


def cell_mult(cell: str) -> float:
    return lgd_mult(SPEC[cell][1])


def arm_command(cell: str, seed: int) -> str:
    """The ladder arm's command for ``cell`` and ``seed`` (what output.json sends)."""
    v, _, a = SPEC[cell]
    cmd = (f"bash experiments/belay_loop/arm.sh gpu ladder --rung d512 --num-steps {BASELINE_STEPS} --variant {v} "
           f"--seed {seed}")  # fmt: skip
    if v.startswith("nonsi"):
        return cmd + f" --r0-mult {R0!r}"
    return cmd + f" --lr-mult 1.0 --matrix-wd {a['matrix_wd']} --aux-wd {a['aux_wd']}"


def smoke() -> None:
    carrier = sys.argv[2] if len(sys.argv) > 2 else ""
    if carrier not in SMOKE_CELLS:
        raise SystemExit(f"lgd smoke: carrier must be one of {sorted(SMOKE_CELLS)}")
    cells = SMOKE_CELLS[carrier]
    runs = {}
    for cell in cells:
        label, extra = CELLS[cell]
        tag = f"d512-{label}-s0-n{BASELINE_STEPS}-smoke{SMOKE_STEPS}"
        runs[cell] = train_child(SPEC[cell][0], 0, BASELINE_STEPS, tag, 0.0, 1.0, rung="d512", extra_opt=extra,
                                 stop_after=SMOKE_STEPS)  # fmt: skip
    ref = cells[0]
    effs = {cell: eff_series(s) for cell, s in runs.items()}
    losses = {cell: {int(k): v for k, v in s["train_loss_by_step"].items()} for cell, s in runs.items()}
    finite = all(losses.values()) and all(math.isfinite(v) for ls in losses.values() for v in ls.values())
    metrics: dict = {"losses_finite": float(finite)}
    ok = finite
    for cell in cells[1:]:
        common = sorted(set(effs[ref]) & set(effs[cell]))
        if not common:
            raise SystemExit(f"lgd smoke: no common head/gain reads for {cell}")
        first, late = common[0], max([s for s in common if s <= SMOKE_STEPS] or common[-1:])
        c = cell_mult(cell)
        r0, rl = effs[cell][first] / effs[ref][first], effs[cell][late] / effs[ref][late]
        good = first == 0 and abs(r0 / c - 1.0) <= SMOKE_TOL
        ok = ok and good
        metrics.update({f"{cell}/c": c, f"{cell}/eff_ratio_step0_over_c": r0 / c, f"{cell}/first_read_step": float(first),
                        f"{cell}/eff_ratio_at_read_over_c": rl / c, f"{cell}/read_step": float(late),
                        f"{cell}/pass": float(good)})  # fmt: skip
    for cell, s in runs.items():
        ls = losses[cell]
        metrics[f"{cell}/train_loss_step0"] = ls.get(0)
        metrics[f"{cell}/train_loss_last"] = ls[max(ls)] if ls else None
        metrics[f"{cell}/head_norm_step0"] = _series(s, HEAD).get(0)
        hs = _series(s, HEAD)
        metrics[f"{cell}/head_norm_last_read"] = hs[max(hs)] if hs else None
        metrics[f"{cell}/final_norm_gain_step0"] = _series(s, GAIN).get(0)
        metrics[f"{cell}/logit_mult"] = float(s.get("logit_mult") or 1.0)
        metrics[f"{cell}/step_time_s"] = s.get("step_time_s")
    metrics["lgd_smoke_pass"] = float(ok)
    state = {"tokens_per_second": runs[ref].get("tokens_per_second"), "validation_loss": None,
             "hardware": {c: s.get("hardware") for c, s in runs.items()},
             "effective_logit_scale_series": {c: {str(k): v for k, v in e.items()} for c, e in effs.items()},
             "tracking_urls": {c: s.get("tracking_url") for c, s in runs.items()}}  # fmt: skip
    write_result(metrics, state, runs[cells[-1]]["tracking_url"], {"labels": {c: CELLS[c][0] for c in cells}})
    log(f"lgd smoke {carrier}: {metrics}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("lgd smoke failed")


def _mean_on(entries: dict, cell: str, seeds) -> float | None:
    vals = [entries[(cell, s)]["paloma_macro_loss"] for s in seeds if (cell, s) in entries]
    return statistics.fmean(vals) if len(vals) == len(seeds) else None


def pick(entries: dict, cells) -> tuple[str, dict]:
    means = {c: m for c in cells if (m := _mean_on(entries, c, TUNE)) is not None}
    if not means:
        raise SystemExit(f"lgd read: no cell of {cells} has all of seeds {TUNE}; no result")
    return min(means, key=means.get), means


def read() -> None:
    index_name = LAD_INDEX.rstrip("/").split("/")[-1]
    if index_name not in READ_INDEXES:
        raise SystemExit(f"LAD_INDEX must be one of {sorted(READ_INDEXES)}, got {LAD_INDEX}")
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "10")) * 3600
    keys = [(cell, s) for cell in CELLS for s in SEEDS]
    entries: dict = {}
    errors = 0
    while True:
        for cell, s in keys:
            if (cell, s) in entries:
                continue
            url = f"{LAD_INDEX}/d512-{CELLS[cell][0]}-s{s}-n{BASELINE_STEPS}.json"
            try:
                e = read_json(url)
            except Exception as exc:  # noqa: BLE001
                log(f"{url} unreadable now: {exc!r}")
                errors += 1
                e = None
            if e and e.get("paloma_macro_loss") is not None and e.get("num_steps") == BASELINE_STEPS:
                entries[(cell, s)] = e
        missing = [k for k in keys if k not in entries]
        progress(len(entries) / len(keys), found=len(entries), missing=len(missing))
        if not missing or time.time() > deadline:
            break
        log(f"waiting for {len(missing)} entries: {missing}")
        time.sleep(300)
    for (cell, s), e in sorted(entries.items()):
        log(f"{cell} s{s}: paloma {e['paloma_macro_loss']:.5f} train50 {e.get('train_loss_last50')} c {e.get('logit_mult')} "
            f"hw {e.get('hardware')} run {e.get('loop_run_id')} resumed {e.get('resumed')}")
    hw_check: list = []

    def diffs(a: str, b: str, key: str = "paloma_macro_loss", seeds=SEEDS) -> dict:
        out = {}
        for s in seeds:
            if (a, s) not in entries or (b, s) not in entries:
                continue
            ea, eb = entries[(a, s)], entries[(b, s)]
            if ea.get(key) is None or eb.get(key) is None:
                continue
            if ea.get("hardware") != eb.get("hardware"):
                if key == "paloma_macro_loss":
                    hw_check.append({"seed": s, "pair": [a, b], "hw": [ea.get("hardware"), eb.get("hardware")],
                                     "diff": ea[key] - eb[key]})  # fmt: skip
                continue
            out[s] = ea[key] - eb[key]
        return out

    wn_pick, wn_tune = pick(entries, WN_CELLS)
    mc_pick, mc_tune = pick(entries, MC_CELLS)
    mc_best_c, _ = pick(entries, MC2_CELLS)
    comp = {
        "wn_pick_minus_mc_pick_s3_5": stats(diffs(wn_pick, mc_pick, seeds=SCORE)),
        "wn_pick_minus_mc_pick_6seed": stats(diffs(wn_pick, mc_pick)),
        "wn_pick_minus_wn_k0_6seed": stats(diffs(wn_pick, WN_REF)),
        "mc_best_c_minus_mc2_k0_6seed": stats(diffs(mc_best_c, MC_REF)),
        "wn_law_minus_wn_k1_6seed": stats(diffs("wn_law", "wn_k1")),
        "wn_law_minus_wn_k1_s3_5": stats(diffs("wn_law", "wn_k1", seeds=SCORE)),
        "wn_law_minus_mc_pick_6seed": stats(diffs("wn_law", mc_pick)),
        "wn_pick_minus_mc2_k0_s3_5": stats(diffs(wn_pick, MC_REF, seeds=SCORE)),
        "wn_pick_minus_mc2_k0_6seed": stats(diffs(wn_pick, MC_REF)),
        "mc_pick_minus_mc2_k0_6seed": stats(diffs(mc_pick, MC_REF)),
    }
    if comp["wn_pick_minus_mc_pick_s3_5"].get("n", 0) < 2 or comp["wn_pick_minus_mc_pick_6seed"].get("n", 0) < 4:
        raise SystemExit(f"lgd read: too few same-hardware pairs for the score ({comp['wn_pick_minus_mc_pick_s3_5'].get('n')} "
                         f"on seeds 3-5); missing {missing}; no result")  # fmt: skip

    def mean0(name: str, same: bool) -> float:
        return 0.0 if same else comp[name]["mean"]

    s35 = comp["wn_pick_minus_mc_pick_s3_5"]["mean"]
    six = comp["wn_pick_minus_mc_pick_6seed"]
    wn_gain = mean0("wn_pick_minus_wn_k0_6seed", wn_pick == WN_REF)
    mc_gain = mean0("mc_best_c_minus_mc2_k0_6seed", mc_best_c == MC_REF)
    if s35 <= -BAND and six["mean"] <= -BAND and six.get("hi95", 1.0) < 0:
        outcome = 0.0
    elif wn_gain <= -BAND and mc_gain <= JOINT_SHARE * wn_gain:
        outcome = 1.0
    elif abs(s35) <= BAND:
        outcome = 2.0
    elif s35 > BAND:
        outcome = 3.0
    else:
        outcome = 4.0
    metrics: dict = {
        "lgd_wn_pick_minus_wn_c1_6seed": wn_gain,
        "lgd_wn_pick_minus_best_muonc_s3_5": s35,
        "lgd_muonc_best_c_minus_c1_6seed": mc_gain,
        "lgd_outcome_code": outcome,
        "lgd_lawhead_minus_wn_c22_6seed": comp["wn_law_minus_wn_k1_6seed"].get("mean", float("nan")),
        "wn_pick_is_law_head": float(wn_pick == "wn_law"),
        "wn_pick_k": float(SPEC[wn_pick][1]),
        "wn_pick_c": cell_mult(wn_pick),
        "mc_pick_is_lambda_0.1": float(mc_pick == "mc1_k0"),
        "mc_pick_k": float(SPEC[mc_pick][1]),
        "mc_pick_c": cell_mult(mc_pick),
        "mc_best_c_k": float(SPEC[mc_best_c][1]),
        "entries_found": float(len(entries)),
        "entries_missing": float(len(missing)),
        "entries_off_set_hardware": float(sum(1 for e in entries.values() if e.get("hardware") != READ_INDEXES[index_name])),
        "read_errors": float(errors),
    }
    for name, p in comp.items():
        for st in ("mean", "sd", "lo95", "hi95", "n"):
            if st in p:
                metrics[f"{name}/{st}"] = float(p[st])
    for cell, m in {**wn_tune, **mc_tune}.items():
        metrics[f"tune_s0_2/{cell}"] = m
    # Every cell against the bar (mc2_k0) and against its carrier's c = 1 cell, six seeds; dose curves.
    reps = {k: scale_report(e) for k, e in entries.items()}
    for cell in CELLS:
        ref = WN_REF if cell in WN_CELLS else MC_REF
        for other, tag in ((MC_REF, "minus_mc2_k0"), (ref, "minus_own_c1")):
            if other == cell:
                continue
            p = stats(diffs(cell, other))
            for st in ("mean", "lo95", "hi95", "n"):
                if st in p:
                    metrics[f"paloma/{cell}_{tag}/{st}"] = float(p[st])
            pt = stats(diffs(cell, other, "train_loss_last50"))
            if "mean" in pt:
                metrics[f"train_last50/{cell}_{tag}/mean"] = float(pt["mean"])
        if cell != MC_REF:
            dt, dp = diffs(cell, MC_REF, "train_loss_last50"), diffs(cell, MC_REF)
            off = stats({s: dt[s] - dp[s] for s in dt if s in dp})
            for st in ("mean", "lo95", "hi95"):
                if st in off:
                    metrics[f"offset_vs_mc2_k0/{cell}/{st}"] = float(off[st])
        if (m := _mean_on(entries, cell, SEEDS)) is not None:
            metrics[f"{cell}/paloma_mean_6seed"] = m
        rows = [reps[(cell, s)] for s in SEEDS if (cell, s) in reps and "effective_logit_scale_end" in reps[(cell, s)]]
        for key in ("effective_logit_scale_end", "head_norm_end", "final_norm_gain_end"):
            if rows:
                metrics[f"{cell}/log_{key}"] = statistics.fmean(math.log(r[key]) for r in rows)
        if rows:
            metrics[f"{cell}/head_norm_end_over_start"] = statistics.fmean(r["head_norm_end"] / r["head_norm_start"] for r in rows)
        if mids := [r["log_effective_logit_scale_mid"] for r in rows if "log_effective_logit_scale_mid" in r]:
            metrics[f"{cell}/log_effective_logit_scale_mid"] = statistics.fmean(mids)
        for s in SEEDS:
            if (cell, s) in entries:
                metrics[f"loss/{cell}/s{s}"] = entries[(cell, s)]["paloma_macro_loss"]
                metrics[f"train50/{cell}/s{s}"] = entries[(cell, s)]["train_loss_last50"]
    for cell in CELLS:
        ref = WN_REF if cell in WN_CELLS else MC_REF
        if f"{cell}/log_effective_logit_scale_end" in metrics and f"{MC_REF}/log_effective_logit_scale_end" in metrics:
            metrics[f"dlog_effective_logit_scale_end/{cell}_minus_mc2_k0"] = (
                metrics[f"{cell}/log_effective_logit_scale_end"] - metrics[f"{MC_REF}/log_effective_logit_scale_end"])
        if SPEC[cell][1] != 0 and f"{cell}/log_final_norm_gain_end" in metrics and f"{ref}/log_final_norm_gain_end" in metrics:
            d = metrics[f"{cell}/log_final_norm_gain_end"] - metrics[f"{ref}/log_final_norm_gain_end"]
            metrics[f"gain_giveback_fraction_of_log_c/{cell}"] = -d / math.log(cell_mult(cell))
    if "wn_law/head_norm_end_over_start" in metrics and f"{MC_REF}/head_norm_end_over_start" in metrics:
        metrics["law_head_ratio_over_mc2_k0_head_ratio"] = (metrics["wn_law/head_norm_end_over_start"]
                                                            / metrics[f"{MC_REF}/head_norm_end_over_start"])  # fmt: skip
    metrics["validation_loss"] = metrics.get(f"{wn_pick}/paloma_mean_6seed")
    state: dict = {"hardware_set": READ_INDEXES[index_name], "index": index_name, "hardware_check_pairs": hw_check,
                   "picks": {"wn": wn_pick, "mc": mc_pick, "mc_best_c": mc_best_c},
                   "labels": {c: CELLS[c][0] for c in CELLS}}  # fmt: skip
    for cell in CELLS:
        es = [entries[(cell, s)] for s in SEEDS if (cell, s) in entries]
        if es:
            state[f"{cell}/validation_loss"] = statistics.fmean(e["paloma_macro_loss"] for e in es)
            if tps := [e["tokens_per_second"] for e in es if e.get("tokens_per_second")]:
                state[f"{cell}/tokens_per_second"] = statistics.fmean(tps)
    for (cell, s), e in entries.items():
        for fam, v in (e.get("family_radius_ratio") or {}).items():
            if v is not None and "stacked" not in fam:
                state.setdefault(f"{cell}/weight_matrix_norm_ratio/{fam}", []).append(v)
    for k in [k for k in state if "/weight_matrix_norm_ratio/" in k]:
        state[k] = statistics.fmean(state[k])
    state["effective_logit_scale_end_by_seed"] = {f"{c}/s{s}": r.get("effective_logit_scale_end") for (c, s), r in reps.items()}
    state["note"] = ("E = logit_mult x |W_head|_F x |g_final_norm|_2 (tdg_read's proxy). effective_angular_step, "
                     "update_tangent_norm and radial_update are not logged by the recipe (rot_read.py derives the angle).")
    urls = [e.get("tracking_url") for e in entries.values() if e.get("tracking_url")]
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": urls[0] if urls else "",
              "comparisons": comp, "missing": [list(k) for k in missing], "tracking_urls": urls}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(result, indent=1, sort_keys=True))
    log(f"lgd: WN pick {wn_pick}, MuonC pick {mc_pick}, MuonC best c {mc_best_c}; WN pick - MuonC pick s3-5 {s35:+.5f}, "
        f"six {six['mean']:+.5f} [{six.get('lo95', float('nan')):+.5f}, {six.get('hi95', float('nan')):+.5f}]; "
        f"WN gain {wn_gain:+.5f}, MuonC c gain {mc_gain:+.5f}; outcome {outcome}; missing {len(missing)}")


# The head's init norm as every speedrun arm logs it at step 0 (lgs/head_norm, e.g. r2460 and r2341: 63.146), and
# MuonC + tl-d's measured end/start head ratio at the speedrun (lambda 0.4, r2460: 558.66 / 63.146).
HEAD_NORM_INIT = 63.14616775512695
MUONC_HEAD_RATIO_SPEEDRUN = 558.6575927734375 / 63.14616012573242


def law_head_prediction(config) -> dict:
    """t0096's CPU print: sigma0, lambda_h and the law's predicted end radius ratio sqrt(rho_T) over the run's own head
    schedule (the arm integrates the same recursion with sigma0 from the head's actual init)."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from experiments.grug.fast_track.adamh import law_rho_step
    from experiments.grug.fast_track.optimizer import power_anneal_schedule

    opt, model = config.optimizer, config.model
    steps = config.trainer.trainer.num_train_steps
    head = power_anneal_schedule(opt.muonh_schedule(steps), float(opt.learning_rate), opt.head_anneal_power)
    etas = np.array([float(head(t)) for t in range(steps)], dtype=np.float64)
    numel = model.hidden_dim * model.vocab_size
    out = {"lambda_h": float(opt.head_law_decay), "peak_lr": float(opt.learning_rate), "steps": float(steps),
           "head_numel": float(numel), "head_norm_init": HEAD_NORM_INIT, "muonc_head_ratio_measured": MUONC_HEAD_RATIO_SPEEDRUN}  # fmt: skip
    for name, sigma0 in (("measured_init", HEAD_NORM_INIT / math.sqrt(numel)), ("inv_sqrt_d", 1.0 / math.sqrt(model.hidden_dim))):
        rho = 1.0
        for eta in etas:
            rho = float(law_rho_step(jnp.float32(rho), jnp.float32(eta), opt.head_law_decay, jnp.float32(1.0 / sigma0**2)))
        out[f"sigma0_{name}"] = sigma0
        out[f"predicted_end_ratio_{name}"] = math.sqrt(rho)
        out[f"plateau_ratio_at_peak_{name}"] = math.sqrt(float(opt.learning_rate) / (2 * opt.head_law_decay)) / sigma0
    del jax
    return out


def check() -> None:
    """CPU code check, no training: pytest and every cell's config as its arm builds it. Each dosed cell must equal its
    carrier's c = 1 cell except the model's logit_mult (= c0 ** k); mc1_k0 must equal mc2_k0 except the matrix decay."""
    import dataclasses
    import re
    import subprocess

    from experiments.belay_loop.speedrun_arm import build_config, store

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rfE", "--tb=short", "-o", "addopts=", "-p", "no:cacheprovider",
         "experiments/grug/fast_track/test_logit_mult.py", "experiments/belay_loop/test_lgd_read.py",
         "experiments/belay_loop/test_law_head.py"],
        capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )  # fmt: skip
    output = proc.stdout + proc.stderr
    (run_dir() / "pytest.txt").write_text(output)
    print(output[-6000:])
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", output)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", output)) else 0
    built = {}
    for cell, (label, extra) in CELLS.items():
        config, _ = build_config(SPEC[cell][0], 0, BASELINE_STEPS, f"checklgd-{label}", f"{store()}/checklgd/{label}",
                                 "d512", extra)  # fmt: skip
        built[cell] = config
    checks: dict = {}
    for cell, cfg in built.items():
        ref = built[WN_REF if cell in WN_CELLS else MC_REF]
        c = cell_mult(cell)
        checks[f"{cell}/logit_mult_is_c"] = abs(cfg.model.logit_mult - c) < 1e-12
        checks[f"{cell}/model_is_ref_but_c"] = dataclasses.replace(cfg.model, logit_mult=1.0) == ref.model
        checks[f"{cell}/same_steps_batch_seed"] = (cfg.trainer.trainer.num_train_steps == BASELINE_STEPS
                                                    and cfg.trainer.trainer.train_batch_size == ref.trainer.trainer.train_batch_size
                                                    and cfg.trainer.trainer.seed == ref.trainer.trainer.seed)  # fmt: skip
        checks[f"{cell}/same_data"] = sorted(cfg.data.components) == sorted(ref.data.components)
        if cell == "wn_law":
            checks[f"{cell}/optimizer_is_ref_but_head_law"] = (cfg.optimizer.head_law_decay == 0.05
                                                               and dataclasses.replace(cfg.optimizer, head_law_decay=None) == ref.optimizer)  # fmt: skip
        elif cell != "mc1_k0":
            checks[f"{cell}/optimizer_is_ref"] = cfg.optimizer == ref.optimizer and cfg.optimizer.head_law_decay is None
    wn, mc, mc1 = built[WN_REF].optimizer, built[MC_REF].optimizer, built["mc1_k0"].optimizer
    checks["wn_is_nonsi_tld_r0_2.83"] = wn.radial_muonh == "nonsi" and abs(wn.radial_r0_mult - R0) < 1e-12 and wn.anneal_on
    checks["mc_is_muonc_l0.2"] = (mc.muonc and mc.muonw_matrix_weight_decay == 0.2 and mc.muonw_aux_weight_decay == 0.05
                                  and mc.anneal_on and mc.muonw_head_lr_mult == 1.0)  # fmt: skip
    checks["mc1_is_mc_but_l0.1"] = dataclasses.replace(mc1, muonw_matrix_weight_decay=0.2) == mc and mc1.muonw_matrix_weight_decay == 0.1
    checks["wn_k1_is_lgs_cell"] = CELLS["wn_k1"][0] == "nonsi-tld-lgs-m1-r1-i2.82843"
    checks["mc2_k0_is_pss_bar"] = CELLS["mc2_k0"][0] == "muonc-tld-m1-w0.2-a0.05"
    law = law_head_prediction(built["wn_law"])
    checks["law_head_prediction_finite"] = all(math.isfinite(v) for v in law.values())
    ok = proc.returncode == 0 and failed == 0 and passed >= 8 and all(checks.values())
    metrics = {"lgd_check_pass": float(ok), "pytest_exit": float(proc.returncode), "passed": float(passed),
               "failed": float(failed), **{f"check/{k}": float(v) for k, v in checks.items()},
               **{f"law_head/{k}": v for k, v in law.items()}}  # fmt: skip
    log(f"law head: {law}")
    (run_dir() / "result.json").write_text(json.dumps({"metrics": metrics, "state": {"labels": {c: CELLS[c][0] for c in CELLS}},
                                                       "cost": 0.0, "tracking_url": ""}, indent=1, sort_keys=True))  # fmt: skip
    log(f"lgd check: pytest {passed} passed {failed} failed (exit {proc.returncode}); "
        f"failed checks {[k for k, v in checks.items() if not v]}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("lgd check failed")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"smoke": smoke, "read": read, "check": check}[mode]()
    sys.stdout.flush()
    os._exit(0)
