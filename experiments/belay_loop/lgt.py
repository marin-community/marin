# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node lgt (t0098): does a learned head log-temperature (no dose) give WN the head lever's gain, and on H100,
does WN + c = 2.2 beat same-commit MuonC + tl-d lambda 0.2 given the same head freedom?

d512 speedrun (3030 steps, equal data), 8xH100 only (h100 / h100-east), scored within H100 (L136). One commit: lgd's
(f96218344: logit_mult and the law head) plus the default-off learned log-temperature (``learned_logit_temp``):
z = exp(s) * (h @ W_head), s a scalar model leaf from s = 0, trained by plain Adam (the recipe's beta1, beta2, eps) at
the head's own tl-d-annealed LR schedule, no decay. The head direction keeps its carrier's optimizer (the AdamH sphere
under nonsi; MuonC's AdamW). Fresh index ``index-lgt-h100`` (no reuse of lgs's H100 entries, which ran another commit).
Cells (index entries ``d512-<label>-s<seed>-n3030.json``), seeds 0-5:
  wn_c1    nonsi + tl-d, r0 x2.83, LR x1, rho x1 (lgs's control)                       nonsi-tld
  wn_c22   the same with fixed c = 2.2043 (lgs's intervention)                         nonsi-tld-lgs
  wn_s     the same with the learned s, c = 1                                           nonsi-tld-lgt
  wn_law   the same with lgd's law head, c = 1                                         nonsi-tld-lawhead
  mc_c1    MuonC + tl-d, lambda 0.2, aux decay 0.05, LR x1, head x1 (the tuned bar)    muonc-tld
  mc_s     the same with the learned s (equal freedom with wn_s)                       muonc-tld-lgt
  mc_c22   the same with fixed c = 2.2043 (equal freedom with wn_c22; added beside the plan's 36 arms, idle H100)
                                                                                        muonc-tld-lgk1

Read (fixed before any arm ran), paired by seed (same seed = same batches), same-hardware (H100) pairs only:
  MuonC pick (node's two cells)   the lower of mc_c1 / mc_s on the seed 0-2 mean (bnt's rule)
  MuonC pick3                     the lowest of mc_c1 / mc_s / mc_c22 on seeds 0-2 (equal fixed-c freedom too)
  lgt_wn_s_minus_wn_c1_6seed           wn_s - wn_c1, six seeds
  lgt_wn_s_minus_wn_c22_6seed          wn_s - wn_c22, six seeds
  lgt_wn_c22_minus_best_muonc_6seed    wn_c22 - MuonC pick, six seeds (also seeds 3-5, and against pick3)
  lgt_muonc_s_minus_muonc_c1_6seed     mc_s - mc_c1, six seeds
  also: each WN cell minus wn_c1 and minus both MuonC picks (six seeds and seeds 3-5, mean and 95% t interval); mc_c22 -
  mc_c1; the train-over-Paloma offset of each cell against mc_c1; per cell the end exp(s), E = c exp(s) |W_head| |g|,
  head norm and final-norm gain, s at 10/30/50/79/100% of training.
  outcome code  2  joint: mc_s - mc_c1 <= -0.002 and <= 2/3 of (wn_s - wn_c1)     (MuonC gains as much from s)
                0  adaptive: not 2, wn_s - wn_c22 <= +0.002                     (learned s is the rung-adaptive rule)
                1  short: not 2, wn_s - wn_c22 >= +0.003                         (the scale must be set from step 0)
                3  between: not 0/1/2 (0.002 < wn_s - wn_c22 < 0.003)

Modes (``ARM_MODULE=experiments.belay_loop.lgt bash experiments/belay_loop/arm.sh <gpu|cpu> <mode> [wn|mc]``):
  smoke wn|mc  (GPU) the carrier's c = 1 cell and its learned-s cell, seed 0, stopped after 50 steps: s = 0 at step 0
               exactly, step-0 train loss equal to the c = 1 cell's (difference reported; pass within 1e-3), s moved
               off 0 by the last read, E ratio at step 0 = 1 within 1%, every train loss finite.
  read         (CPU) the node's read, waiting up to LAD_WAIT_H hours for the 42 index entries.
  check        (CPU) pytest (test_lgt.py, test_logit_mult.py, test_law_head.py) and every cell's config as built.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

from experiments.belay_loop.lgs import GAIN, HEAD, _series, eff_series, log_temp_at, scale_report, stats
from experiments.belay_loop.speedrun_arm import (BASELINE_STEPS, LAD_INDEX, LGS_LOGIT_MULT, ladder_label, log, progress,
                                                 read_json, run_dir, train_child, write_result)  # fmt: skip

R0 = 2.8284271247461903
SEEDS = (0, 1, 2, 3, 4, 5)
TUNE, SCORE = (0, 1, 2), (3, 4, 5)
WN_ARGS = dict(matrix_wd=0.1, aux_wd=0.1, r0_mult=R0)
MC_ARGS = dict(matrix_wd=0.2, aux_wd=0.05)
# cell -> (variant, fixed c, ladder_label args)
SPEC: dict = {
    "wn_c1": ("nonsi-tld", 1.0, WN_ARGS),
    "wn_c22": ("nonsi-tld-lgs", LGS_LOGIT_MULT, WN_ARGS),
    "wn_s": ("nonsi-tld-lgt", 1.0, WN_ARGS),
    "wn_law": ("nonsi-tld-lawhead", 1.0, WN_ARGS),
    "mc_c1": ("muonc-tld", 1.0, MC_ARGS),
    "mc_s": ("muonc-tld-lgt", 1.0, MC_ARGS),
    "mc_c22": ("muonc-tld-lgk1", LGS_LOGIT_MULT, MC_ARGS),
}
CELLS = {
    cell: ladder_label(v, 1.0, a["matrix_wd"], a["aux_wd"], BASELINE_STEPS, r0_mult=a.get("r0_mult", 1.0))
    for cell, (v, _, a) in SPEC.items()
}
WN_CELLS = tuple(c for c in SPEC if c.startswith("wn_"))
MC_CELLS = tuple(c for c in SPEC if c.startswith("mc_"))
MC_NODE = ("mc_c1", "mc_s")
WN_REF, MC_REF = "wn_c1", "mc_c1"
WITHIN, SHORT, HELP, JOINT_SHARE = 0.002, 0.003, 0.002, 2.0 / 3.0
SMOKE_STEPS = 50
SMOKE_LOSS_TOL = 1e-3
SMOKE_E_TOL = 0.01
SMOKE_CELLS = {"wn": ("wn_c1", "wn_s"), "mc": ("mc_c1", "mc_s")}
READ_INDEXES = {"index-lgt-h100": "H100"}


def arm_command(cell: str, seed: int) -> str:
    """The ladder arm's command for ``cell`` and ``seed`` (what output.json sends, after the LAD_INDEX env)."""
    v, _, a = SPEC[cell]
    cmd = (f"bash experiments/belay_loop/arm.sh gpu ladder --rung d512 --num-steps {BASELINE_STEPS} --variant {v} "
           f"--seed {seed}")  # fmt: skip
    if v.startswith("nonsi"):
        return cmd + f" --r0-mult {R0!r}"
    return cmd + f" --lr-mult 1.0 --matrix-wd {a['matrix_wd']} --aux-wd {a['aux_wd']}"


def smoke() -> None:
    carrier = sys.argv[2] if len(sys.argv) > 2 else ""
    if carrier not in SMOKE_CELLS:
        raise SystemExit(f"lgt smoke: carrier must be one of {sorted(SMOKE_CELLS)}")
    ref, cell = SMOKE_CELLS[carrier]
    runs = {}
    for c in (ref, cell):
        label, extra = CELLS[c]
        tag = f"d512-{label}-s0-n{BASELINE_STEPS}-smoke{SMOKE_STEPS}"
        runs[c] = train_child(SPEC[c][0], 0, BASELINE_STEPS, tag, 0.0, 1.0, rung="d512", extra_opt=extra,
                              stop_after=SMOKE_STEPS)  # fmt: skip
    losses = {c: {int(k): v for k, v in s["train_loss_by_step"].items()} for c, s in runs.items()}
    finite = all(losses.values()) and all(math.isfinite(v) for ls in losses.values() for v in ls.values())
    temps = log_temp_at(runs[cell])
    effs = {c: eff_series(s) for c, s in runs.items()}
    common = sorted(set(effs[ref]) & set(effs[cell]))
    if not temps or not common or 0 not in losses[ref] or 0 not in losses[cell]:
        raise SystemExit(f"lgt smoke: missing reads (s {sorted(temps)[:5]}, E {common[:5]}, losses {sorted(losses[cell])[:5]})")
    dloss0 = losses[cell][0] - losses[ref][0]
    s_first, s_last = temps[min(temps)], temps[max(temps)]
    e_ratio0 = effs[cell][common[0]] / effs[ref][common[0]]
    checks = {"losses_finite": finite, "s_zero_at_step0": min(temps) == 0 and s_first == 0.0,
              "step0_loss_equal": abs(dloss0) <= SMOKE_LOSS_TOL, "s_moved": s_last != 0.0 and math.isfinite(s_last),
              "e_ratio_step0_is_1": common[0] == 0 and abs(e_ratio0 - 1.0) <= SMOKE_E_TOL}  # fmt: skip
    ok = all(checks.values())
    metrics: dict = {f"check/{k}": float(v) for k, v in checks.items()}
    metrics.update({"lgt_smoke_pass": float(ok), "step0_loss_diff": dloss0, "step0_loss_bitwise": float(dloss0 == 0.0),
                    "logit_log_temp_first": s_first, "logit_log_temp_last": s_last,
                    "logit_log_temp_last_step": float(max(temps)), "e_ratio_step0": e_ratio0})  # fmt: skip
    for c, s in runs.items():
        ls = losses[c]
        metrics[f"{c}/train_loss_step0"] = ls.get(0)
        metrics[f"{c}/train_loss_last"] = ls[max(ls)]
        metrics[f"{c}/head_norm_step0"] = _series(s, HEAD).get(0)
        metrics[f"{c}/final_norm_gain_step0"] = _series(s, GAIN).get(0)
        metrics[f"{c}/step_time_s"] = s.get("step_time_s")
    state = {"tokens_per_second": runs[ref].get("tokens_per_second"), "validation_loss": None,
             "hardware": {c: s.get("hardware") for c, s in runs.items()},
             "logit_log_temp_series": {str(k): v for k, v in sorted(temps.items())},
             "effective_logit_scale_series": {c: {str(k): v for k, v in e.items()} for c, e in effs.items()},
             "tracking_urls": {c: s.get("tracking_url") for c, s in runs.items()}}  # fmt: skip
    write_result(metrics, state, runs[cell]["tracking_url"], {"labels": {c: CELLS[c][0] for c in (ref, cell)}})
    log(f"lgt smoke {carrier}: {metrics}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("lgt smoke failed")


def _mean_on(entries: dict, cell: str, seeds) -> float | None:
    vals = [entries[(cell, s)]["paloma_macro_loss"] for s in seeds if (cell, s) in entries]
    return statistics.fmean(vals) if len(vals) == len(seeds) else None


def pick(entries: dict, cells) -> tuple[str, dict]:
    means = {c: m for c in cells if (m := _mean_on(entries, c, TUNE)) is not None}
    if not means:
        raise SystemExit(f"lgt read: no cell of {cells} has all of seeds {TUNE}; no result")
    return min(means, key=means.get), means


def read() -> None:
    index_name = LAD_INDEX.rstrip("/").split("/")[-1]
    if index_name not in READ_INDEXES:
        raise SystemExit(f"LAD_INDEX must be one of {sorted(READ_INDEXES)}, got {LAD_INDEX}")
    hardware = READ_INDEXES[index_name]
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
            if ea.get("hardware") != eb.get("hardware") or ea.get("hardware") != hardware:
                if key == "paloma_macro_loss":
                    hw_check.append({"seed": s, "pair": [a, b], "hw": [ea.get("hardware"), eb.get("hardware")],
                                     "diff": ea[key] - eb[key]})  # fmt: skip
                continue
            out[s] = ea[key] - eb[key]
        return out

    mc_pick, mc_tune = pick(entries, MC_NODE)
    mc_pick3, _ = pick(entries, MC_CELLS)
    wn_tune = {c: m for c in WN_CELLS if (m := _mean_on(entries, c, TUNE)) is not None}
    comp: dict = {
        "wn_s_minus_wn_c1_6seed": stats(diffs("wn_s", "wn_c1")),
        "wn_s_minus_wn_c22_6seed": stats(diffs("wn_s", "wn_c22")),
        "wn_c22_minus_mc_pick_6seed": stats(diffs("wn_c22", mc_pick)),
        "mc_s_minus_mc_c1_6seed": stats(diffs("mc_s", "mc_c1")),
        "mc_c22_minus_mc_c1_6seed": stats(diffs("mc_c22", "mc_c1")),
    }
    for cell in WN_CELLS:
        for ref, tag in ((mc_pick, "mc_pick"), (mc_pick3, "mc_pick3"), (WN_REF, "wn_c1")):
            if cell == ref:
                continue
            comp[f"{cell}_minus_{tag}_6seed"] = stats(diffs(cell, ref))
            comp[f"{cell}_minus_{tag}_s3_5"] = stats(diffs(cell, ref, seeds=SCORE))
    for name in ("wn_s_minus_wn_c1_6seed", "wn_s_minus_wn_c22_6seed", "wn_c22_minus_mc_pick_6seed",
                 "mc_s_minus_mc_c1_6seed"):  # fmt: skip
        if comp[name].get("n", 0) < 4:
            raise SystemExit(f"lgt read: {name} has {comp[name].get('n', 0)} same-hardware pairs (< 4); missing "
                             f"{missing}; no result")  # fmt: skip
    wn_s_c1 = comp["wn_s_minus_wn_c1_6seed"]["mean"]
    wn_s_c22 = comp["wn_s_minus_wn_c22_6seed"]["mean"]
    mc_s_gain = comp["mc_s_minus_mc_c1_6seed"]["mean"]
    if mc_s_gain <= -HELP and mc_s_gain <= JOINT_SHARE * wn_s_c1:
        outcome = 2.0
    elif wn_s_c22 <= WITHIN:
        outcome = 0.0
    elif wn_s_c22 >= SHORT:
        outcome = 1.0
    else:
        outcome = 3.0
    metrics: dict = {
        "lgt_wn_s_minus_wn_c1_6seed": wn_s_c1,
        "lgt_wn_s_minus_wn_c22_6seed": wn_s_c22,
        "lgt_wn_c22_minus_best_muonc_6seed": comp["wn_c22_minus_mc_pick_6seed"]["mean"],
        "lgt_muonc_s_minus_muonc_c1_6seed": mc_s_gain,
        "lgt_outcome_code": outcome,
        "mc_pick_is_s": float(mc_pick == "mc_s"),
        "mc_pick3_cell": float(MC_CELLS.index(mc_pick3)),
        "entries_found": float(len(entries)),
        "entries_missing": float(len(missing)),
        "entries_off_set_hardware": float(sum(1 for e in entries.values() if e.get("hardware") != hardware)),
        "read_errors": float(errors),
    }
    for name, p in comp.items():
        for st in ("mean", "sd", "lo95", "hi95", "n"):
            if st in p:
                metrics[f"{name}/{st}"] = float(p[st])
    for cell, m in {**wn_tune, **mc_tune}.items():
        metrics[f"tune_s0_2/{cell}"] = m
    reps = {k: scale_report(e) for k, e in entries.items()}
    for cell in CELLS:
        if cell != MC_REF:
            dt, dp = diffs(cell, MC_REF, "train_loss_last50"), diffs(cell, MC_REF)
            off = stats({s: dt[s] - dp[s] for s in dt if s in dp})
            for st in ("mean", "lo95", "hi95"):
                if st in off:
                    metrics[f"offset_vs_mc_c1/{cell}/{st}"] = float(off[st])
            pt = stats(dt)
            if "mean" in pt:
                metrics[f"train_last50/{cell}_minus_mc_c1/mean"] = float(pt["mean"])
        if (m := _mean_on(entries, cell, SEEDS)) is not None:
            metrics[f"{cell}/paloma_mean_6seed"] = m
        rows = [reps[(cell, s)] for s in SEEDS if (cell, s) in reps and "effective_logit_scale_end" in reps[(cell, s)]]
        for key in ("effective_logit_scale_end", "head_norm_end", "final_norm_gain_end"):
            if rows:
                metrics[f"{cell}/log_{key}"] = statistics.fmean(math.log(r[key]) for r in rows)
        if rows:
            metrics[f"{cell}/head_norm_end_over_start"] = statistics.fmean(r["head_norm_end"] / r["head_norm_start"] for r in rows)
        for key in ("logit_log_temp_end", "logit_log_temp_max", "logit_log_temp_min",
                    *(f"logit_log_temp_at_{f:g}" for f in (0.1, 0.3, 0.5, 0.79, 1.0))):  # fmt: skip
            if vals := [r[key] for r in rows if key in r]:
                metrics[f"{cell}/{key}"] = statistics.fmean(vals)
        if f"{cell}/logit_log_temp_end" in metrics:
            metrics[f"{cell}/logit_temp_end_geomean"] = math.exp(metrics[f"{cell}/logit_log_temp_end"])
        for s in SEEDS:
            if (cell, s) in entries:
                metrics[f"loss/{cell}/s{s}"] = entries[(cell, s)]["paloma_macro_loss"]
                metrics[f"train50/{cell}/s{s}"] = entries[(cell, s)]["train_loss_last50"]
                if "logit_log_temp_end" in reps[(cell, s)]:
                    metrics[f"logit_log_temp_end/{cell}/s{s}"] = reps[(cell, s)]["logit_log_temp_end"]
    for cell in CELLS:
        if f"{cell}/log_effective_logit_scale_end" in metrics and f"{MC_REF}/log_effective_logit_scale_end" in metrics:
            metrics[f"dlog_effective_logit_scale_end/{cell}_minus_mc_c1"] = (
                metrics[f"{cell}/log_effective_logit_scale_end"] - metrics[f"{MC_REF}/log_effective_logit_scale_end"])
    if "wn_s/logit_log_temp_end" in metrics:
        metrics["wn_s_log_temp_end_over_log_c22"] = metrics["wn_s/logit_log_temp_end"] / math.log(LGS_LOGIT_MULT)
    metrics["validation_loss"] = metrics.get("wn_s/paloma_mean_6seed")
    state: dict = {"hardware_set": hardware, "index": index_name, "hardware_check_pairs": hw_check,
                   "picks": {"mc": mc_pick, "mc3": mc_pick3}, "labels": {c: CELLS[c][0] for c in CELLS}}  # fmt: skip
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
    state["note"] = ("E = logit_mult x exp(s) x |W_head|_F x |g_final_norm|_2 (tdg_read's proxy; s = 0 without the learned "
                     "temperature). effective_angular_step, update_tangent_norm and radial_update are not logged by the "
                     "recipe (rot_read.py derives the angle).")  # fmt: skip
    urls = [e.get("tracking_url") for e in entries.values() if e.get("tracking_url")]
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": urls[0] if urls else "",
              "comparisons": comp, "missing": [list(k) for k in missing], "tracking_urls": urls}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(result, indent=1, sort_keys=True))
    log(f"lgt: wn_s - wn_c1 {wn_s_c1:+.5f}, wn_s - wn_c22 {wn_s_c22:+.5f}, wn_c22 - {mc_pick} "
        f"{metrics['lgt_wn_c22_minus_best_muonc_6seed']:+.5f}, mc_s - mc_c1 {mc_s_gain:+.5f}; outcome {outcome}; "
        f"missing {len(missing)}")


def check() -> None:
    """CPU code check, no training: pytest and every cell's config as its arm builds it. Each learned-s cell equals its
    carrier's c = 1 cell except the two ``learned_logit_temp`` flags; each c cell except ``logit_mult``."""
    import dataclasses
    import re
    import subprocess

    from experiments.belay_loop.speedrun_arm import build_config, store

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "-rfE", "--tb=short", "-o", "addopts=", "-p", "no:cacheprovider",
         "experiments/belay_loop/test_lgt.py", "experiments/grug/fast_track/test_logit_mult.py",
         "experiments/belay_loop/test_law_head.py"],
        capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )  # fmt: skip
    output = proc.stdout + proc.stderr
    (run_dir() / "pytest.txt").write_text(output)
    print(output[-8000:])
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", output)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", output)) else 0
    built = {}
    for cell, (label, extra) in CELLS.items():
        config, _ = build_config(SPEC[cell][0], 0, BASELINE_STEPS, f"checklgt-{label}", f"{store()}/checklgt/{label}",
                                 "d512", extra)  # fmt: skip
        built[cell] = config
    checks: dict = {}
    for cell, cfg in built.items():
        ref = built[WN_REF if cell in WN_CELLS else MC_REF]
        checks[f"{cell}/logit_mult_is_c"] = abs(cfg.model.logit_mult - SPEC[cell][1]) < 1e-12
        checks[f"{cell}/same_steps_batch_seed"] = (cfg.trainer.trainer.num_train_steps == BASELINE_STEPS
                                                    and cfg.trainer.trainer.train_batch_size == ref.trainer.trainer.train_batch_size
                                                    and cfg.trainer.trainer.seed == ref.trainer.trainer.seed)  # fmt: skip
        checks[f"{cell}/same_data"] = sorted(cfg.data.components) == sorted(ref.data.components)
        learned = cell.endswith("_s")
        checks[f"{cell}/learned_flags"] = cfg.model.learned_logit_temp == learned == cfg.optimizer.learned_logit_temp
        model_ref = dataclasses.replace(cfg.model, logit_mult=1.0, learned_logit_temp=False)
        checks[f"{cell}/model_is_ref_but_head_scale"] = model_ref == ref.model
        opt_ref = dataclasses.replace(cfg.optimizer, learned_logit_temp=False,
                                      head_law_decay=None if cell == "wn_law" else cfg.optimizer.head_law_decay)  # fmt: skip
        checks[f"{cell}/optimizer_is_ref_but_head_rule"] = opt_ref == ref.optimizer
        if cell == "wn_law":
            checks[f"{cell}/head_law_0.05"] = cfg.optimizer.head_law_decay == 0.05
        else:
            checks[f"{cell}/no_law_head"] = cfg.optimizer.head_law_decay is None
    wn, mc = built[WN_REF].optimizer, built[MC_REF].optimizer
    checks["wn_is_nonsi_tld_r0_2.83"] = wn.radial_muonh == "nonsi" and abs(wn.radial_r0_mult - R0) < 1e-12 and wn.anneal_on
    checks["mc_is_muonc_l0.2"] = (mc.muonc and mc.muonw_matrix_weight_decay == 0.2 and mc.muonw_aux_weight_decay == 0.05
                                  and mc.anneal_on and mc.muonw_head_lr_mult == 1.0)  # fmt: skip
    checks["wn_c22_is_lgs_cell"] = CELLS["wn_c22"][0] == "nonsi-tld-lgs-m1-r1-i2.82843"
    checks["mc_c1_is_lgd_bar"] = CELLS["mc_c1"][0] == "muonc-tld-m1-w0.2-a0.05"
    ok = proc.returncode == 0 and failed == 0 and passed >= 10 and all(checks.values())
    metrics = {"lgt_check_pass": float(ok), "pytest_exit": float(proc.returncode), "passed": float(passed),
               "failed": float(failed), **{f"check/{k}": float(v) for k, v in checks.items()}}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps({"metrics": metrics, "state": {"labels": {c: CELLS[c][0] for c in CELLS}},
                                                       "cost": 0.0, "tracking_url": ""}, indent=1, sort_keys=True))  # fmt: skip
    log(f"lgt check: pytest {passed} passed {failed} failed (exit {proc.returncode}); "
        f"failed checks {[k for k, v in checks.items() if not v]}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("lgt check failed")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"smoke": smoke, "read": read, "check": check}[mode]()
    sys.stdout.flush()
    os._exit(0)
