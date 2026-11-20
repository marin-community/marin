# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node lst (L177 + the 2026-11-20 10:00 ruling): does the constant-free learned head log-temperature s on
nonsi + tl-d beat tuned MuonC + tl-d (given the same learned temperature) on the Belay ladder, on fresh seeds at d512
and at the held-out rung d768, and does it replicate on a second hardware at the speedrun?

One commit: lgt's 70108b3cd (lgd's base plus the default-off ``learned_logit_temp``: z = exp(s) (h @ W_head), s a scalar
from 0, plain Adam at the head's tl-d LR, no decay) plus this module. No model or optimizer code changes. Every arm runs
``speedrun_arm ladder`` with PSN_SLICE_NORMS=1 (first and last per-slice weight norms kept in the summary).

Three self-contained sets, each on one hardware with its own bars, four cells each:
  wn_s   nonsi + tl-d, r0 x2.83, LR x1, rho x1, learned s            nonsi-tld-lgt
  wn_c1  the same without s (c = 1)                                  nonsi-tld
  mc_c1  MuonC + tl-d, lambda (set's), aux decay 0.05, LR x1         muonc-tld
  mc_s   the same with the learned s (equal freedom)                 muonc-tld-lgt
  set       rung   steps   seeds   MuonC lambda   hardware (index)
  d512      d512   10767   3-6     0.2 (lml)      8xH100   (index-lst-h100)
  d768      d768   30389   1-2     0.1 (lml3)     8xH100   (index-lst-h100)
  speedrun  d512    3030   0-5     0.2 (lgd)      4xGB200  (index-lst-gb200; lgt's set was H100)

Read (fixed before any arm ran), per set, paired by seed, same-hardware pairs only:
  best MuonC  the lower of mc_c1 / mc_s on the set's own all-seed mean (the conservative pick: it favours the bar)
  wns_minus_best_muonc   wn_s - best MuonC: mean, sd, two-sided 95% t interval, one-sided 95% upper bound, per-seed signs
  also wn_s - mc_c1, wn_s - mc_s, wn_s - wn_c1, wn_c1 - best MuonC, mc_s - mc_c1; train-over-Paloma offsets against
  mc_c1; per cell the s path (10/30/50/79/100%), E, head norm, final-norm gain; per-family radius ratios and the largest
  per-slice |log(last/first)| norm ratio (runaway check before any gap is read).
  d512 pass rule (revision 326's): mean(wn_s - best MuonC) <= -0.003 and its one-sided 95% upper bound < 0.
  d768 and speedrun are read as a held-out rung and a second hardware, with the per-seed signs.

Modes (``ARM_MODULE=experiments.belay_loop.lst bash experiments/belay_loop/arm.sh cpu <mode> [set]``):
  check        (CPU) pytest test_lgt.py / test_lst.py and every set's cell configs as their arms build them.
  read <set>   (CPU) one set's read, waiting up to LAD_WAIT_H hours for its index entries.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

from experiments.belay_loop.lgs import scale_report, stats
from experiments.belay_loop.speedrun_arm import LAD_INDEX, ladder_label, log, progress, read_json, run_dir

R0 = 2.8284271247461903
INDEX_ROOT = "s3://marin-us-east-04a/kaiyuew/research-loop"
# set -> (rung, steps, seeds, MuonC lambda, hardware, index)
SETS: dict = {
    "d512": ("d512", 10767, (3, 4, 5, 6), 0.2, "H100", "index-lst-h100"),
    "d768": ("d768", 30389, (1, 2), 0.1, "H100", "index-lst-h100"),
    "speedrun": ("d512", 3030, (0, 1, 2, 3, 4, 5), 0.2, "GB200", "index-lst-gb200"),
}
RUNG_STEPS = {"d512": 10767, "d768": 30389}
CELL_VARIANT = {"wn_s": "nonsi-tld-lgt", "wn_c1": "nonsi-tld", "mc_c1": "muonc-tld", "mc_s": "muonc-tld-lgt"}
CELLS = tuple(CELL_VARIANT)
MC_CELLS = ("mc_c1", "mc_s")
AUX_WD = 0.05
PASS_MEAN = -0.003
# one-sided 95% t quantiles by degrees of freedom 1..10
T95 = (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812)
METRIC = {
    "d512": "lst_d512_wns_minus_best_muonc_4seed",
    "d768": "lst_d768_wns_minus_best_muonc_2seed",
    "speedrun": "lst_speedrun_wns_minus_best_muonc_6seed",
}


def label(set_name: str, cell: str) -> tuple[str, tuple[str, ...]]:
    rung, steps, _, lam, _, _ = SETS[set_name]
    v = CELL_VARIANT[cell]
    if cell.startswith("wn_"):
        return ladder_label(v, 1.0, 0.1, 0.1, steps, r0_mult=R0)
    return ladder_label(v, 1.0, lam, AUX_WD, steps)


def tag(set_name: str, cell: str, seed: int) -> str:
    rung, steps = SETS[set_name][:2]
    return f"{rung}-{label(set_name, cell)[0]}-s{seed}" + ("" if steps == RUNG_STEPS[rung] else f"-n{steps}")


def arm_command(set_name: str, cell: str, seed: int) -> str:
    """The training arm's full command (what output.json sends)."""
    rung, steps, _, lam, _, index = SETS[set_name]
    cmd = (f"env LAD_INDEX={INDEX_ROOT}/{index} PSN_SLICE_NORMS=1 bash experiments/belay_loop/arm.sh gpu ladder "
           f"--rung {rung} --variant {CELL_VARIANT[cell]} --seed {seed}")  # fmt: skip
    if steps != RUNG_STEPS[rung]:
        cmd += f" --num-steps {steps}"
    if cell.startswith("wn_"):
        return cmd + f" --r0-mult {R0!r}"
    return cmd + f" --lr-mult 1.0 --matrix-wd {lam} --aux-wd {AUX_WD}"


def upper95(p: dict) -> float | None:
    if "sd" not in p or p["n"] < 2:
        return None
    return p["mean"] + T95[min(p["n"] - 2, len(T95) - 1)] * p["sd"] / math.sqrt(p["n"])


def slice_runaway(e: dict) -> tuple[float, str]:
    """The largest per-slice |log(last norm / first norm)| and its slice (PSN_SLICE_NORMS), else the families'."""
    first, last = e.get("param_norms_first") or {}, e.get("param_norms_last") or {}
    pairs = {k: (first[k], last[k]) for k in last if k in first and first[k] and last[k]}
    if not pairs:
        pairs = {k: (1.0, v) for k, v in (e.get("family_radius_ratio") or {}).items() if v}
    if not pairs:
        return float("nan"), ""
    k = max(pairs, key=lambda k: abs(math.log(pairs[k][1] / pairs[k][0])))
    return abs(math.log(pairs[k][1] / pairs[k][0])), k


def read() -> None:
    set_name = sys.argv[2] if len(sys.argv) > 2 else ""
    if set_name not in SETS:
        raise SystemExit(f"lst read: set must be one of {sorted(SETS)}")
    rung, steps, seeds, lam, hardware, index = SETS[set_name]
    index_name = LAD_INDEX.rstrip("/").split("/")[-1]
    if not index_name.startswith("index-lst"):
        raise SystemExit(f"lst read: LAD_INDEX must be an index-lst* index, got {LAD_INDEX}")
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "10")) * 3600
    keys = [(c, s) for c in CELLS for s in seeds]
    entries: dict = {}
    errors = 0
    while True:
        for c, s in keys:
            if (c, s) in entries:
                continue
            url = f"{LAD_INDEX}/{tag(set_name, c, s)}.json"
            try:
                e = read_json(url)
            except Exception as exc:  # noqa: BLE001
                log(f"{url} unreadable now: {exc!r}")
                errors += 1
                e = None
            if e and e.get("paloma_macro_loss") is not None and e.get("num_steps") == steps:
                entries[(c, s)] = e
        missing = [k for k in keys if k not in entries]
        progress(len(entries) / len(keys), found=len(entries), missing=len(missing))
        if not missing or time.time() > deadline:
            break
        log(f"lst {set_name}: waiting for {len(missing)} entries: {missing}")
        time.sleep(300)
    for (c, s), e in sorted(entries.items()):
        log(f"{set_name} {c} s{s}: paloma {e['paloma_macro_loss']:.5f} train50 {e.get('train_loss_last50')} "
            f"hw {e.get('hardware')} run {e.get('loop_run_id')} resumed {e.get('resumed')}")
    set_hw = statistics.mode([e.get("hardware") for e in entries.values()]) if entries else hardware
    off_set = sorted(f"{c}/s{s}:{e.get('hardware')}" for (c, s), e in entries.items() if e.get("hardware") != set_hw)

    def diffs(a: str, b: str, key: str = "paloma_macro_loss") -> dict:
        out = {}
        for s in seeds:
            ea, eb = entries.get((a, s)), entries.get((b, s))
            if not ea or not eb or ea.get(key) is None or eb.get(key) is None:
                continue
            if ea.get("hardware") != eb.get("hardware"):
                continue
            out[s] = ea[key] - eb[key]
        return out

    def mean_all(c: str) -> float | None:
        vals = [entries[(c, s)]["paloma_macro_loss"] for s in seeds if (c, s) in entries]
        return statistics.fmean(vals) if len(vals) == len(seeds) else None

    mc_means = {c: m for c in MC_CELLS if (m := mean_all(c)) is not None}
    if not mc_means or mean_all("wn_s") is None:
        raise SystemExit(f"lst read {set_name}: wn_s or both MuonC cells lack seeds {seeds} (missing {missing}); no result")
    best_mc = min(mc_means, key=mc_means.get)
    comp: dict = {
        "wns_minus_best_muonc": stats(diffs("wn_s", best_mc)),
        "wn_s_minus_mc_c1": stats(diffs("wn_s", "mc_c1")),
        "wn_s_minus_mc_s": stats(diffs("wn_s", "mc_s")),
        "wn_s_minus_wn_c1": stats(diffs("wn_s", "wn_c1")),
        "wn_c1_minus_best_muonc": stats(diffs("wn_c1", best_mc)),
        "wn_c1_minus_mc_c1": stats(diffs("wn_c1", "mc_c1")),
        "mc_s_minus_mc_c1": stats(diffs("mc_s", "mc_c1")),
    }
    main = comp["wns_minus_best_muonc"]
    if main.get("n", 0) < len(seeds):
        raise SystemExit(f"lst read {set_name}: {main.get('n', 0)} same-hardware pairs of {len(seeds)}; no result")
    n_tag = f"{len(seeds)}seed"
    metrics: dict = {
        METRIC[set_name]: main["mean"],
        f"lst_{set_name}_wns_minus_wnc1_{n_tag}": comp["wn_s_minus_wn_c1"].get("mean"),
        f"lst_{set_name}_muoncs_minus_muonc_{n_tag}": comp["mc_s_minus_mc_c1"].get("mean"),
        f"lst_{set_name}_wnc1_minus_best_muonc_{n_tag}": comp["wn_c1_minus_best_muonc"].get("mean"),
        f"lst_{set_name}_best_muonc_is_s": float(best_mc == "mc_s"),
        f"lst_{set_name}_wns_seeds_ahead": float(sum(1 for v in main["per_seed"].values() if v < 0)),
        "entries_found": float(len(entries)), "entries_missing": float(len(missing)),
        "entries_off_set_hardware": float(len(off_set)), "read_errors": float(errors),
    }  # fmt: skip
    up = upper95(main)
    if up is not None:
        metrics[f"lst_{set_name}_wns_minus_best_muonc_upper95"] = up
    if set_name == "d512":
        metrics["lst_d512_pass"] = float(main["mean"] <= PASS_MEAN and up is not None and up < 0)
    for name, p in comp.items():
        for st in ("mean", "sd", "lo95", "hi95", "n"):
            if st in p:
                metrics[f"{name}/{st}"] = float(p[st])
        if (u := upper95(p)) is not None:
            metrics[f"{name}/upper95_one_sided"] = u
        for s, v in p.get("per_seed", {}).items():
            metrics[f"{name}/s{s}"] = v
    reps = {k: scale_report(e) for k, e in entries.items()}
    state: dict = {"set": set_name, "rung": rung, "steps": steps, "seeds": list(seeds), "muonc_lambda": lam,
                   "hardware_set": set_hw, "off_set_entries": off_set, "index": index_name, "best_muonc": best_mc,
                   "labels": {c: label(set_name, c)[0] for c in CELLS}}  # fmt: skip
    for c in CELLS:
        if (m := mean_all(c)) is not None:
            metrics[f"{c}/paloma_mean"] = m
            state[f"{c}/validation_loss"] = m
        dt, dp = diffs(c, "mc_c1", "train_loss_last50"), diffs(c, "mc_c1")
        if c != "mc_c1" and (off := stats({s: dt[s] - dp[s] for s in dt if s in dp})).get("n"):
            metrics[f"offset_train_minus_paloma_vs_mc_c1/{c}/mean"] = float(off["mean"])
        rows = [reps[(c, s)] for s in seeds if (c, s) in reps and "effective_logit_scale_end" in reps[(c, s)]]
        for key in ("effective_logit_scale_end", "head_norm_end", "final_norm_gain_end"):
            if rows:
                metrics[f"{c}/log_{key}"] = statistics.fmean(math.log(r[key]) for r in rows)
        for key in ("logit_log_temp_end", "logit_log_temp_max", *(f"logit_log_temp_at_{f:g}" for f in (0.1, 0.3, 0.5, 0.79))):
            if vals := [r[key] for r in rows if key in r]:
                metrics[f"{c}/{key}"] = statistics.fmean(vals)
        run_aways = [slice_runaway(entries[(c, s)]) for s in seeds if (c, s) in entries]
        if run_aways:
            worst = max(run_aways, key=lambda t: t[0] if math.isfinite(t[0]) else -1)
            metrics[f"{c}/max_abs_log_slice_norm_ratio"] = worst[0]
            state[f"{c}/max_slice_norm_ratio_slice"] = worst[1]
        if tps := [entries[(c, s)]["tokens_per_second"] for s in seeds if entries.get((c, s), {}).get("tokens_per_second")]:
            state[f"{c}/tokens_per_second"] = statistics.fmean(tps)
        for s in seeds:
            if (c, s) in entries:
                metrics[f"loss/{c}/s{s}"] = entries[(c, s)]["paloma_macro_loss"]
                metrics[f"train50/{c}/s{s}"] = entries[(c, s)]["train_loss_last50"]
        fams: dict = {}
        for s in seeds:
            for fam, v in (entries.get((c, s), {}).get("family_radius_ratio") or {}).items():
                if v:
                    fams.setdefault(fam, []).append(v)
        for fam, vs in fams.items():
            state[f"{c}/weight_matrix_norm_ratio/{fam}"] = statistics.fmean(vs)
    for c in CELLS:
        if f"{c}/log_effective_logit_scale_end" in metrics and "mc_c1/log_effective_logit_scale_end" in metrics:
            metrics[f"dlog_effective_logit_scale_end/{c}_minus_mc_c1"] = (
                metrics[f"{c}/log_effective_logit_scale_end"] - metrics["mc_c1/log_effective_logit_scale_end"])
    metrics["validation_loss"] = metrics.get("wn_s/paloma_mean")
    state["validation_loss"] = metrics["validation_loss"]
    metrics = {k: v for k, v in metrics.items() if v is not None}
    state["note"] = ("E = exp(s) x |W_head|_F x |g_final_norm|_2 (s = 0 without the learned temperature). "
                     "effective_angular_step, update_tangent_norm and radial_update are not logged by the recipe "
                     "(rot_read.py derives the angle); weight norms are the per-family/per-slice ratios here.")  # fmt: skip
    urls = [e.get("tracking_url") for e in entries.values() if e.get("tracking_url")]
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": urls[0] if urls else "",
              "comparisons": comp, "missing": [list(k) for k in missing], "tracking_urls": urls}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(result, indent=1, sort_keys=True))
    log(f"lst {set_name}: wn_s - {best_mc} {main['mean']:+.5f} (upper95 {up}), per seed {main['per_seed']}; "
        f"wn_s - wn_c1 {comp['wn_s_minus_wn_c1'].get('mean')}, mc_s - mc_c1 {comp['mc_s_minus_mc_c1'].get('mean')}; "
        f"missing {len(missing)}")


def check() -> None:
    """CPU code check, no training: pytest, and every set's cell configs as their arms build them."""
    import dataclasses
    import re
    import subprocess

    from experiments.belay_loop.speedrun_arm import build_config, store, tld_start

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "-rfE", "--tb=short", "-o", "addopts=", "-p", "no:cacheprovider",
         "experiments/belay_loop/test_lgt.py", "experiments/belay_loop/test_lst.py"],
        capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )  # fmt: skip
    output = proc.stdout + proc.stderr
    (run_dir() / "pytest.txt").write_text(output)
    print(output[-8000:])
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", output)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", output)) else 0
    checks: dict = {}
    for set_name, (rung, steps, _, lam, _, _) in SETS.items():
        built = {}
        for c in CELLS:
            lab, extra = label(set_name, c)
            built[c], _ = build_config(CELL_VARIANT[c], 0, steps, f"checklst-{lab}", f"{store()}/checklst/{set_name}/{lab}",
                                       rung, extra)  # fmt: skip
        for c, cfg in built.items():
            ref = built["wn_c1" if c.startswith("wn_") else "mc_c1"]
            p = f"{set_name}/{c}"
            checks[f"{p}/steps"] = cfg.trainer.trainer.num_train_steps == steps
            checks[f"{p}/same_batch_seed_data"] = (cfg.trainer.trainer.train_batch_size == ref.trainer.trainer.train_batch_size
                                                   and cfg.trainer.trainer.seed == ref.trainer.trainer.seed
                                                   and sorted(cfg.data.components) == sorted(ref.data.components))  # fmt: skip
            learned = c.endswith("_s")
            checks[f"{p}/learned_flags"] = cfg.model.learned_logit_temp == learned == cfg.optimizer.learned_logit_temp
            checks[f"{p}/logit_mult_1"] = cfg.model.logit_mult == 1.0
            checks[f"{p}/model_is_ref_but_s"] = dataclasses.replace(cfg.model, learned_logit_temp=False) == ref.model
            checks[f"{p}/optimizer_is_ref_but_s"] = dataclasses.replace(cfg.optimizer, learned_logit_temp=False) == ref.optimizer
            checks[f"{p}/no_law_head"] = cfg.optimizer.head_law_decay is None
        wn, mc = built["wn_c1"].optimizer, built["mc_c1"].optimizer
        checks[f"{set_name}/wn_is_nonsi_tld_r0_2.83"] = (wn.radial_muonh == "nonsi" and abs(wn.radial_r0_mult - R0) < 1e-12
                                                         and wn.anneal_on)  # fmt: skip
        checks[f"{set_name}/mc_is_muonc_lambda"] = (mc.muonc and mc.muonw_matrix_weight_decay == lam
                                                    and mc.muonw_aux_weight_decay == AUX_WD and mc.anneal_on
                                                    and mc.muonw_head_lr_mult == 1.0)  # fmt: skip
        checks[f"{set_name}/anneal_start"] = all(f"matrix_anneal_start={tld_start(steps)}" in label(set_name, c)[1]
                                                 for c in CELLS)
        checks[f"{set_name}/tags_unique"] = len({tag(set_name, c, 0) for c in CELLS}) == len(CELLS)
    ok = proc.returncode == 0 and failed == 0 and passed >= 5 and all(checks.values())
    metrics = {"lst_check_pass": float(ok), "pytest_exit": float(proc.returncode), "passed": float(passed),
               "failed": float(failed), **{f"check/{k}": float(v) for k, v in checks.items()}}  # fmt: skip
    state = {"labels": {s: {c: label(s, c)[0] for c in CELLS} for s in SETS},
             "tags": {s: [tag(s, c, seed) for c in CELLS for seed in SETS[s][2]] for s in SETS}}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps({"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": ""},
                                                      indent=1, sort_keys=True))  # fmt: skip
    log(f"lst check: pytest {passed} passed {failed} failed (exit {proc.returncode}); "
        f"failed checks {[k for k, v in checks.items() if not v]}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("lst check failed")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"read": read, "check": check}[mode]()
    sys.stdout.flush()
    os._exit(0)
