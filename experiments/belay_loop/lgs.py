# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node lgs (q0170): does raising nonsi's end logit scale to MuonC's, by intervention, close its
train-over-Paloma offset, and what does it do to Paloma?

d512 speedrun (3030 steps, equal data), one commit (wn-base + this node). Two hardware sets, GB200 (index-lgs) and
8xH100 (index-lgs-h100), each read on its own (L136); the first set to complete all 18 arms counts.
Cells (index entries ``d512-<label>-s<seed>-n3030.json`` in ``LAD_INDEX`` = index-lgs), seeds 0-5:
  int   nonsi + tl-d, r0 x2.83, LR x1, with a fixed logit multiplier c = LGS_LOGIT_MULT = exp(0.79043) = 2.2043
        (model ``logit_mult``; z = c * (h @ W_head)); c is tdg's measured end ratio (r2275, bsx cell
        dlog_eff_end = -0.79043) of MuonC + tl-d lambda 0.4's effective logit scale to nonsi x2.83's, set before any run.
  ctrl  the same without c (bsx's / bn3's cell; control, expected to reproduce bn3's per-seed Paloma)
  bar   MuonC + tl-d, lambda 0.4, LR x1, aux decay 0.05 (bsx's bar; expected to reproduce bmt's per-seed Paloma)

Effective logit scale E = logit_mult x |W_head|_F x |g_final_norm|_2 (tdg_read's proxy; logits are (x_hat * g) @ W_head
with x_hat unit-RMS), from the head and gain norms the watch logs every 10 steps (``lgs_series``).

Read (rule fixed before any lgs arm ran), paired by seed (same seed = same batches), same-hardware pairs only:
  offset(X)          (train50_X - train50_bar) - (paloma_X - paloma_bar), per seed; mean, sd, 95% t interval
  closed fraction    1 - mean offset(int) / mean offset(ctrl)                  -> lgs_train_offset_closed_fraction
  int minus bar      Paloma macro loss, six seeds                              -> lgs_intervention_minus_bar_paloma_6seed
  also               int minus ctrl and int minus bar on Paloma and on last-50 train loss; ctrl minus bar; the end
                     (and mid-run, 30-60%) effective logit scale of each cell and log(E_int / E_bar), log(E_ctrl / E_bar);
                     how much of c the final-norm gain gave back (log g_int - log g_ctrl at the end).
  outcome code       0: offset closes >= 50% and Paloma holds or improves (int - ctrl Paloma < +0.002)
                     1: offset closes >= 50% but Paloma worsens by >= 0.002 (int - ctrl)
                     2: offset does not close (< 50%)

Modes (``ARM_MODULE=experiments.belay_loop.lgs bash experiments/belay_loop/arm.sh <gpu|cpu> <mode>``):
  smoke  (GPU) the control and the intervention, seed 0, stopped after 50 steps: E at the last common watch read
         <= step 50 must be c x the control's within 10%, and every logged train loss finite.
  read   (CPU) the node's read, waiting up to LAD_WAIT_H hours for the 18 index entries.
"""

from __future__ import annotations

import bisect
import json
import math
import os
import statistics
import sys
import time

from experiments.belay_loop.speedrun_arm import (BASELINE_STEPS, LAD_INDEX, LGS_LOGIT_MULT, ladder_label, log, progress,
                                                 read_json, run_dir, train_child, write_result)  # fmt: skip

R0 = 2.8284271247461903
SEEDS = (0, 1, 2, 3, 4, 5)
CELLS = {
    "int": ladder_label("nonsi-tld-lgs", 1.0, 0.1, 0.1, BASELINE_STEPS, r0_mult=R0),
    "ctrl": ladder_label("nonsi-tld", 1.0, 0.1, 0.1, BASELINE_STEPS, r0_mult=R0),
    "bar": ladder_label("muonc-tld", 1.0, 0.4, 0.05, BASELINE_STEPS),
}
VARIANT = {"int": "nonsi-tld-lgs", "ctrl": "nonsi-tld", "bar": "muonc-tld"}
HEAD, GAIN = "lgs/head_norm", "lgs/final_norm_gain"
LOG_TEMP = "lgs/log_temp"  # node lgt (speedrun_arm.LGT_LOG_TEMP_KEY)
MID = (0.30, 0.60)
SMOKE_STEPS = 50
SMOKE_TOL = 0.10
CLOSE_FRACTION = 0.5
PALOMA_WORSE = 0.002
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201)


def _series(summary: dict, key: str) -> dict[int, float]:
    return {int(s): float(v) for s, v in ((summary.get("lgs_series") or {}).get(key) or {}).items()}


def log_temp_at(summary: dict) -> dict[int, float]:
    """Node lgt: the learned log-temperature s at every logged step ({} when the run has none)."""
    return _series(summary, LOG_TEMP)


def eff_series(summary: dict) -> dict[int, float]:
    """E_t = logit_mult x exp(s_t) x |W_head| x |g| at every watch read where both norms were logged; s_t (node lgt's
    learned log-temperature) is the last logged s at or before the read, and 0 for a run without one."""
    c = float(summary.get("logit_mult") or 1.0)
    head, gain = _series(summary, HEAD), _series(summary, GAIN)
    temps = log_temp_at(summary)
    steps = sorted(temps)

    def s_at(step: int) -> float:
        if not temps:
            return 0.0
        i = bisect.bisect_right(steps, step) - 1
        return temps[steps[i]] if i >= 0 else 0.0

    return {s: c * math.exp(s_at(s)) * head[s] * gain[s] for s in sorted(head) if s in gain}


def scale_report(summary: dict) -> dict:
    """Per-arm metrics: the logit multiplier, end head norm, end gain, end and mid-run effective logit scale."""
    out: dict = {"logit_mult": float(summary.get("logit_mult") or 1.0)}
    eff = eff_series(summary)
    if not eff:
        return out
    head, gain = _series(summary, HEAD), _series(summary, GAIN)
    last = max(eff)
    steps = summary.get("num_steps") or BASELINE_STEPS
    mid = [math.log(v) for s, v in eff.items() if MID[0] * steps <= s <= MID[1] * steps and v > 0]
    out.update(head_norm_end=head[last], final_norm_gain_end=gain[last], effective_logit_scale_end=eff[last],
               effective_logit_scale_read_step=float(last), head_norm_start=head[min(head)],
               final_norm_gain_start=gain[min(gain)], effective_logit_scale_start=eff[min(eff)])  # fmt: skip
    if mid:
        out["log_effective_logit_scale_mid"] = statistics.fmean(mid)
    if temps := log_temp_at(summary):
        # Node lgt: the learned log-temperature's path (exp(s) is the learned logit multiplier).
        t_last = max(temps)
        out.update(logit_log_temp_end=temps[t_last], logit_temp_end=math.exp(temps[t_last]),
                   logit_log_temp_read_step=float(t_last), logit_log_temp_max=max(temps.values()),
                   logit_log_temp_min=min(temps.values()))  # fmt: skip
        for frac in (0.1, 0.3, 0.5, 0.79, 1.0):
            at = [t for t in temps if t <= frac * steps]
            if at:
                out[f"logit_log_temp_at_{frac:g}"] = temps[max(at)]
    return out


def stats(diffs: dict) -> dict:
    d = [diffs[s] for s in sorted(diffs)]
    out: dict = {"n": len(d), "per_seed": {str(s): diffs[s] for s in sorted(diffs)}}
    if d:
        out["mean"] = statistics.fmean(d)
    if len(d) > 1:
        sd = statistics.stdev(d)
        half = (T975[len(d) - 2] if len(d) - 1 <= len(T975) else 1.96) * sd / math.sqrt(len(d))
        out.update(sd=sd, lo95=out["mean"] - half, hi95=out["mean"] + half)
    return out


def smoke() -> None:
    """Control and intervention, seed 0, 50 steps each (the full run's schedule), then the E ratio check."""
    runs = {}
    for cell in ("ctrl", "int"):
        label, extra = CELLS[cell]
        tag = f"d512-{label}-s0-n{BASELINE_STEPS}-smoke{SMOKE_STEPS}"
        runs[cell] = train_child(VARIANT[cell], 0, BASELINE_STEPS, tag, 0.0, 1.0, rung="d512", extra_opt=extra,
                                 stop_after=SMOKE_STEPS)  # fmt: skip
    effs = {cell: eff_series(s) for cell, s in runs.items()}
    common = sorted(set(effs["ctrl"]) & set(effs["int"]))
    if not common:
        raise SystemExit(f"lgs smoke: no common head/gain norm reads (ctrl {sorted(effs['ctrl'])}, int {sorted(effs['int'])})")
    at = max(s for s in common if s <= SMOKE_STEPS) if any(s <= SMOKE_STEPS for s in common) else common[-1]
    ratio = effs["int"][at] / effs["ctrl"][at]
    first = common[0]
    ratio0 = effs["int"][first] / effs["ctrl"][first]
    losses = {cell: {int(k): v for k, v in s["train_loss_by_step"].items()} for cell, s in runs.items()}
    finite = all(math.isfinite(v) for ls in losses.values() for v in ls.values()) and all(losses.values())
    ok = finite and abs(ratio / LGS_LOGIT_MULT - 1.0) <= SMOKE_TOL
    metrics = {"lgs_smoke_pass": float(ok), "logit_mult_c": LGS_LOGIT_MULT, "eff_ratio_at_read": ratio,
               "eff_ratio_over_c": ratio / LGS_LOGIT_MULT, "eff_read_step": float(at), "eff_ratio_first_read": ratio0,
               "eff_first_read_step": float(first), "losses_finite": float(finite)}  # fmt: skip
    for cell, s in runs.items():
        ls = losses[cell]
        metrics[f"{cell}/train_loss_step0"] = ls.get(0)
        metrics[f"{cell}/train_loss_last"] = ls[max(ls)] if ls else None
        metrics[f"{cell}/effective_logit_scale_at_read"] = effs[cell][at]
        metrics[f"{cell}/head_norm_at_read"] = _series(s, HEAD).get(at)
        metrics[f"{cell}/final_norm_gain_at_read"] = _series(s, GAIN).get(at)
        metrics[f"{cell}/logit_mult"] = float(s.get("logit_mult") or 1.0)
        metrics[f"{cell}/step_time_s"] = s.get("step_time_s")
    state = {"tokens_per_second": runs["int"].get("tokens_per_second"), "validation_loss": None,
             "hardware": {c: s.get("hardware") for c, s in runs.items()},
             "effective_logit_scale_series": {c: {str(k): v for k, v in e.items()} for c, e in effs.items()},
             "tracking_urls": {c: s.get("tracking_url") for c, s in runs.items()}}  # fmt: skip
    write_result(metrics, state, runs["int"]["tracking_url"], {"labels": {c: CELLS[c][0] for c in CELLS}})
    log(f"lgs smoke: E_int/E_ctrl at step {at} = {ratio:.4f} (c {LGS_LOGIT_MULT:.4f}, first read {first}: {ratio0:.4f}), "
        f"finite {finite}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("lgs smoke failed")


# Each hardware set writes its own index (L136: scored only within its own hardware). index-lgs holds the GB200 set;
# index-lgs-h100 the 8xH100 copy set (planner j7904, infra j7906). Whichever set completes all 18 first counts.
READ_INDEXES = {"index-lgs": "GB200", "index-lgs-h100": "H100"}


def read() -> None:
    index_name = LAD_INDEX.rstrip("/").split("/")[-1]
    if index_name not in READ_INDEXES:
        raise SystemExit(f"LAD_INDEX must be one of {sorted(READ_INDEXES)}, got {LAD_INDEX}")
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "10")) * 3600
    keys = [(cell, s) for cell in CELLS for s in SEEDS]
    entries: dict = {}
    while True:
        for cell, s in keys:
            if (cell, s) in entries:
                continue
            url = f"{LAD_INDEX}/d512-{CELLS[cell][0]}-s{s}-n{BASELINE_STEPS}.json"
            try:
                e = read_json(url)
            except Exception as exc:  # noqa: BLE001
                log(f"{url} unreadable now: {exc!r}")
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

    def val(cell, s, key):
        e = entries.get((cell, s))
        return None if e is None else e.get(key)

    hw_check: list = []

    def diffs(a: str, b: str, key: str) -> dict:
        out = {}
        for s in SEEDS:
            x, y = val(a, s, key), val(b, s, key)
            if x is None or y is None:
                continue
            ha, hb = entries[(a, s)].get("hardware"), entries[(b, s)].get("hardware")
            if ha != hb:
                if key == "paloma_macro_loss":
                    hw_check.append({"seed": s, "pair": [a, b], "hw": [ha, hb], "diff": x - y})
                continue
            out[s] = x - y
        return out

    pal = {f"{a}_minus_{b}": stats(diffs(a, b, "paloma_macro_loss")) for a, b in (("int", "bar"), ("int", "ctrl"), ("ctrl", "bar"))}
    trn = {f"{a}_minus_{b}": stats(diffs(a, b, "train_loss_last50")) for a, b in (("int", "bar"), ("int", "ctrl"), ("ctrl", "bar"))}
    offsets = {}
    for cell in ("int", "ctrl"):
        dt, dp = diffs(cell, "bar", "train_loss_last50"), diffs(cell, "bar", "paloma_macro_loss")
        offsets[cell] = stats({s: dt[s] - dp[s] for s in dt if s in dp})
    if pal["int_minus_bar"].get("n", 0) < 2 or offsets["ctrl"].get("n", 0) < 2:
        raise SystemExit(f"lgs read: too few same-hardware pairs (int-bar n={pal['int_minus_bar'].get('n')}, "
                         f"ctrl offset n={offsets['ctrl'].get('n')}); missing {missing}; no result")  # fmt: skip
    off_i, off_c = offsets["int"]["mean"], offsets["ctrl"]["mean"]
    closed = 1.0 - off_i / off_c if off_c != 0 else float("nan")
    # The offset change int - ctrl, paired by seed (its own interval).
    d_off = stats({s: offsets["int"]["per_seed"][str(s)] - offsets["ctrl"]["per_seed"][str(s)] for s in SEEDS
                   if str(s) in offsets["int"]["per_seed"] and str(s) in offsets["ctrl"]["per_seed"]})  # fmt: skip
    pal_ic = pal["int_minus_ctrl"]["mean"]
    if closed >= CLOSE_FRACTION:
        outcome = 0.0 if pal_ic < PALOMA_WORSE else 1.0
    else:
        outcome = 2.0
    metrics: dict = {
        "lgs_train_offset_closed_fraction": closed,
        "lgs_intervention_minus_bar_paloma_6seed": pal["int_minus_bar"]["mean"],
        "lgs_outcome_code": outcome,
        "logit_mult_c": LGS_LOGIT_MULT,
        "entries_found": float(len(entries)),
        "entries_missing": float(len(missing)),
    }
    for name, p in (*(("paloma/" + k, v) for k, v in pal.items()), *(("train_last50/" + k, v) for k, v in trn.items()),
                    *(("offset/" + k, v) for k, v in offsets.items()), ("offset/int_minus_ctrl", d_off)):
        for st in ("mean", "sd", "lo95", "hi95", "n"):
            if st in p:
                metrics[f"{name}/{st}"] = float(p[st])
    # Effective logit scale per cell (end, mid-run) and the gain's give-back.
    state: dict = {"hardware": {f"{c}/s{s}": e.get("hardware") for (c, s), e in entries.items()}, "hardware_check_pairs": hw_check,
                   "hardware_set": READ_INDEXES[index_name], "index": index_name}
    metrics["entries_off_set_hardware"] = float(sum(1 for e in entries.values() if e.get("hardware") != READ_INDEXES[index_name]))
    reps = {k: scale_report(e) for k, e in entries.items()}
    for cell in CELLS:
        rows = [reps[(cell, s)] for s in SEEDS if (cell, s) in reps and "effective_logit_scale_end" in reps[(cell, s)]]
        for key in ("effective_logit_scale_end", "head_norm_end", "final_norm_gain_end"):
            if rows:
                metrics[f"{cell}/log_{key}"] = statistics.fmean(math.log(r[key]) for r in rows)
        if mids := [r["log_effective_logit_scale_mid"] for r in rows if "log_effective_logit_scale_mid" in r]:
            metrics[f"{cell}/log_effective_logit_scale_mid"] = statistics.fmean(mids)
        es = [entries[(cell, s)] for s in SEEDS if (cell, s) in entries]
        if es:
            metrics[f"{cell}/paloma_mean"] = statistics.fmean(e["paloma_macro_loss"] for e in es)
            metrics[f"{cell}/train_last50_mean"] = statistics.fmean(e["train_loss_last50"] for e in es)
            if tps := [e["tokens_per_second"] for e in es if e.get("tokens_per_second")]:
                state[f"{cell}/tokens_per_second"] = statistics.fmean(tps)
            state[f"{cell}/validation_loss"] = metrics[f"{cell}/paloma_mean"]
        for s in SEEDS:
            if (cell, s) in entries:
                metrics[f"loss/{cell}/s{s}"] = entries[(cell, s)]["paloma_macro_loss"]
                metrics[f"train50/{cell}/s{s}"] = entries[(cell, s)]["train_loss_last50"]
    for cell in ("int", "ctrl"):
        for key in ("effective_logit_scale_end", "head_norm_end", "final_norm_gain_end"):
            d = {s: math.log(reps[(cell, s)][key]) - math.log(reps[("bar", s)][key]) for s in SEEDS
                 if (cell, s) in reps and ("bar", s) in reps and key in reps[(cell, s)] and key in reps[("bar", s)]}  # fmt: skip
            if d:
                metrics[f"dlog_{key}/{cell}_minus_bar"] = statistics.fmean(d.values())
    d = {s: math.log(reps[("int", s)]["final_norm_gain_end"]) - math.log(reps[("ctrl", s)]["final_norm_gain_end"])
         for s in SEEDS if ("int", s) in reps and ("ctrl", s) in reps
         and "final_norm_gain_end" in reps[("int", s)] and "final_norm_gain_end" in reps[("ctrl", s)]}  # fmt: skip
    if d:
        metrics["dlog_final_norm_gain_end/int_minus_ctrl"] = statistics.fmean(d.values())
        metrics["gain_giveback_fraction_of_log_c"] = -statistics.fmean(d.values()) / math.log(LGS_LOGIT_MULT)
    if es := [entries[("int", s)] for s in SEEDS if ("int", s) in entries]:
        metrics["validation_loss"] = statistics.fmean(e["paloma_macro_loss"] for e in es)
    for (cell, s), e in entries.items():
        for fam, v in (e.get("family_radius_ratio") or {}).items():
            if v is not None and "stacked" not in fam:
                state.setdefault(f"{cell}/weight_matrix_norm_ratio/{fam}", []).append(v)
    for k in [k for k in state if "/weight_matrix_norm_ratio/" in k]:
        state[k] = statistics.fmean(state[k])
    state["effective_logit_scale_by_seed"] = {f"{c}/s{s}": r.get("effective_logit_scale_end") for (c, s), r in reps.items()}
    state["note"] = ("effective_angular_step is not logged by the recipe (rot_read.py derives it from the |W| paths); "
                     "E = logit_mult x |W_head|_F x |g_final_norm|_2 as tdg_read")  # fmt: skip
    urls = [e.get("tracking_url") for e in entries.values() if e.get("tracking_url")]
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": urls[0] if urls else "",
              "paloma": pal, "train_last50": trn, "offsets": offsets, "offset_int_minus_ctrl": d_off,
              "missing": [list(k) for k in missing], "tracking_urls": urls}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(result, indent=1, sort_keys=True))
    log(f"offset ctrl {off_c:+.5f}, int {off_i:+.5f}: closed {closed:.3f}; Paloma int-bar {pal['int_minus_bar']['mean']:+.5f} "
        f"int-ctrl {pal_ic:+.5f}; outcome {outcome}; missing {len(missing)}; hw-check pairs {len(hw_check)}")


def check() -> None:
    """CPU code check, no training: the unit tests (test_logit_mult.py) and the three cells' configs as the arms build
    them. The intervention may differ from the control only in the model's logit_mult (= c), with the identical
    optimizer, trainer, batch, steps, seed and data; the bar keeps logit_mult 1 and the control's model."""
    import dataclasses
    import re
    import subprocess

    from experiments.belay_loop.speedrun_arm import build_config, store

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rfE", "--tb=short", "-o", "addopts=", "-p", "no:cacheprovider",
         "experiments/grug/fast_track/test_logit_mult.py"],
        capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )  # fmt: skip
    output = proc.stdout + proc.stderr
    (run_dir() / "pytest.txt").write_text(output)
    print(output[-6000:])
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", output)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", output)) else 0
    built = {}
    for cell, (label, extra) in CELLS.items():
        config, _ = build_config(VARIANT[cell], 0, BASELINE_STEPS, f"checklgs-{label}", f"{store()}/checklgs/{label}", "d512",
                                 extra)  # fmt: skip
        built[cell] = config
    i, c, b = built["int"], built["ctrl"], built["bar"]
    ti, tc = i.trainer.trainer, c.trainer.trainer
    checks = {
        "int_logit_mult_is_c": i.model.logit_mult == LGS_LOGIT_MULT,
        "ctrl_and_bar_logit_mult_1": c.model.logit_mult == 1.0 and b.model.logit_mult == 1.0,
        "int_model_is_ctrl_but_logit_mult": dataclasses.replace(i.model, logit_mult=1.0) == c.model,
        "bar_model_is_ctrl": b.model == c.model,
        "int_optimizer_is_ctrl": i.optimizer == c.optimizer,
        "ctrl_is_nonsi_tld_r0_2.83": c.optimizer.radial_muonh == "nonsi" and abs(c.optimizer.radial_r0_mult - R0) < 1e-12
        and c.optimizer.anneal_on,
        "bar_is_muonc_l0.4": b.optimizer.muonc and b.optimizer.muonw_matrix_weight_decay == 0.4
        and b.optimizer.muonw_aux_weight_decay == 0.05 and b.optimizer.anneal_on,
        "same_batch_steps_seed": ti.train_batch_size == tc.train_batch_size and ti.num_train_steps == tc.num_train_steps
        == BASELINE_STEPS and ti.seed == tc.seed,
        "same_data": sorted(i.data.components) == sorted(c.data.components) == sorted(b.data.components),
    }
    ok = proc.returncode == 0 and failed == 0 and passed >= 4 and all(checks.values())
    metrics = {"lgs_check_pass": float(ok), "pytest_exit": float(proc.returncode), "passed": float(passed),
               "failed": float(failed), **{f"check/{k}": float(v) for k, v in checks.items()}}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps({"metrics": metrics, "state": {}, "cost": 0.0, "tracking_url": ""},
                                                      indent=1, sort_keys=True))  # fmt: skip
    log(f"lgs check: pytest {passed} passed {failed} failed (exit {proc.returncode}); {checks}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("lgs check failed")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"smoke": smoke, "read": read, "check": check}[mode]()
    sys.stdout.flush()
    os._exit(0)
