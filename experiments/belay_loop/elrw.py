# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node elrw: at the Belay d512 speedrun (3030 steps), do hold-then-drop ELR shapes (more angle area than the
recipe) or decay-to-zero beat the frozen MuonC + tl-d bar at fixed peak and step count?

Carrier: nonsi + tl-d at r0 x2.83, LR x1 (bsx's nonsi-tld), d512, 3030 steps, peak and warmup (1%) fixed. A shape
replaces the whole post-warmup angular-step path of every MuonH matrix and (ELR_HEAD=g) of the AdamH head; the
log-radius rate and the Adam fallbacks keep the recipe's schedule. u = post-warmup progress.

  cell        shape                                                                       env
  control-tld nonsi + tl-d unchanged (power-0.7 decay to 0.05, s^2 matrix + head anneal)  -
  control-bar frozen bar: MuonC + tl-d, decay 0.2, aux 0.05, LR x1, start x2.83 (mci)     -
  wsd05       hold the peak to u = 0.5, then (1 - x)^1.5 to 0 (Li et al. 2602.06797)      ELR_SHAPE=wsd0.5 ELR_HEAD=g
  wsd02       hold the peak to u = 0.8, then the same tail                                ELR_SHAPE=wsd0.2 ELR_HEAD=g
  hold1t      hold the peak to u0 = 0.79365, then 1/(1 + 19 x), ends at 0.05 (j12158)    ELR_SHAPE=hold1t ELR_HEAD=g
  d2z         the recipe's own path (1 - u^0.7, tl-d's s^2 anneals) with floor 0          ELR_SHAPE=d2z ELR_HEAD=1
  wsd05m      labelled extra: wsd05 on the matrices only, head on tl-d's path             ELR_SHAPE=wsd0.5
  hold1tm     labelled extra: hold1t on the matrices only, head on tl-d's path            ELR_SHAPE=hold1t
Seeds 0-2, one 8xH100 host each, index ``index-elrw-h100``.

Area null (written before any training arm ran; t0237): the bnt nonsi peak response, L(x) = 3.0309 + 0.0334 x^2 -
0.0045 x with x = log2(LR multiplier), read with x = log2(matrix-angle area / control-tld's area). ``AREA_NULL`` holds
each cell's area ratio and predicted delta vs control-tld. A shape helps beyond its area only if its measured delta is
below its null.

Read (paired by seed, same-hardware pairs; fixed before the arms ran):
  <cell>_minus_bar, <cell>_minus_control           paired mean, sd, 95% interval, per seed
  best_shape_minus_bar / _control                  min over the four main shapes of the paired mean   [elrwp1/elrwp2]
  wins_best_vs_bar                                 seeds (of 3) where the best shape is below control-bar
  <cell>_area_null_deviation                       (cell - control-tld) - AREA_NULL delta
  <cell>_midrun_train_gap                          train loss mean over steps [1500, 1560) minus control-tld's
  controls: control-tld vs bsx's 3.030 level, control-bar vs mci's 3.0254 (GB200), both reported

Modes (``ARM_MODULE=experiments.belay_loop.elrw bash experiments/belay_loop/arm.sh cpu <mode>``):
  check  (CPU) pytest test_elr_shape.py; every cell's config as its arm builds it (diffs vs control-tld) and its
         scheduled matrix and head paths, which must match AREA_NULL's areas.
  read   (CPU) waits up to LAD_WAIT_H hours for the index entries, then the read above.
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import sys
import time

from experiments.belay_loop.lgs import stats
from experiments.belay_loop.speedrun_arm import ladder_label, log, progress, read_json, run_dir

R0 = 2.8284271247461903
INDEX_ROOT = "s3://marin-us-east-04a/kaiyuew/research-loop"
INDEX = "index-elrw-h100"
RUNG, STEPS, RUNG_STEPS = "d512", 3030, 10767
SEEDS = (0, 1, 2)
MAIN_SHAPES = ("wsd05", "wsd02", "hold1t", "d2z")
EXTRA_SHAPES = ("wsd05m", "hold1tm")
# cell -> (variant, ELR_SHAPE or None, ELR_HEAD)
CELLS = {
    "control-tld": ("nonsi-tld", None, "0"),
    "control-bar": ("muonc-tld", None, "0"),
    "wsd05": ("nonsi-tld", "wsd0.5", "g"),
    "wsd02": ("nonsi-tld", "wsd0.2", "g"),
    "hold1t": ("nonsi-tld", "hold1t", "g"),
    "d2z": ("nonsi-tld", "d2z", "1"),
    "wsd05m": ("nonsi-tld", "wsd0.5", "0"),
    "hold1tm": ("nonsi-tld", "hold1t", "0"),
}
BAR = dict(lr_mult=1.0, matrix_wd=0.2, aux_wd=0.05)
# Pre-registered (computed before any training arm, pure Python from the schedule rules at 3030 steps; check verifies
# them against the built configs): matrix-angle area / control-tld's (0.43424 x peak x N), head-area ratio, and the
# area-null delta vs control-tld from the bnt quadratic.
BNT = (3.0309, 0.0334, -0.0045)
AREA_NULL = {
    "control-tld": {"matrix_area_ratio": 1.000, "head_area_ratio": 1.000},
    "d2z": {"matrix_area_ratio": 0.938, "head_area_ratio": 0.930},
    "wsd05": {"matrix_area_ratio": 1.607, "head_area_ratio": 2.694},
    "wsd02": {"matrix_area_ratio": 2.018, "head_area_ratio": 3.381},
    "hold1t": {"matrix_area_ratio": 1.895, "head_area_ratio": 3.176},
    "wsd05m": {"matrix_area_ratio": 1.607, "head_area_ratio": 1.000},
    "hold1tm": {"matrix_area_ratio": 1.895, "head_area_ratio": 1.000},
}
CONTROL_LEVELS = {"control-tld": (3.030, 0.006), "control-bar": (3.0254, 0.006)}
MID_WINDOW = (1500, 1560)  # u = 0.5 of the post-warmup run (step 1530)
MARK_WINDOWS = {"0.25": (750, 790), "0.5": MID_WINDOW, "0.75": (2260, 2300), "0.9": (2710, 2750)}


def null_delta(ratio: float) -> float:
    x = math.log2(ratio)
    return BNT[1] * x * x + BNT[2] * x


def cell_label(cell: str) -> tuple[str, tuple[str, ...]]:
    """The label and --opt-set extras exactly as ``speedrun_arm.ladder`` builds them for this cell's command."""
    variant, shape, head = CELLS[cell]
    if variant == "muonc-tld":
        return ladder_label(variant, BAR["lr_mult"], BAR["matrix_wd"], BAR["aux_wd"], STEPS, mc_init_mult=R0)
    label, extra = ladder_label(variant, 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    if shape is not None:
        extra += (f"matrix_elr_shape={shape}",) + {
            "0": (), "1": ("head_elr_shape=true",), "g": ("head_elr_shape=true", "head_elr_power=1.0")}[head]
        label += f"-e{shape}" + {"0": "", "1": "h", "g": "hg"}[head]
    return label, extra


def tag(cell: str, seed: int) -> str:
    return f"{RUNG}-{cell_label(cell)[0]}-s{seed}-n{STEPS}"


def arm_command(cell: str, seed: int) -> str:
    variant, shape, head = CELLS[cell]
    env = f"env LAD_INDEX={INDEX_ROOT}/{INDEX}"
    if shape is not None:
        env += f" ELR_SHAPE={shape}" + (f" ELR_HEAD={head}" if head != "0" else "")
    cmd = f"{env} bash experiments/belay_loop/arm.sh gpu ladder --rung {RUNG} --num-steps {STEPS} --variant {variant} --seed {seed}"
    if variant == "muonc-tld":
        return cmd + f" --lr-mult 1.0 --matrix-wd {BAR['matrix_wd']} --aux-wd {BAR['aux_wd']} --mc-init-mult {R0!r}"
    return cmd + f" --r0-mult {R0!r}"


def window_mean(entry: dict, lo: int, hi: int) -> float | None:
    blocks = entry.get("train_loss_every10") or {}
    vals = [v for k, v in blocks.items() if lo <= int(k) < hi]
    return statistics.fmean(vals) if vals else None


def read() -> None:
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "10")) * 3600
    want = {(c, s): f"{INDEX_ROOT}/{INDEX}/{tag(c, s)}.json" for c in CELLS for s in SEEDS}
    entries: dict = {}
    errors = 0
    while True:
        for k, url in want.items():
            if k in entries:
                continue
            try:
                e = read_json(url)
            except Exception as exc:  # noqa: BLE001
                log(f"{url} unreadable now: {exc!r}")
                errors += 1
                e = None
            if e and e.get("paloma_macro_loss") is not None and e.get("num_steps") == STEPS:
                entries[k] = e
        missing = [k for k in want if k not in entries]
        progress(len(entries) / len(want), found=len(entries), missing=len(missing))
        if not missing or time.time() > deadline:
            break
        log(f"elrw read: waiting for {len(missing)} entries: {missing}")
        time.sleep(300)
    table = {c: {s: e for (cc, s), e in entries.items() if cc == c} for c in CELLS}
    for (c, s), e in sorted(entries.items()):
        log(f"{c} s{s}: paloma {e['paloma_macro_loss']:.5f} mid-train {window_mean(e, *MID_WINDOW)} hw {e.get('hardware')} "
            f"run {e.get('loop_run_id')} resumed {e.get('resumed')}")  # fmt: skip

    def diffs(a: str, b: str, key=lambda e: e.get("paloma_macro_loss")) -> dict:
        out = {}
        for s in SEEDS:
            ea, eb = table[a].get(s), table[b].get(s)
            if not ea or not eb or ea.get("hardware") != eb.get("hardware"):
                continue
            va, vb = key(ea), key(eb)
            if va is not None and vb is not None:
                out[s] = va - vb
        return out

    metrics: dict = {}
    state: dict = {"index": INDEX, "steps": STEPS, "seeds": list(SEEDS), "labels": {c: cell_label(c)[0] for c in CELLS},
                   "area_null": AREA_NULL, "bnt_quadratic": BNT}  # fmt: skip
    comp: dict = {}
    for c in CELLS:
        if c.startswith("control"):
            continue
        for ref, name in (("control-bar", "bar"), ("control-tld", "control")):
            comp[f"{c}_minus_{name}"] = stats(diffs(c, ref))
        if c in AREA_NULL and "mean" in comp[f"{c}_minus_control"]:
            nd = null_delta(AREA_NULL[c]["matrix_area_ratio"])
            metrics[f"{c}_area_null_delta"] = nd
            metrics[f"{c}_area_null_deviation"] = comp[f"{c}_minus_control"]["mean"] - nd
        for mark, (lo, hi) in MARK_WINDOWS.items():
            p = stats(diffs(c, "control-tld", key=lambda e, lo=lo, hi=hi: window_mean(e, lo, hi)))
            if "mean" in p:
                metrics[f"{c}_train_gap_u{mark}"] = p["mean"]
        if f"{c}_train_gap_u0.5" in metrics:
            metrics[f"{c}_midrun_train_gap"] = metrics[f"{c}_train_gap_u0.5"]
    comp["control-tld_minus_bar"] = stats(diffs("control-tld", "control-bar"))
    for name, p in comp.items():
        for st in ("mean", "sd", "lo95", "hi95", "n"):
            if st in p:
                metrics[f"{name}/{st}"] = float(p[st])
        for s, v in p.get("per_seed", {}).items():
            metrics[f"{name}/s{s}"] = v
    full = [c for c in MAIN_SHAPES if comp[f"{c}_minus_bar"].get("n", 0) == len(SEEDS)]
    if not full or comp["control-tld_minus_bar"].get("n", 0) < len(SEEDS):
        raise SystemExit(f"elrw read: complete same-hardware pairs only for {full}; missing {missing}; no result")
    best_bar = min(full, key=lambda c: comp[f"{c}_minus_bar"]["mean"])
    best_ctl = min(full, key=lambda c: comp[f"{c}_minus_control"]["mean"])
    metrics["best_shape_minus_bar"] = comp[f"{best_bar}_minus_bar"]["mean"]
    metrics["best_shape_minus_control"] = comp[f"{best_ctl}_minus_control"]["mean"]
    metrics["wins_best_vs_bar"] = float(sum(v < 0 for v in comp[f"{best_bar}_minus_bar"]["per_seed"].values()))
    metrics["shapes_complete"] = float(len(full))
    state["best_shape_vs_bar"], state["best_shape_vs_control"] = best_bar, best_ctl
    for c, (level, tol) in CONTROL_LEVELS.items():
        vals = [e["paloma_macro_loss"] for e in table[c].values()]
        if vals:
            metrics[f"{c}/paloma_mean"] = statistics.fmean(vals)
            metrics[f"{c}_minus_known_level"] = statistics.fmean(vals) - level
            metrics[f"{c}_reproduces"] = float(abs(statistics.fmean(vals) - level) <= tol)
    metrics["validation_loss"] = statistics.fmean(e["paloma_macro_loss"] for e in table[best_bar].values())
    for c, by_seed in table.items():
        if not by_seed:
            continue
        vals = [e["paloma_macro_loss"] for e in by_seed.values()]
        metrics[f"{c}/paloma_mean"] = statistics.fmean(vals)
        for s, e in by_seed.items():
            metrics[f"loss/{c}/s{s}"] = e["paloma_macro_loss"]
        state[f"{c}/validation_loss"] = statistics.fmean(vals)
        if tps := [e["tokens_per_second"] for e in by_seed.values() if e.get("tokens_per_second")]:
            state[f"{c}/tokens_per_second"] = statistics.fmean(tps)
        hn = [((e.get("hidden_series") or {}).get("final") or {}).get("hidden/norm_total") for e in by_seed.values()]
        if hn := [v for v in hn if v]:
            state[f"{c}/weight_matrix_norm_total_end"] = statistics.fmean(hn)
        fams: dict = {}
        for e in by_seed.values():
            for f, marks in (e.get("family_norm_marks") or {}).items():
                if marks.get("end", {}).get("norm"):
                    fams.setdefault(f, []).append(marks["end"]["norm"])
        for f, v in fams.items():
            state[f"weight_matrix_norm/{c}/{f}/end"] = statistics.fmean(v)
        radii: dict = {}
        for e in by_seed.values():
            for f, r in (e.get("family_radius_ratio") or {}).items():
                radii.setdefault(f, []).append(r)
        for f, v in radii.items():
            state[f"radius_ratio/{c}/{f}"] = statistics.fmean(v)
        curve: dict = {}
        for e in by_seed.values():
            for k, v in (e.get("train_loss_every10") or {}).items():
                if int(k) % 100 == 0:
                    curve.setdefault(int(k), []).append(v)
        state[f"train_loss_every100/{c}"] = {str(k): statistics.fmean(v) for k, v in sorted(curve.items())}
    state["effective_angular_step"] = ("scheduled: on the sphere the matrix angle per step is the injected angle_lr "
                                       "(see check's paths); update_tangent_norm, radial_update and gradient_alignment "
                                       "are not logged by the recipe")  # fmt: skip
    state["missing"] = [f"{c}/s{s}" for c, s in missing]
    metrics.update(entries_found=float(len(entries)), entries_missing=float(len(missing)), read_errors=float(errors))
    urls = [e.get("tracking_url") for e in entries.values() if e.get("tracking_url")]
    result = {"metrics": {k: v for k, v in metrics.items() if v is not None}, "state": state, "cost": 0.0,
              "tracking_url": (urls or [""])[0], "comparisons": comp, "tracking_urls": urls}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(result, indent=1, sort_keys=True))
    log(f"elrw: best vs bar {best_bar} {metrics['best_shape_minus_bar']:+.5f}, best vs control {best_ctl} "
        f"{metrics['best_shape_minus_control']:+.5f}; missing {len(missing)}")


def check() -> None:
    """CPU, no training: pytest, every cell's config as its arm builds it, and the scheduled paths against AREA_NULL."""
    import dataclasses
    import subprocess

    import numpy as np

    from experiments.belay_loop.speedrun_arm import build_config, store

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "-rfE", "--tb=short", "-o", "addopts=", "-p", "no:cacheprovider",
         "experiments/belay_loop/test_elr_shape.py"],
        capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )  # fmt: skip
    output = proc.stdout + proc.stderr
    (run_dir() / "pytest.txt").write_text(output)
    print(output[-6000:])
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", output)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", output)) else 0
    checks: dict = {}
    metrics: dict = {}
    built = {}
    for c in CELLS:
        lab, extra = cell_label(c)
        built[c], _ = build_config(CELLS[c][0], 0, STEPS, f"checkelrw-{lab}", f"{store()}/checkelrw/{lab}", RUNG, extra)
        log(f"{c}: label {lab} tag {tag(c, 0)} extra {extra}")
    ctrl = built["control-tld"].optimizer

    def differs(a, b):
        return {f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}

    ts = np.arange(STEPS)
    paths = {}
    for c, cfg in built.items():
        o = cfg.optimizer
        sch = o.annealed_schedules(STEPS)
        paths[c] = {k: np.asarray(sch[k](ts), np.float64) / o.learning_rate for k in ("angle_lr", "head_lr")}
        checks[f"{c}/same_model_steps_batch"] = (cfg.model == built["control-tld"].model
                                                 and cfg.trainer.trainer.num_train_steps == STEPS
                                                 and cfg.trainer.trainer.train_batch_size
                                                 == built["control-tld"].trainer.trainer.train_batch_size)  # fmt: skip
        if c == "control-bar":
            checks[f"{c}/frozen_bar"] = (o.muonw and o.muonc and o.muonw_matrix_weight_decay == 0.2
                                         and o.muonw_aux_weight_decay == 0.05 and o.muonw_init_mult == R0
                                         and o.matrix_elr_shape is None)  # fmt: skip
            continue
        shape, head = CELLS[c][1], CELLS[c][2]
        want = set() if shape is None else {"matrix_elr_shape"} | ({"head_elr_shape"} if head != "0" else set()) | (
            {"head_elr_power"} if head == "g" else set())
        checks[f"{c}/differs_only_in_shape"] = differs(o, ctrl) == want
        checks[f"{c}/same_peak"] = o.learning_rate == ctrl.learning_rate
        checks[f"{c}/radius_rate_unchanged"] = all(
            float(o.muonh_schedule(STEPS)(t)) == float(ctrl.muonh_schedule(STEPS)(t)) for t in (0, 30, 1530, 3029))
    a0 = float(np.mean(paths["control-tld"]["angle_lr"]))
    h0 = float(np.mean(paths["control-tld"]["head_lr"]))
    metrics["control_matrix_area"] = a0
    metrics["control_head_area"] = h0
    for c, ref in AREA_NULL.items():
        ar = float(np.mean(paths[c]["angle_lr"])) / a0
        hr = float(np.mean(paths[c]["head_lr"])) / h0
        metrics[f"{c}/matrix_area_ratio"] = ar
        metrics[f"{c}/head_area_ratio"] = hr
        metrics[f"{c}/area_null_delta"] = null_delta(ar)
        checks[f"{c}/area_matches_preregistered"] = abs(ar - ref["matrix_area_ratio"]) < 2e-3 and abs(
            hr - ref["head_area_ratio"]) < 2e-3
        for frac in (0.25, 0.5, 0.75, 0.8, 0.9, 1.0):
            t = min(int(frac * STEPS), STEPS - 1)
            metrics[f"{c}/angle_factor_at_{frac}"] = float(paths[c]["angle_lr"][t])
            metrics[f"{c}/head_factor_at_{frac}"] = float(paths[c]["head_lr"][t])
    (run_dir() / "paths.json").write_text(json.dumps(
        {c: {k: [float(x) for x in v[::10]] for k, v in p.items()} for c, p in paths.items()}))
    ok = proc.returncode == 0 and failed == 0 and passed >= 10 and all(checks.values())
    metrics.update({"elrw_check_pass": float(ok), "pytest_exit": float(proc.returncode), "passed": float(passed),
                    "failed": float(failed), **{f"check/{k}": float(v) for k, v in checks.items()}})  # fmt: skip
    state = {"tags": {c: [tag(c, s) for s in SEEDS] for c in CELLS},
             "commands": {c: arm_command(c, 0) for c in CELLS}}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps({"metrics": metrics, "state": state, "cost": 0.0,
                                                       "tracking_url": ""}, indent=1, sort_keys=True))  # fmt: skip
    log(f"elrw check: pytest {passed} passed {failed} failed (exit {proc.returncode}); "
        f"failed checks {[k for k, v in checks.items() if not v]}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("elrw check failed")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"read": read, "check": check}[mode]()
    sys.stdout.flush()
    os._exit(0)
