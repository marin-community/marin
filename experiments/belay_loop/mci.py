# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node mci (q0213 part b, L195): does MuonC + tl-d started at its equilibrium size close the WN-minus-MuonC
gap? WN (nonsi + tl-d) has started at r0 x2.83 since bsx; MuonC has always started at the default init and grows to its
plateau over about 1/(lr lambda) steps. mci gives MuonC the same starting-size freedom.

One commit: lst's 3d19d3f44 plus the default-off ``muonw_init_mult`` / ``muonw_init_law`` (optimizer.py; ``ladder
--mc-init-mult`` / ``--mc-init-law``). At init every leaf of the ``muonh`` and ``kda_beta`` groups (all hidden Muon
matrices, scale-invariant ones included; head, embeddings and Adam groups untouched) is multiplied by m, or each of its
slices rescaled to the law ball's size at MuonC's own constants, kappa |U_slice|_typ with kappa = sqrt(39 e_max /
(2 lambda)), e_max the Muon matrices' peak LR and lambda = 0.2 (the L149 cap at lambda 0.2). The update rule is MuonC +
tl-d unchanged. Every arm runs ``speedrun_arm ladder`` with PSN_SLICE_NORMS=1; this commit also keeps every read of the
hidden-norm total and family norms (``hidden_series.paths``, every 100 steps) for the norm-path timing.

Cells (MuonC + tl-d, lambda 0.2, aux decay 0.05, LR x1, head x1):
  mc_x1     default init                      (own index; the same config as lst's mc_c1)
  mc_x283   init x2.83 (WN's r0 multiplier)
  mc_xlaw   init at the law size, per slice
Partner cells from lst's index on the same hardware: wn_s (nonsi + tl-d r0 x2.83 + learned s), wn_c1 (c = 1),
mc_c1 (MuonC + tl-d default), mc_s (MuonC + tl-d + learned s).

  set       rung  steps  seeds   own cells (seeds)                      hardware  own index        lst index
  speedrun  d512  3030   0-5     mc_x1, mc_x283, mc_xlaw (0-5)          GB200     index-mci-gb200  index-lst-gb200
  d512      d512  10767  3-10    mc_x283 (3-10), mc_x1 (7-10)           H100      index-mci-h100   index-lst-h100

The d512 default ("mc_def") is lst's mc_c1 on seeds 3-6 and this node's mc_x1 on seeds 7-10 (lst's seeds 7-10 were
planned in revision 466 but not sent when mci launched; a later lst copy on 7-10 is reported beside, not used).

Read (fixed before any arm ran), paired by seed, same-hardware pairs only:
  mci_<set>_muonc_x283_minus_default_<n>seed   mc_x283 - default (speedrun: own mc_x1; d512: mc_def)   [mcip1/mcip2]
  mci_speedrun_muonc_xlaw_minus_default_6seed  mc_xlaw - mc_x1
  default reproducibility: speedrun mc_x1 - lst mc_c1 (same config, same seed, two runs)
  best MuonC  the lowest all-seed mean among the MuonC cells, new ones included; before = among lst's (mc_c1, mc_s)
  wn_s - best MuonC (lst's rule: mean <= -0.003 and one-sided 95% upper bound < 0), wn_c1 - best MuonC, before and after
  norm path per cell: step at which the hidden-norm total first reaches 90% of its end value, and after which it stays
  within +-10% of it, as fractions of the run (lst's cells: from the 10/30/50/79/100% marks only); per-family medians;
  start/end family norms.
  Decision (node): WN minus best MuonC moving to >= -0.001 with x2.83 or law gaining >= 0.002 -> the transient was WN's
  edge; no gain -> WN's edge is not the transient.

Modes (``ARM_MODULE=experiments.belay_loop.mci bash experiments/belay_loop/arm.sh cpu <mode> [set]``):
  check        (CPU) pytest test_mci.py; every cell's config as its arm builds it; the real d512 init rescaled by each
               cell, with per-family start sizes against lst's MuonC end sizes when readable.
  read <set>   (CPU) one set's read, waiting up to LAD_WAIT_H hours for its index entries.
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
LAMBDA = 0.2
AUX_WD = 0.05
RUNG_STEPS = {"d512": 10767}
# set -> (rung, steps, seeds, hardware, own index, lst index)
SETS: dict = {
    "speedrun": ("d512", 3030, (0, 1, 2, 3, 4, 5), "GB200", "index-mci-gb200", "index-lst-gb200"),
    "d512": ("d512", 10767, (3, 4, 5, 6, 7, 8, 9, 10), "H100", "index-mci-h100", "index-lst-h100"),
}
OWN_CELLS = {"mc_x1": dict(), "mc_x283": dict(mc_init_mult=R0), "mc_xlaw": dict(mc_init_law=True)}
OWN_SEEDS = {
    "speedrun": {"mc_x1": (0, 1, 2, 3, 4, 5), "mc_x283": (0, 1, 2, 3, 4, 5), "mc_xlaw": (0, 1, 2, 3, 4, 5)},
    "d512": {"mc_x283": (3, 4, 5, 6, 7, 8, 9, 10), "mc_x1": (7, 8, 9, 10)},
}
LST_VARIANT = {"wn_s": "nonsi-tld-lgt", "wn_c1": "nonsi-tld", "mc_c1": "muonc-tld", "mc_s": "muonc-tld-lgt"}
PASS_MEAN = -0.003
T95 = (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812)


def own_label(set_name: str, cell: str) -> tuple[str, tuple[str, ...]]:
    steps = SETS[set_name][1]
    return ladder_label("muonc-tld", 1.0, LAMBDA, AUX_WD, steps, **OWN_CELLS[cell])


def lst_label(set_name: str, cell: str) -> str:
    steps = SETS[set_name][1]
    v = LST_VARIANT[cell]
    if cell.startswith("wn_"):
        return ladder_label(v, 1.0, 0.1, 0.1, steps, r0_mult=R0)[0]
    return ladder_label(v, 1.0, LAMBDA, AUX_WD, steps)[0]


def _tag(set_name: str, label: str, seed: int) -> str:
    rung, steps = SETS[set_name][:2]
    return f"{rung}-{label}-s{seed}" + ("" if steps == RUNG_STEPS[rung] else f"-n{steps}")


def own_tag(set_name: str, cell: str, seed: int) -> str:
    return _tag(set_name, own_label(set_name, cell)[0], seed)


def lst_tag(set_name: str, cell: str, seed: int) -> str:
    return _tag(set_name, lst_label(set_name, cell), seed)


def arm_command(set_name: str, cell: str, seed: int) -> str:
    rung, steps, _, _, index, _ = SETS[set_name]
    cmd = (f"env LAD_INDEX={INDEX_ROOT}/{index} PSN_SLICE_NORMS=1 bash experiments/belay_loop/arm.sh gpu ladder "
           f"--rung {rung} --variant muonc-tld --seed {seed}")  # fmt: skip
    if steps != RUNG_STEPS[rung]:
        cmd += f" --num-steps {steps}"
    cmd += f" --lr-mult 1.0 --matrix-wd {LAMBDA} --aux-wd {AUX_WD}"
    flags = OWN_CELLS[cell]
    if "mc_init_mult" in flags:
        cmd += f" --mc-init-mult {flags['mc_init_mult']!r}"
    if flags.get("mc_init_law"):
        cmd += " --mc-init-law"
    return cmd


def upper95(p: dict) -> float | None:
    if "sd" not in p or p.get("n", 0) < 2:
        return None
    return p["mean"] + T95[min(p["n"] - 2, len(T95) - 1)] * p["sd"] / math.sqrt(p["n"])


def path_timing(path: list, steps: int) -> dict:
    """From [[step, norm], ...]: the first step reaching 90% of the end value, and the step after which the norm stays
    within +-10% of it, both as fractions of the run; the start and end values."""
    if not path or len(path) < 2:
        return {}
    path = sorted(path)
    end = path[-1][1]
    reach = next((s for s, v in path if v >= 0.9 * end), path[-1][0])
    settle = path[0][0]
    for s, v in path:
        if abs(v / end - 1.0) > 0.1:
            settle = s
    return {"t90_fraction": reach / steps, "settle10_fraction": settle / steps, "start": path[0][1], "end": end,
            "end_over_start": end / path[0][1] if path[0][1] else float("nan")}  # fmt: skip


def marks_path(e: dict) -> list:
    """lst's entries (older commit): the hidden-norm total at the 10/30/50/79/100% marks only."""
    marks = (e.get("hidden_series") or {}).get("marks") or {}
    return sorted([row["read_step"], row["hidden/norm_total"]] for row in marks.values()
                  if "hidden/norm_total" in row and "read_step" in row)  # fmt: skip


def norm_paths(e: dict, steps: int) -> tuple[dict, dict, bool]:
    paths = (e.get("hidden_series") or {}).get("paths") or {}
    if "hidden/norm_total" in paths:
        total = path_timing(paths["hidden/norm_total"], steps)
        fams = {k.removeprefix("hidden/norm/"): path_timing(v, steps) for k, v in paths.items() if k.startswith("hidden/norm/")}
        return total, fams, True
    return path_timing(marks_path(e), steps), {}, False


def read() -> None:
    set_name = sys.argv[2] if len(sys.argv) > 2 else ""
    if set_name not in SETS:
        raise SystemExit(f"mci read: set must be one of {sorted(SETS)}")
    rung, steps, seeds, hardware, own_index, lst_index = SETS[set_name]
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "10")) * 3600
    want: dict = {}
    for c, ss in OWN_SEEDS[set_name].items():
        for s in ss:
            want[(c, s)] = f"{INDEX_ROOT}/{own_index}/{own_tag(set_name, c, s)}.json"
    for c in LST_VARIANT:
        for s in seeds:
            want[(c, s)] = f"{INDEX_ROOT}/{lst_index}/{lst_tag(set_name, c, s)}.json"
    required = [k for k in want if k[0] in OWN_SEEDS[set_name]]  # this node's own arms: always waited for
    if set_name == "d512":
        required += [(c, s) for c in LST_VARIANT for s in (3, 4, 5, 6)]  # lst's sent seeds
    else:
        required += [(c, s) for c in LST_VARIANT for s in seeds]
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
            if e and e.get("paloma_macro_loss") is not None and e.get("num_steps") == steps:
                entries[k] = e
        missing_req = [k for k in required if k not in entries]
        progress(len(entries) / len(want), found=len(entries), missing_required=len(missing_req))
        if not missing_req or time.time() > deadline:
            break
        log(f"mci {set_name}: waiting for {len(missing_req)} required entries: {missing_req}")
        time.sleep(300)
    missing = [k for k in want if k not in entries]
    for (c, s), e in sorted(entries.items()):
        log(f"{set_name} {c} s{s}: paloma {e['paloma_macro_loss']:.5f} train50 {e.get('train_loss_last50')} "
            f"hw {e.get('hardware')} run {e.get('loop_run_id')} resumed {e.get('resumed')}")
    # The default cell: own mc_x1 at the speedrun; lst mc_c1 (seeds 3-6) + own mc_x1 (7-10) at d512.
    def default_entry(s: int):
        if set_name == "speedrun":
            return entries.get(("mc_x1", s))
        return entries.get(("mc_x1", s)) if s >= 7 else entries.get(("mc_c1", s))

    table = {c: {s: e for (cc, s), e in entries.items() if cc == c} for c in {k[0] for k in want}}
    table["mc_def"] = {s: e for s in seeds if (e := default_entry(s)) is not None}

    def diffs(a: str, b: str, key: str = "paloma_macro_loss", only: tuple | None = None) -> dict:
        out = {}
        for s in only or seeds:
            ea, eb = table.get(a, {}).get(s), table.get(b, {}).get(s)
            if not ea or not eb or ea.get(key) is None or eb.get(key) is None:
                continue
            if ea.get("hardware") != eb.get("hardware"):
                continue
            out[s] = ea[key] - eb[key]
        return out

    def mean_all(c: str, only: tuple | None = None) -> float | None:
        ss = only or seeds
        vals = [table[c][s]["paloma_macro_loss"] for s in ss if s in table.get(c, {})]
        return statistics.fmean(vals) if vals and len(vals) == len(ss) else None

    n_all = len(seeds)
    own_mc = [c for c in ("mc_x283", "mc_xlaw") if OWN_SEEDS[set_name].get(c)]
    comp: dict = {f"{c}_minus_default": stats(diffs(c, "mc_def")) for c in own_mc}
    main = comp["mc_x283_minus_default"]
    if main.get("n", 0) < n_all:
        raise SystemExit(f"mci read {set_name}: mc_x283 - default has {main.get('n', 0)} same-hardware pairs of {n_all} "
                         f"(missing {missing}); no result")  # fmt: skip
    metrics: dict = {f"mci_{set_name}_muonc_x283_minus_default_{n_all}seed": main["mean"]}
    if set_name == "speedrun":
        metrics["mci_speedrun_muonc_xlaw_minus_default_6seed"] = comp["mc_xlaw_minus_default"].get("mean")
        comp["default_rerun_mc_x1_minus_lst_mc_c1"] = stats(diffs("mc_x1", "mc_c1"))
        comp["mc_x283_minus_lst_mc_c1"] = stats(diffs("mc_x283", "mc_c1"))
        comp["mc_xlaw_minus_mc_x283"] = stats(diffs("mc_xlaw", "mc_x283"))
    else:
        comp["mc_x283_minus_default_s3to6"] = stats(diffs("mc_x283", "mc_def", only=(3, 4, 5, 6)))
        comp["mc_x283_minus_default_s7to10"] = stats(diffs("mc_x283", "mc_def", only=(7, 8, 9, 10)))
        metrics["mci_d512_muonc_x283_minus_default_4seed_s3to6"] = comp["mc_x283_minus_default_s3to6"].get("mean")
        if diffs("mc_x1", "mc_c1", only=(7, 8, 9, 10)):
            comp["default_rerun_mc_x1_minus_lst_mc_c1_s7to10"] = stats(diffs("mc_x1", "mc_c1", only=(7, 8, 9, 10)))
    # WN against the best MuonC, before (lst's cells) and after (mci's included), on the seeds every cell has.
    mc_before = ("mc_c1", "mc_s") if set_name == "speedrun" else ("mc_def", "mc_s")
    mc_after = (*mc_before, *own_mc, *(("mc_x1",) if set_name == "speedrun" else ()))
    wn_seeds = tuple(s for s in seeds if all(s in table.get(c, {}) for c in ("wn_s", *mc_after)))
    metrics["wn_compare_seeds"] = float(len(wn_seeds))
    state: dict = {"set": set_name, "rung": rung, "steps": steps, "seeds": list(seeds), "muonc_lambda": LAMBDA,
                   "hardware": hardware, "own_index": own_index, "lst_index": lst_index, "wn_compare_seeds": list(wn_seeds),
                   "labels": {**{c: own_label(set_name, c)[0] for c in OWN_SEEDS[set_name]},
                              **{c: lst_label(set_name, c) for c in LST_VARIANT}}}  # fmt: skip
    if len(wn_seeds) >= 2:
        for when, cells in (("before", mc_before), ("after", mc_after)):
            means = {c: mean_all(c, wn_seeds) for c in cells}
            means = {c: m for c, m in means.items() if m is not None}
            best = min(means, key=means.get)
            state[f"best_muonc_{when}"] = best
            for wn in ("wn_s", "wn_c1"):
                p = stats(diffs(wn, best, only=wn_seeds))
                comp[f"{wn}_minus_best_muonc_{when}"] = p
                metrics[f"mci_{set_name}_{wn}_minus_best_muonc_{when}"] = p.get("mean")
                if (u := upper95(p)) is not None:
                    metrics[f"mci_{set_name}_{wn}_minus_best_muonc_{when}_upper95"] = u
            p = comp[f"wn_s_minus_best_muonc_{when}"]
            u = upper95(p)
            metrics[f"mci_{set_name}_wns_pass_lst_rule_{when}"] = float(p["mean"] <= PASS_MEAN and u is not None and u < 0)
        metrics[f"mci_{set_name}_best_muonc_after_is_new"] = float(state["best_muonc_after"] in (*own_mc, "mc_x1"))
    for name, p in comp.items():
        for st in ("mean", "sd", "lo95", "hi95", "n"):
            if st in p:
                metrics[f"{name}/{st}"] = float(p[st])
        if (u := upper95(p)) is not None:
            metrics[f"{name}/upper95_one_sided"] = u
        for s, v in p.get("per_seed", {}).items():
            metrics[f"{name}/s{s}"] = v
    # Per cell: mean loss, norm path, family start/end, throughput.
    for c, by_seed in sorted(table.items()):
        if not by_seed:
            continue
        vals = [e["paloma_macro_loss"] for e in by_seed.values()]
        metrics[f"{c}/paloma_mean"] = statistics.fmean(vals)
        metrics[f"{c}/n"] = float(len(vals))
        state[f"{c}/validation_loss"] = statistics.fmean(vals)
        for s, e in by_seed.items():
            metrics[f"loss/{c}/s{s}"] = e["paloma_macro_loss"]
        timings, fam_t, full = [], {}, False
        for e in by_seed.values():
            tot, fams, full = norm_paths(e, steps)
            if tot:
                timings.append(tot)
            for f, t in fams.items():
                if t:
                    fam_t.setdefault(f, []).append(t)
        for key in ("t90_fraction", "settle10_fraction", "start", "end", "end_over_start"):
            if timings:
                metrics[f"norm_path/{c}/total_{key}"] = statistics.fmean(t[key] for t in timings)
        state[f"norm_path/{c}/full_series"] = full
        if fam_t:
            metrics[f"norm_path/{c}/family_median_t90_fraction"] = statistics.median(
                statistics.fmean(t["t90_fraction"] for t in ts) for ts in fam_t.values())
            metrics[f"norm_path/{c}/family_median_settle10_fraction"] = statistics.median(
                statistics.fmean(t["settle10_fraction"] for t in ts) for ts in fam_t.values())
            for f, ts in fam_t.items():
                state[f"norm_path/{c}/{f}/t90_fraction"] = statistics.fmean(t["t90_fraction"] for t in ts)
                state[f"weight_matrix_norm/{c}/{f}/start"] = statistics.fmean(t["start"] for t in ts)
                state[f"weight_matrix_norm/{c}/{f}/end"] = statistics.fmean(t["end"] for t in ts)
        if tps := [e["tokens_per_second"] for e in by_seed.values() if e.get("tokens_per_second")]:
            state[f"{c}/tokens_per_second"] = statistics.fmean(tps)
        hn = [e.get("hidden_series", {}).get("final", {}).get("hidden/norm_total") for e in by_seed.values()]
        if hn := [v for v in hn if v]:
            state[f"{c}/weight_matrix_norm_total_end"] = statistics.fmean(hn)
        if inits := [e.get("optimizer", {}).get("muonw_law_kappa") for e in by_seed.values()]:
            if inits := [v for v in inits if v]:
                state[f"{c}/law_kappa"] = inits[0]
    metrics.update({"entries_found": float(len(entries)), "entries_missing": float(len(missing)),
                    "read_errors": float(errors)})  # fmt: skip
    metrics["validation_loss"] = metrics.get("mc_x283/paloma_mean")
    state["validation_loss"] = metrics["validation_loss"]
    state["missing"] = [f"{c}/s{s}" for c, s in missing]
    state["note"] = ("default = own mc_x1 (speedrun) or lst mc_c1 s3-6 + own mc_x1 s7-10 (d512). Norm paths: hidden-norm "
                     "total of all Muon matrices, t90 = first read >= 0.9 x end. effective_angular_step, "
                     "update_tangent_norm, radial_update and gradient_alignment are not logged by the recipe.")  # fmt: skip
    metrics = {k: v for k, v in metrics.items() if v is not None}
    urls = [e.get("tracking_url") for e in entries.values() if e.get("tracking_url")]
    own_urls = [entries[k].get("tracking_url") for k in entries if k[0] in OWN_SEEDS[set_name]]
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": (own_urls or urls or [""])[0],
              "comparisons": comp, "tracking_urls": urls}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(result, indent=1, sort_keys=True))
    log(f"mci {set_name}: x2.83 - default {main['mean']:+.5f} per seed {main['per_seed']}; "
        f"{ {k: metrics.get(f'mci_{set_name}_wn_s_minus_best_muonc_{k}') for k in ('before', 'after')} }; "
        f"missing {len(missing)}")


def _family(key: str) -> str:
    return re.sub(r"[./](\d+)(?=[./]|$)", "", key)


def check() -> None:
    """CPU code check, no training: pytest, every cell's config, and the real d512 init through each cell's rescale."""
    import dataclasses
    import subprocess

    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import AxisType, Mesh

    from experiments.belay_loop.speedrun_arm import build_config, store, tld_start
    from experiments.grug.fast_track.law_ball import muon_update_norm
    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.psn_radius import path_string, slice_keys
    from levanter.utils.jax_utils import leaf_key_paths

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "-rfE", "--tb=short", "-o", "addopts=", "-p", "no:cacheprovider",
         "experiments/belay_loop/test_mci.py", "experiments/belay_loop/test_lst.py"],
        capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )  # fmt: skip
    output = proc.stdout + proc.stderr
    (run_dir() / "pytest.txt").write_text(output)
    print(output[-6000:])
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", output)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", output)) else 0
    checks: dict = {}
    metrics: dict = {}
    tables: dict = {}
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip

    def differs(a, b):
        return {f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}

    params = None
    for set_name, (rung, steps, _, _, _, _) in SETS.items():
        built = {}
        for c in OWN_CELLS:
            lab, extra = own_label(set_name, c)
            built[c], _ = build_config("muonc-tld", 3, steps, f"checkmci-{lab}", f"{store()}/checkmci/{set_name}/{lab}",
                                       rung, extra)  # fmt: skip
            log(f"{set_name} {c}: label {lab} extra {extra}")
        lst_mc, _ = build_config("muonc-tld", 3, steps, "checkmci-lstmc", f"{store()}/checkmci/{set_name}/lstmc", rung,
                                 ladder_label("muonc-tld", 1.0, LAMBDA, AUX_WD, steps)[1])  # fmt: skip
        x1, x283, xlaw = (built[c].optimizer for c in ("mc_x1", "mc_x283", "mc_xlaw"))
        p = set_name
        checks[f"{p}/x1_is_lst_mc_c1"] = x1 == lst_mc.optimizer and built["mc_x1"].model == lst_mc.model
        checks[f"{p}/x1_label_is_lst_mc_c1"] = own_label(set_name, "mc_x1")[0] == lst_label(set_name, "mc_c1")
        checks[f"{p}/x283_differs_only_in_init_mult"] = differs(x283, x1) == {"muonw_init_mult"} and x283.muonw_init_mult == R0
        checks[f"{p}/xlaw_differs_only_in_init_law"] = differs(xlaw, x1) == {"muonw_init_law"} and xlaw.muonw_init_law
        checks[f"{p}/muonc_tld_lambda"] = (x1.muonw and x1.muonc and x1.muonw_matrix_weight_decay == LAMBDA
                                           and x1.muonw_aux_weight_decay == AUX_WD and x1.anneal_on
                                           and x1.matrix_anneal_start == tld_start(steps) and not x1.learned_logit_temp)  # fmt: skip
        checks[f"{p}/models_equal"] = all(built[c].model == built["mc_x1"].model for c in built)
        checks[f"{p}/same_steps_batch_seed_data"] = all(
            built[c].trainer.trainer.num_train_steps == steps
            and built[c].trainer.trainer.train_batch_size == built["mc_x1"].trainer.trainer.train_batch_size
            and built[c].trainer.trainer.seed == built["mc_x1"].trainer.trainer.seed
            and sorted(built[c].data.components) == sorted(built["mc_x1"].data.components) for c in built)  # fmt: skip
        e_max = xlaw.learning_rate * xlaw.muonw_lr_mult
        metrics[f"{p}/e_max"] = e_max
        metrics[f"{p}/law_kappa"] = xlaw.muonw_law_kappa
        log(f"{set_name}: e_max {e_max:.6g}, lambda {LAMBDA}, law kappa {xlaw.muonw_law_kappa:.4f} |U|")
        with jax.set_mesh(mesh):
            if params is None:
                params = eqx.filter_jit(lambda: Transformer.init(built["mc_x1"].model, key=jax.random.key(3)))()
            same = x1.scale_initial_params(params)
            s283 = x283.scale_initial_params(params)
            slaw = xlaw.scale_initial_params(params)
        checks[f"{p}/x1_identity"] = same is params
        mask = jax.tree.leaves(x1.create_mask(params))
        names = [path_string(q) for q in jax.tree.leaves(leaf_key_paths(params))]
        table: dict = {}
        worst283, worstlaw, untouched = 0.0, 0.0, True
        for name, label, a, b, d in zip(names, mask, jax.tree.leaves(params), jax.tree.leaves(s283),
                                        jax.tree.leaves(slaw), strict=True):  # fmt: skip
            if label not in x1.MUONW_INIT_LABELS:
                untouched &= bool(jnp.all(a == b)) and bool(jnp.all(a == d))
                continue
            axes = (0, 1) if a.ndim == 2 else tuple(range(1, a.ndim))
            na, nb, nd = (np.asarray(jnp.sqrt(jnp.sum(jnp.square(x.astype(jnp.float32)), axis=axes))).reshape(-1)
                          for x in (a, b, d))  # fmt: skip
            r_law = xlaw.muonw_law_r0(a.shape)
            worst283 = max(worst283, float(np.max(np.abs(nb / (R0 * na) - 1.0))))
            worstlaw = max(worstlaw, float(np.max(np.abs(nd / r_law - 1.0))))
            for key, n0 in zip(slice_keys(name, tuple(a.shape)), na, strict=True):
                table[key] = {"init": float(n0), "U": muon_update_norm(a.shape), "law_r0": r_law,
                              "law_over_init": r_law / float(n0), "law_over_x283": r_law / (R0 * float(n0))}  # fmt: skip
        checks[f"{p}/non_muon_unchanged"] = untouched
        checks[f"{p}/x283_rescale_exact"] = worst283 < 1e-3 and len(table) > 0
        checks[f"{p}/law_rescale_exact"] = worstlaw < 1e-3 and len(table) > 0
        ratios = [v["law_over_init"] for v in table.values()]
        fams: dict = {}
        for key, v in table.items():
            fams.setdefault(_family(key), []).append(v["law_over_init"])
        fam_summary = {f: {"n": len(v), "min": min(v), "median": statistics.median(v), "max": max(v)} for f, v in fams.items()}
        metrics[f"{p}/muon_slices"] = float(len(table))
        metrics[f"{p}/law_over_init_median"] = statistics.median(ratios)
        metrics[f"{p}/law_over_init_min"] = min(ratios)
        metrics[f"{p}/law_over_init_max"] = max(ratios)
        metrics[f"{p}/x283_rescale_max_rel_err"] = worst283
        metrics[f"{p}/law_rescale_max_rel_err"] = worstlaw
        log(f"{set_name}: {len(table)} Muon slices; law / init min {min(ratios):.3f} median {statistics.median(ratios):.3f} "
            f"max {max(ratios):.3f} (x2.83 = 2.828)")  # fmt: skip
        for f, v in sorted(fam_summary.items()):
            log(f"  {set_name} {f}: n {v['n']} law/init min {v['min']:.3f} median {v['median']:.3f} max {v['max']:.3f}")
        # MuonC's own end sizes (lst's mc_c1 seeds, this set's index), per family, against the three starts.
        lst_index = SETS[set_name][5]
        ends: dict = {}
        for s in SETS[set_name][2][:4]:
            try:
                e = read_json(f"{INDEX_ROOT}/{lst_index}/{lst_tag(set_name, 'mc_c1', s)}.json")
            except Exception as exc:  # noqa: BLE001
                log(f"lst mc_c1 s{s} unreadable: {exc!r}")
                e = None
            for fam, marks in ((e or {}).get("family_norm_marks") or {}).items():
                if marks.get("step0", {}).get("norm") and marks.get("end", {}).get("norm"):
                    ends.setdefault(fam, []).append(marks["end"]["norm"] / marks["step0"]["norm"])
        if ends:
            ratio = {f: statistics.fmean(v) for f, v in ends.items()}
            metrics[f"{p}/muonc_end_over_init_median"] = statistics.median(ratio.values())
            metrics[f"{p}/muonc_end_over_init_min"] = min(ratio.values())
            metrics[f"{p}/muonc_end_over_init_max"] = max(ratio.values())
            for f, r in sorted(ratio.items()):
                log(f"  {set_name} MuonC (lst mc_c1) end/init {f}: {r:.3f}")
        tables[set_name] = {"families_law_over_init": fam_summary, "muonc_end_over_init": ends}
    (run_dir() / "init_tables.json").write_text(json.dumps(tables, indent=1, sort_keys=True))
    ok = proc.returncode == 0 and failed == 0 and passed >= 5 and all(checks.values())
    metrics.update({"mci_check_pass": float(ok), "pytest_exit": float(proc.returncode), "passed": float(passed),
                    "failed": float(failed), **{f"check/{k}": float(v) for k, v in checks.items()}})  # fmt: skip
    state = {"tags": {s: {c: [own_tag(s, c, seed) for seed in ss] for c, ss in OWN_SEEDS[s].items()} for s in SETS},
             "commands": {s: {c: arm_command(s, c, ss[0]) for c, ss in OWN_SEEDS[s].items()} for s in SETS}}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps({"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": ""},
                                                      indent=1, sort_keys=True))  # fmt: skip
    log(f"mci check: pytest {passed} passed {failed} failed (exit {proc.returncode}); "
        f"failed checks {[k for k, v in checks.items() if not v]}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("mci check failed")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"read": read, "check": check}[mode]()
    sys.stdout.flush()
    os._exit(0)
