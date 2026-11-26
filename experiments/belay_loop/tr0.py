# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node tr0 (t0407, j12581), a labelled mechanism test: does WN's colder early logit temperature cause its
state deficit against the frozen MuonC bar? WN (nonsi-tld x2.83) with the bar's measured logit-temperature path
replayed from step 0. JAX-free: the ladder arm's parent imports it to build the path and the per-run report, and the
node's read and check run it on CPU hosts.

E = exp(s) x |W_head|_F x |g_final_norm|_2 is the effective logit scale (lgs/tdg's proxy), logged every 10 steps in
each run's ``lgs_series``. The source runs are node clg's same-seed WN control (ELR_CLG=log, updates bitwise the
control) and frozen d512 bar, 3030 steps, H100 x8, in TREPLAY_SOURCE (index-clg). TREPLAY_CTRL_SRC / TREPLAY_BAR_SRC
(URL templates with ``{seed}``) name other sources: the TPU replicate uses the v4-512 control (index-elrs) and bar
(index-elra) of seeds 0-2, which repeat bitwise across commits on v4-512 (TPU_CTRL_SRC, TPU_BAR_SRC).

Cells (seeds 3-6, d512 ladder at 3030 steps, LAD_INDEX index-tr0, H100 x8, one commit):
  trp      ``nonsi-tld-trp``: s(t) = ln E_bar(t) - ln E_ctrl(t) (the planner's wn-treplay: the ratio of the logged
           paths as an open-loop multiplier on the head output; the gain and head may give part of it back).
  trk      ``nonsi-tld-trk``: s chosen every step so that the run's own E equals E_bar(t) (closed loop; E pinned to the
           bar's path by construction, whatever the gain does).
  control  ``nonsi-tld`` x2.83 re-run on this commit.     bar  the frozen d512 bar re-run on this commit.
The paths are linear interpolations of the logged values over steps (knots every 10 steps); an open path is 0 at
step 0 exactly (both carriers start at the same E), and both hold their last knot to the end.

Read: fraction_gap_closed (prediction tr0p1) = mean_s(control - trp) / mean_s(control - bar) over seeds with all three
cells; also the closed-loop cell's fraction, a pooled-denominator version (re-runs and clg's runs), re-run noise, the
realized E against the bar's, and train-loss gaps at u = 0.6 (step 1818, the crossover point).

    python -m experiments.belay_loop.tr0 check   (CPU: pytest + every source path built + the cells' configs)
    python -m experiments.belay_loop.tr0 read    (LAD_INDEX = index-tr0; TR0_SEEDS = 3,4,5,6)
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys

SOURCE = os.environ.get("TREPLAY_SOURCE", "s3://marin-us-east-04a/kaiyuew/research-loop/index-clg")
_IDX = "s3://marin-us-east-04a/kaiyuew/research-loop"
TPU_CTRL_SRC = f"{_IDX}/index-elrs/d512-nonsi-tld-m1-r1-i2.82843-s{{seed}}-n3030.json"
TPU_BAR_SRC = f"{_IDX}/index-elra/d512-muonc-tld-m1-w0.2-a0.05-x2.83-s{{seed}}-n3030.json"
TPU_SEEDS = (0, 1, 2)
SEEDS = (3, 4, 5, 6)
STEPS = 3030
MARKS = (0.1, 0.3, 0.6, 0.79, 1.0)
PRE = 0.6  # the crossover's step 1818 = 0.6 x 3030
CLOSE = 0.67
LOSS_WINDOW = 50


def source_tags(seed: int, rung: str = "d512", steps: int = STEPS) -> dict[str, str]:
    """Node clg's same-seed WN control and bar tags in TREPLAY_SOURCE."""
    from experiments.belay_loop.clg import cell_tags

    tags = cell_tags((seed,), rung, steps)
    return {"control": tags["control"][seed], "bar": tags["bar"][seed]}


def source_urls(seed: int, rung: str = "d512", steps: int = STEPS) -> dict[str, str]:
    """The same-seed source control and bar summaries: TREPLAY_CTRL_SRC / TREPLAY_BAR_SRC (``{seed}`` templates) when
    set, else node clg's runs in TREPLAY_SOURCE."""
    ctrl, bar = os.environ.get("TREPLAY_CTRL_SRC"), os.environ.get("TREPLAY_BAR_SRC")
    if bool(ctrl) != bool(bar):
        raise ValueError("set both TREPLAY_CTRL_SRC and TREPLAY_BAR_SRC, or neither")
    if ctrl:
        return {"control": ctrl.format(seed=seed), "bar": bar.format(seed=seed)}
    return {cell: f"{SOURCE}/{tag}.json" for cell, tag in source_tags(seed, rung, steps).items()}


def cell_tags(seeds=SEEDS, rung: str = "d512", steps: int = STEPS) -> dict[str, dict[int, str]]:
    """This node's cells in its own LAD_INDEX (as ``ladder``'s tag)."""
    from experiments.belay_loop.clg import BAR, WN
    from experiments.belay_loop.speedrun_arm import ladder_label
    from experiments.grug.fast_track import belay_s7

    nsuffix = "" if steps == belay_s7.RUNGS[rung][1] else f"-n{steps}"

    def label(cfg, variant):
        out, _ = ladder_label(variant, cfg["lr_mult"], cfg["matrix_wd"], cfg["aux_wd"], steps, 1.0, None, 1.0, 1.0,
                              cfg["r0_mult"], None, mc_init_mult=cfg["mc_init_mult"], mc_init_law=False)  # fmt: skip
        return out

    cells = {"control": label(WN, "nonsi-tld"), "trp": label(WN, "nonsi-tld-trp"), "trk": label(WN, "nonsi-tld-trk"),
             "bar": label(BAR, "muonc-tld")}  # fmt: skip
    return {cell: {s: f"{rung}-{lab}-s{s}{nsuffix}" for s in seeds} for cell, lab in cells.items()}


def _eff(summary: dict) -> dict[int, float]:
    from experiments.belay_loop.lgs import eff_series

    return {s: v for s, v in eff_series(summary).items() if v > 0 and math.isfinite(v)}


def _interp(knots: dict[int, float], steps: int) -> list[float]:
    """Linear interpolation over steps 0..steps; constant before the first and after the last knot."""
    import numpy as np

    xs = sorted(knots)
    return [float(v) for v in np.interp(np.arange(steps + 1), xs, [knots[x] for x in xs])]


def build_path(mode: str, rung: str, seed: int, steps: int, url: str) -> dict:
    """Write the per-step path file (``logit_treplay.load_path``'s JSON) for this seed and return its summary.
    Raises when a source run is missing, unfinished or has a gap in its logged E."""
    from experiments.belay_loop.speedrun_arm import log, read_json, write_json

    if mode not in ("open", "track"):
        raise ValueError(f"tr0 path mode must be open or track, got {mode!r}")
    tags = source_urls(seed, rung, steps)
    entries = {cell: read_json(url) for cell, url in tags.items()}
    eff = {}
    for cell, entry in entries.items():
        if not entry or entry.get("paloma_macro_loss") is None or int(entry.get("num_steps") or 0) != steps:
            raise RuntimeError(f"tr0 source {tags[cell]} is missing or not a finished {steps}-step run")
        eff[cell] = _eff(entry)
    common = sorted(set(eff["control"]) & set(eff["bar"]))
    if len(common) < 0.9 * steps / 10 or not common or common[-1] < steps - 20 or common[0] > 20:
        raise RuntimeError(f"tr0 source E paths too sparse: {len(common)} common reads, "
                           f"{common[:1]}..{common[-1:]} for {steps} steps")  # fmt: skip
    gaps = [b - a for a, b in zip(common, common[1:], strict=False)]
    if max(gaps) > 50:
        raise RuntimeError(f"tr0 source E paths have a {max(gaps)}-step gap")
    if mode == "open":
        knots = {s: math.log(eff["bar"][s]) - math.log(eff["control"][s]) for s in common}
        knots[0] = 0.0  # both carriers start at the same E; s starts at 0 (step 0 is the control's forward exactly)
    else:
        knots = {s: math.log(eff["bar"][s]) for s in common}
    path = _interp(knots, steps)
    if mode == "open":
        path[0] = 0.0
    write_json(url, {"mode": mode, "steps": steps, "seed": seed, "ln_path": path, "sources": tags,
                     "knots": len(knots)})  # fmt: skip
    info: dict = {"url": url, "mode": mode, "sources": tags, "knots": float(len(knots)),
                  "source_control_loss": float(entries["control"]["paloma_macro_loss"]),
                  "source_bar_loss": float(entries["bar"]["paloma_macro_loss"])}  # fmt: skip
    for u in MARKS:
        t = min(steps, round(u * steps))
        info[f"ln_path_at_{u:g}"] = path[t]
        info[f"ln_bar_over_ctrl_at_{u:g}"] = _interp(
            {s: math.log(eff["bar"][s]) - math.log(eff["control"][s]) for s in common}, steps)[t]
    info["ln_path_max"], info["ln_path_min"] = max(path), min(path)
    log(f"tr0 {mode} path s{seed}: {url}, {len(knots)} knots, ln path at u=0.1/0.6/1 "
        f"{info['ln_path_at_0.1']:.4f}/{info['ln_path_at_0.6']:.4f}/{info['ln_path_at_1']:.4f}")
    return info


def _loss_window(summary: dict, end: int) -> float | None:
    losses = {int(k): float(v) for k, v in (summary.get("train_loss_by_step") or {}).items()}
    vals = [losses[s] for s in range(end - LOSS_WINDOW + 1, end + 1) if s in losses]
    return statistics.fmean(vals) if len(vals) >= LOSS_WINDOW // 2 else None


def e_against_bar(summary: dict, bar: dict, steps: int) -> dict:
    """ln E_run - ln E_bar at the marks and its mean over u in (0, 0.6] (the pre-crossover window)."""
    mine, ref = _eff(summary), _eff(bar)
    common = sorted(set(mine) & set(ref))
    out: dict = {}
    if not common:
        return out
    d = {s: math.log(mine[s]) - math.log(ref[s]) for s in common}
    pre = [v for s, v in d.items() if 0 < s <= PRE * steps]
    if pre:
        out["ln_e_minus_bar_mean_pre"] = statistics.fmean(pre)
        out["ln_e_minus_bar_absmax_pre"] = max(abs(v) for v in pre)
    for u in MARKS:
        at = [s for s in common if s <= u * steps]
        if at:
            out[f"ln_e_minus_bar_at_{u:g}"] = d[max(at)]
    return out


def run_report(summary: dict) -> tuple[dict, dict]:
    """Per-arm metrics (prefix ``tr0_``): the path's marks, the realized E against the source bar's, the logged s,
    and the train loss over the 50 steps ending at u = 0.6 and at the end."""
    from experiments.belay_loop.lgs import log_temp_at
    from experiments.belay_loop.speedrun_arm import log, read_json

    steps = int(summary.get("num_steps") or STEPS)
    seed = summary.get("seed")
    metrics: dict = {}
    info = summary.get("treplay") or {}
    for k, v in info.items():
        if isinstance(v, (int, float)):
            metrics[f"tr0_{k}"] = float(v)
    try:
        if seed is None:
            raise ValueError("summary has no seed")
        bar = read_json(source_urls(int(seed), summary.get("rung") or "d512", steps)["bar"])
        for k, v in e_against_bar(summary, bar or {}, steps).items():
            metrics[f"tr0_{k}"] = v
    except Exception as exc:  # noqa: BLE001
        log(f"tr0: no E comparison with the source bar: {exc!r}")
    temps = log_temp_at(summary)
    for u in MARKS:
        at = [t for t in temps if t <= u * steps]
        if at:
            metrics[f"tr0_log_temp_at_{u:g}"] = temps[max(at)]
    for name, end in (("pre", round(PRE * steps)), ("end", steps - 1)):
        v = _loss_window(summary, end)
        if v is not None:
            metrics[f"tr0_train_loss_mean50_{name}"] = v
    state = {k: v for k, v in metrics.items() if k.startswith("tr0_ln_e_minus_bar")}
    state["effective_logit_scale_vs_bar_pre"] = metrics.get("tr0_ln_e_minus_bar_mean_pre")
    return metrics, state


def smoke_report(summary: dict, extra: tuple[str, ...], mode: str) -> tuple[dict, bool]:
    """A replay smoke: the logged s (open) or the realized ln E (track) against the path at every logged step
    (a read at step t may show the parameters of t or t + 1, so each step takes the nearer of the two targets)."""
    from experiments.belay_loop.lgs import log_temp_at
    from experiments.belay_loop.speedrun_arm import read_json

    url = next(x.split("=", 1)[1] for x in extra if x.startswith("logit_treplay_path="))
    path = read_json(url)["ln_path"]
    last = len(path) - 1
    if mode == "open":
        got = log_temp_at(summary)
    else:
        got = {t: math.log(v) for t, v in _eff(summary).items()}
    errs = [min(abs(v - path[min(t, last)]), abs(v - path[min(t + 1, last)])) for t, v in got.items() if t > 0]
    metrics = {"tr0_smoke_reads": float(len(errs))}
    if errs:
        metrics["tr0_smoke_max_abs_err"] = max(errs)
    ok = len(errs) >= 3 and max(errs) <= 0.01
    metrics["tr0_smoke_pass"] = float(ok)
    return metrics, ok


def paired(a: dict[int, float], b: dict[int, float]) -> dict:
    seeds = sorted(set(a) & set(b))
    diffs = [a[s] - b[s] for s in seeds]
    out: dict = {"n": len(diffs), "per_seed": {str(s): d for s, d in zip(seeds, diffs, strict=True)}}
    if diffs:
        out["mean"] = statistics.fmean(diffs)
        out["se"] = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else None
    return out


def fraction(num: dict[int, float], den: dict[int, float]) -> dict:
    """mean_s(num) / mean_s(den) over the seeds in both, with a delta-method SE from the per-seed pairs."""
    seeds = sorted(set(num) & set(den))
    out: dict = {"n": len(seeds), "per_seed": {str(s): num[s] / den[s] if den[s] else None for s in seeds}}
    if not seeds:
        return out
    a, b = statistics.fmean(num[s] for s in seeds), statistics.fmean(den[s] for s in seeds)
    out["mean_num"], out["mean_den"] = a, b
    if b:
        out["value"] = a / b
        if len(seeds) > 1:
            r = [num[s] - (a / b) * den[s] for s in seeds]
            out["se"] = statistics.stdev(r) / math.sqrt(len(seeds)) / abs(b)
    return out


def main_read() -> None:
    from experiments.belay_loop.speedrun_arm import LAD_INDEX, read_json, write_result

    seeds = tuple(int(s) for s in os.environ.get("TR0_SEEDS", ",".join(map(str, SEEDS))).split(","))
    # TR0_PRIMARY=rerun (H100): the gap is this commit's control and bar re-runs. =source (TPU v4-512, where runs
    # repeat bitwise across commits): the source runs themselves are the control and bar (re-runs optional).
    primary = os.environ.get("TR0_PRIMARY", "rerun")
    if primary not in ("rerun", "source"):
        raise ValueError(f"TR0_PRIMARY must be rerun or source, got {primary!r}")
    tags = cell_tags(seeds)
    not_run = []
    loss: dict[str, dict[int, float]] = {c: {} for c in (*tags, "src_control", "src_bar")}
    train_pre: dict[str, dict[int, float]] = {c: {} for c in tags}
    e_rep: dict[str, dict[int, dict]] = {c: {} for c in tags}
    hw: set[str] = set()
    missing = []
    for s in seeds:
        src = source_urls(s)
        bar_src = None
        for cell, url in src.items():
            entry = read_json(url)
            if entry and entry.get("paloma_macro_loss") is not None:
                loss[f"src_{cell}"][s] = float(entry["paloma_macro_loss"])
                hw.add(str(entry.get("hardware")))
                if cell == "bar":
                    bar_src = entry
            else:
                missing.append(url)
        for cell in tags:
            tag = tags[cell][s]
            entry = read_json(f"{LAD_INDEX}/{tag}.json")
            if not entry or entry.get("paloma_macro_loss") is None:
                (not_run if primary == "source" and cell in ("control", "bar") else missing).append(tag)
                continue
            loss[cell][s] = float(entry["paloma_macro_loss"])
            hw.add(str(entry.get("hardware")))
            if (v := _loss_window(entry, round(PRE * int(entry.get("num_steps") or STEPS)))) is not None:
                train_pre[cell][s] = v
            if bar_src:
                e_rep[cell][s] = e_against_bar(entry, bar_src, int(entry.get("num_steps") or STEPS))
    print("missing:", missing, flush=True)
    base_c, base_b = (loss["control"], loss["bar"]) if primary == "rerun" else (loss["src_control"], loss["src_bar"])
    gap = paired(base_c, base_b)
    gain_trp = paired(base_c, loss["trp"])
    gain_trk = paired(base_c, loss["trk"])
    gap_d = {int(s): v for s, v in gap["per_seed"].items()}
    frac_trp = fraction({int(s): v for s, v in gain_trp["per_seed"].items()}, gap_d)
    frac_trk = fraction({int(s): v for s, v in gain_trk["per_seed"].items()}, gap_d)
    # pooled: each seed's control and bar as the mean of this commit's re-run and clg's run (where both exist)
    pooled_c = {s: statistics.fmean([d[s] for d in (loss["control"], loss["src_control"]) if s in d])
                for s in seeds if s in loss["control"] or s in loss["src_control"]}  # fmt: skip
    pooled_b = {s: statistics.fmean([d[s] for d in (loss["bar"], loss["src_bar"]) if s in d])
                for s in seeds if s in loss["bar"] or s in loss["src_bar"]}  # fmt: skip
    pgap = {s: pooled_c[s] - pooled_b[s] for s in pooled_c if s in pooled_b}
    pfrac_trp = fraction({s: pooled_c[s] - loss["trp"][s] for s in loss["trp"] if s in pooled_c}, pgap)
    pfrac_trk = fraction({s: pooled_c[s] - loss["trk"][s] for s in loss["trk"] if s in pooled_c}, pgap)
    pairs = {
        "control_minus_bar": gap, "control_minus_trp": gain_trp, "control_minus_trk": gain_trk,
        "trp_minus_bar": paired(loss["trp"], loss["bar"]), "trk_minus_bar": paired(loss["trk"], loss["bar"]),
        "trk_minus_trp": paired(loss["trk"], loss["trp"]),
        "control_rerun_minus_clg": paired(loss["control"], loss["src_control"]),
        "bar_rerun_minus_clg": paired(loss["bar"], loss["src_bar"]),
        "src_control_minus_src_bar": paired(loss["src_control"], loss["src_bar"]),
        "train_pre_control_minus_bar": paired(train_pre["control"], train_pre["bar"]),
        "train_pre_control_minus_trp": paired(train_pre["control"], train_pre["trp"]),
        "train_pre_control_minus_trk": paired(train_pre["control"], train_pre["trk"]),
    }  # fmt: skip
    metrics: dict = {}
    for name, p in pairs.items():
        if "mean" in p:
            metrics[name] = p["mean"]
            metrics[f"{name}_n"] = float(p["n"])
            if p.get("se") is not None:
                metrics[f"{name}_se"] = p["se"]
            for s, d in p["per_seed"].items():
                metrics[f"{name}_s{s}"] = d
    for name, f in (("fraction_gap_closed", frac_trp), ("fraction_gap_closed_track", frac_trk),
                    ("fraction_gap_closed_pooled", pfrac_trp), ("fraction_gap_closed_track_pooled", pfrac_trk)):  # fmt: skip
        if "value" in f:
            metrics[name] = f["value"]
            metrics[f"{name}_n"] = float(f["n"])
            if "se" in f:
                metrics[f"{name}_se"] = f["se"]
            for s, v in f["per_seed"].items():
                if v is not None:
                    metrics[f"{name}_s{s}"] = v
    tp = {int(s): v for s, v in pairs["train_pre_control_minus_bar"]["per_seed"].items()}
    for name, cell in (("train_pre_fraction_closed", "trp"), ("train_pre_fraction_closed_track", "trk")):
        f = fraction({int(s): v for s, v in pairs[f"train_pre_control_minus_{cell}"]["per_seed"].items()}, tp)
        if "value" in f:
            metrics[name] = f["value"]
    for cell in tags:
        for s, v in loss[cell].items():
            metrics[f"{cell}_validation_loss_s{s}"] = v
        for key in ("ln_e_minus_bar_mean_pre", "ln_e_minus_bar_at_0.1", "ln_e_minus_bar_at_0.6", "ln_e_minus_bar_at_1"):
            vals = [r[key] for r in e_rep[cell].values() if key in r]
            if vals:
                metrics[f"{cell}_{key}"] = statistics.fmean(vals)
    for cell in ("src_control", "src_bar"):
        for s, v in loss[cell].items():
            metrics[f"{cell}_validation_loss_s{s}"] = v
    if "fraction_gap_closed" in metrics:
        metrics["outcome_temperature_carrier"] = float(metrics["fraction_gap_closed"] >= CLOSE)
    if "fraction_gap_closed_track" in metrics:
        metrics["outcome_temperature_carrier_track"] = float(metrics["fraction_gap_closed_track"] >= CLOSE)
    metrics["cells_missing"] = float(len(missing))
    metrics["primary_is_source"] = float(primary == "source")
    state = {"hardware": ",".join(sorted(hw)), "missing": missing, "rerun_not_run": not_run,
             "effective_logit_scale_vs_bar_pre_trp": metrics.get("trp_ln_e_minus_bar_mean_pre"),
             "effective_logit_scale_vs_bar_pre_trk": metrics.get("trk_ln_e_minus_bar_mean_pre"),
             "effective_logit_scale_vs_bar_pre_control": metrics.get("control_ln_e_minus_bar_mean_pre")}  # fmt: skip
    print(json.dumps({"metrics": metrics, "state": state}, indent=1, sort_keys=True), flush=True)
    if "fraction_gap_closed" not in metrics and "fraction_gap_closed_track" not in metrics:
        print("no complete (control, bar, replay) seed: nothing to report", file=sys.stderr)
        sys.exit(1)
    write_result(metrics, state, "", {"pairs": pairs, "fractions": {"trp": frac_trp, "trk": frac_trk,
                                                                     "trp_pooled": pfrac_trp, "trk_pooled": pfrac_trk},
                                      "tags": tags})  # fmt: skip


def check() -> None:
    """CPU code check, no training: pytest (test_tr0.py: zero path bitwise the control over train steps, open and
    track paths followed; test_lgt.py), every seed's source path built for both modes (the source runs readable and
    complete), and the cells' configs as the arms build them (each replay cell = the control but the s flags)."""
    import dataclasses
    import re
    import subprocess

    from experiments.belay_loop.speedrun_arm import build_config, ladder_label, run_dir, store, tld_start
    from experiments.grug.fast_track.logit_treplay import load_path

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "-rfE", "--tb=short", "-o", "addopts=", "-p", "no:cacheprovider",
         "-n", "0", "experiments/belay_loop/test_tr0.py", "experiments/belay_loop/test_lgt.py"],
        capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )  # fmt: skip
    output = proc.stdout + proc.stderr
    (run_dir() / "pytest.txt").write_text(output)
    print(output[-8000:])
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", output)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", output)) else 0
    checks: dict = {}
    metrics: dict = {}
    urls = {}
    for hw, seeds, env in (("h100", SEEDS, {}), ("tpu", TPU_SEEDS, {"TREPLAY_CTRL_SRC": TPU_CTRL_SRC,
                                                                      "TREPLAY_BAR_SRC": TPU_BAR_SRC})):  # fmt: skip
        os.environ.pop("TREPLAY_CTRL_SRC", None)
        os.environ.pop("TREPLAY_BAR_SRC", None)
        os.environ.update(env)
        for s in seeds:
            for mode in ("open", "track"):
                url = f"{store()}/check-paths/{hw}-{mode}-s{s}.json"
                try:
                    info = build_path(mode, "d512", s, STEPS, url)
                    path = load_path(url, STEPS, mode)
                    checks[f"path_{hw}_{mode}_s{s}"] = path.shape == (STEPS + 1,)
                    for k in ("ln_path_at_0.1", "ln_path_at_0.3", "ln_path_at_0.6", "ln_path_at_1"):
                        metrics[f"path_{hw}_{mode}_s{s}_{k}"] = info[k]
                    metrics[f"path_{hw}_s{s}_source_gap"] = info["source_control_loss"] - info["source_bar_loss"]
                    urls[(hw, mode, s)] = url
                except Exception as exc:  # noqa: BLE001
                    print(f"path {hw} {mode} s{s}: {exc!r}", flush=True)
                    checks[f"path_{hw}_{mode}_s{s}"] = False
    os.environ.pop("TREPLAY_CTRL_SRC", None)
    os.environ.pop("TREPLAY_BAR_SRC", None)
    built = {}
    for variant, r0 in (("nonsi-tld", 2.8284271247461903), ("nonsi-tld-trp", 2.8284271247461903),
                        ("nonsi-tld-trk", 2.8284271247461903)):  # fmt: skip
        label, extra = ladder_label(variant, 1.0, 0.1, 0.1, STEPS, 1.0, None, 1.0, 1.0, r0, None)
        mode = {"nonsi-tld-trp": "open", "nonsi-tld-trk": "track"}.get(variant)
        if mode:
            extra += (f"logit_treplay_path={urls.get(('h100', mode, 4), 'missing')}",)
        config, _ = build_config(variant, 4, STEPS, f"checktr0-{label}", f"{store()}/checktr0/{label}", "d512", extra)
        built[variant] = (label, config)
    _, ref = built["nonsi-tld"]
    for variant in ("nonsi-tld-trp", "nonsi-tld-trk"):
        label, cfg = built[variant]
        checks[f"{variant}/label"] = label == f"{variant}-m1-r1-i2.82843"
        checks[f"{variant}/mode"] = cfg.optimizer.logit_treplay == {"nonsi-tld-trp": "open", "nonsi-tld-trk": "track"}[variant]
        checks[f"{variant}/model_is_control_but_s"] = (
            cfg.model.learned_logit_temp and dataclasses.replace(cfg.model, learned_logit_temp=False) == ref.model)
        checks[f"{variant}/optimizer_is_control_but_s"] = dataclasses.replace(
            cfg.optimizer, learned_logit_temp=False, logit_treplay=None, logit_treplay_path=None) == ref.optimizer
        checks[f"{variant}/same_steps_batch_seed_data"] = (
            cfg.trainer.trainer.num_train_steps == ref.trainer.trainer.num_train_steps == STEPS
            and cfg.trainer.trainer.train_batch_size == ref.trainer.trainer.train_batch_size
            and cfg.trainer.trainer.seed == ref.trainer.trainer.seed
            and sorted(cfg.data.components) == sorted(ref.data.components))  # fmt: skip
    wn = ref.optimizer
    checks["control_is_nonsi_tld_x2.83"] = (wn.radial_muonh == "nonsi" and abs(wn.radial_r0_mult - 2.8284271247461903) < 1e-12
                                            and wn.anneal_on and wn.matrix_anneal_start == tld_start(STEPS))  # fmt: skip
    tags = cell_tags()
    checks["tags_distinct"] = len({t for d in tags.values() for t in d.values()}) == 4 * len(SEEDS)
    ok = proc.returncode == 0 and failed == 0 and passed >= 5 and all(checks.values())
    metrics.update({"tr0_check_pass": float(ok), "pytest_exit": float(proc.returncode), "passed": float(passed),
                    "failed": float(failed), **{f"check/{k}": float(v) for k, v in checks.items()}})  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps({"metrics": metrics, "state": {"tags": tags}, "cost": 0.0,
                                                       "tracking_url": ""}, indent=1, sort_keys=True))  # fmt: skip
    print(f"tr0 check: pytest {passed} passed {failed} failed (exit {proc.returncode}); "
          f"failed checks {[k for k, v in checks.items() if not v]}: {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        raise SystemExit("tr0 check failed")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"read": main_read, "check": check}[mode]()
    sys.stdout.flush()
    os._exit(0)
