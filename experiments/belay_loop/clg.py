# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node clg: closed-loop ELR at the d512 ladder (``experiments/grug/fast_track/elr_clg.py``). JAX-free: the
arm's parent imports it for labels and the per-run metrics, and the node's read runs it on a CPU host.

Cells (seeds 3-6, one commit, LAD_INDEX index-clg, H100 x8):
  control  nonsi-tld x2.83 with ELR_CLG=log: the WN control, which is also the gate (the logger leaves its updates
           bitwise the control's); the seed-3 copy is the plan's ``gate`` arm.
  clg      the same with ELR_CLG=clg.
  perm     ELR_CLG=replay: seed s replays the z path of clg seed SOURCE[s] (the next seed, cyclic).
  bar      the frozen d512 bar (muonc-tld --lr-mult 1 --matrix-wd 0.2 --aux-wd 0.05 --mc-init-mult 2.83) with
           ELR_CLG=log (MuonC's own hypergradient, full geometry; updates bitwise the bar's).
  cclg     the bar with ELR_CLG=clg (the multiplier on MuonC's matrix LR; labelled side cell, outside the goal).

Gate (prediction clgp1, metric ``gate_sustained_abs_z``): over u = 0.1-0.5 the EMA z-score of the parameter-weighted
hypergradient H keeps one sign with |z| > 1 at every update, i.e. min over the window of sign x zse >= 1, sign the
window's median sign.

    python -m experiments.belay_loop.clg read      (LAD_INDEX = the node's index; CLG_SEEDS = 3,4,5,6)
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys

CLG_ENV_MODES = ("log", "clg", "replay")
SEEDS = (3, 4, 5, 6)
GATE_WINDOW = (0.1, 0.5)
WINDOWS = ((0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7937), (0.7937, 1.0))
CLIP_TOL = 1e-5
WIN_MARGIN = 0.002


def clg_label_suffix(mode: str, source_seed: int | None = None) -> str:
    if mode == "log":
        return "-clglog"
    if mode == "clg":
        return "-clg"
    if mode == "replay":
        if source_seed is None:
            raise ValueError("a replay label needs its source seed")
        return f"-clgrep{int(source_seed)}"
    raise ValueError(f"unknown clg mode {mode!r}")


def source_seed(seed: int, seeds=SEEDS) -> int:
    """The clg seed whose z path the perm cell of ``seed`` replays: the next seed in ``seeds``, cyclic."""
    seeds = list(seeds)
    return seeds[(seeds.index(seed) + 1) % len(seeds)]


def _rows(history: dict, num_steps: int):
    """(u, h, zse, s, z, frac) per done update; u = (k + 1) / N for history index k."""
    out = []
    count = min(int(history.get("count", 0)), num_steps)
    for k in range(count):
        out.append(((k + 1) / num_steps, history["h"][k], history["zse"][k], history["s"][k], history["z"][k],
                    history["frac"][k]))  # fmt: skip
    return out


def _mean(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return statistics.fmean(values) if values else None


def gate_statistic(history: dict, num_steps: int, window=GATE_WINDOW) -> tuple[float | None, float | None, float | None]:
    """(min over the window of sign x zse, sign, fraction of the window's updates with sign x zse > 1)."""
    zs = [r[2] for r in _rows(history, num_steps) if window[0] <= r[0] <= window[1] and r[2] is not None]
    if not zs:
        return None, None, None
    sign = 1.0 if statistics.median(zs) >= 0 else -1.0
    signed = [sign * z for z in zs]
    return min(signed), sign, sum(v > 1.0 for v in signed) / len(signed)


def clg_metrics(history: dict | None, num_steps: int) -> tuple[dict, dict]:
    """The arm's clg metrics and state variables from its history file (``elr_clg.history_dict``)."""
    if not history:
        return {"clg_history_complete": 0.0}, {}
    rows = _rows(history, num_steps)
    metrics: dict = {"clg_history_complete": float(int(history.get("count", 0)) >= num_steps),
                     "clg_updates_logged": float(len(rows)), "clg_n_measured": float(history.get("n_measured", 0))}
    gmin, sign, frac_gt1 = gate_statistic(history, num_steps)
    if gmin is not None:
        metrics.update(gate_sustained_abs_z=gmin, gate_sign=sign, gate_frac_signed_z_gt1=frac_gt1)
    for lo, hi in WINDOWS:
        sel = [r for r in rows if lo < r[0] <= hi or (lo == 0.0 and r[0] <= hi)]
        tag = f"u{lo:g}-{hi:g}"
        for j, name in ((1, "h"), (2, "zse"), (3, "s"), (4, "z")):
            value = _mean([r[j] for r in sel])
            if value is not None:
                metrics[f"clg_{name}_mean_{tag}"] = value
        mult = _mean([math.exp(r[4]) for r in sel if r[4] is not None])
        if mult is not None:
            metrics[f"clg_mult_mean_{tag}"] = mult
    base = sum(r[5] for r in rows if r[5] is not None)
    applied = sum(r[5] * math.exp(r[4]) for r in rows if r[5] is not None and r[4] is not None)
    if base > 0:
        metrics["clg_angle_area_ratio"] = applied / base
    zs = [(r[4], r[5]) for r in rows if r[4] is not None and r[5] is not None]
    if zs:
        metrics["clg_z_final"] = zs[-1][0]
        metrics["clg_z_min"] = min(z for z, _ in zs)
        metrics["clg_z_max"] = max(z for z, _ in zs)
        at_hi = [z >= -math.log(f) - CLIP_TOL for z, f in zs if f > 0 and z != 0.0]
        at_lo = [z <= -math.log(2.0) + CLIP_TOL for z, _ in zs]
        metrics["clg_frac_at_peak_clip"] = sum(at_hi) / len(zs)
        metrics["clg_frac_at_low_clip"] = sum(at_lo) / len(zs)
    state = {"gradient_alignment": _mean([r[1] for r in rows]),
             "gradient_alignment_u0.1-0.5": _mean([r[1] for r in rows if GATE_WINDOW[0] <= r[0] <= GATE_WINDOW[1]]),
             "effective_angular_step_mult_mean": metrics.get("clg_angle_area_ratio")}  # fmt: skip
    for lo, hi in WINDOWS:
        key = f"clg_h_mean_u{lo:g}-{hi:g}"
        if key in metrics:
            state[f"gradient_alignment_u{lo:g}-{hi:g}"] = metrics[key]
    return metrics, {k: v for k, v in state.items() if v is not None}


# ------------------------------------------------------------------------------------------------ the node's read

WN = dict(variant="nonsi-tld", lr_mult=1.0, matrix_wd=0.1, aux_wd=0.1, r0_mult=2.8284271247461903, mc_init_mult=1.0)
BAR = dict(variant="muonc-tld", lr_mult=1.0, matrix_wd=0.2, aux_wd=0.05, r0_mult=1.0, mc_init_mult=2.8284271247461903)


def cell_tags(seeds=SEEDS, rung: str = "d512", steps: int = 3030) -> dict[str, dict[int, str]]:
    from experiments.belay_loop.speedrun_arm import ladder_label
    from experiments.grug.fast_track import belay_s7

    nsuffix = "" if steps == belay_s7.RUNGS[rung][1] else f"-n{steps}"  # as ``ladder``'s tag

    def base(cfg):
        label, _ = ladder_label(cfg["variant"], cfg["lr_mult"], cfg["matrix_wd"], cfg["aux_wd"], steps, 1.0, None, 1.0,
                                1.0, cfg["r0_mult"], None, mc_init_mult=cfg["mc_init_mult"], mc_init_law=False)
        return label

    wn, bar = base(WN), base(BAR)
    tags: dict[str, dict[int, str]] = {"control": {}, "clg": {}, "perm": {}, "bar": {}, "cclg": {}}
    for s in seeds:
        tags["control"][s] = f"{rung}-{wn}{clg_label_suffix('log')}-s{s}{nsuffix}"
        tags["clg"][s] = f"{rung}-{wn}{clg_label_suffix('clg')}-s{s}{nsuffix}"
        tags["perm"][s] = f"{rung}-{wn}{clg_label_suffix('replay', source_seed(s, seeds))}-s{s}{nsuffix}"
        tags["bar"][s] = f"{rung}-{bar}{clg_label_suffix('log')}-s{s}{nsuffix}"
        tags["cclg"][s] = f"{rung}-{bar}{clg_label_suffix('clg')}-s{s}{nsuffix}"
    return tags


def paired(a: dict[int, float], b: dict[int, float]) -> dict:
    seeds = sorted(set(a) & set(b))
    diffs = [a[s] - b[s] for s in seeds]
    out: dict = {"n": len(diffs), "per_seed": {str(s): d for s, d in zip(seeds, diffs, strict=True)}}
    if diffs:
        out["mean"] = statistics.fmean(diffs)
        out["se"] = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else None
        out["n_lower"] = sum(d < 0 for d in diffs)
    return out


def main_read() -> None:
    from experiments.belay_loop.speedrun_arm import LAD_INDEX, read_json, write_result

    seeds = tuple(int(s) for s in os.environ.get("CLG_SEEDS", ",".join(map(str, SEEDS))).split(","))
    tags = cell_tags(seeds)
    loss: dict[str, dict[int, float]] = {cell: {} for cell in tags}
    hw: dict[str, dict[int, str]] = {cell: {} for cell in tags}
    gate: dict[str, dict[int, dict]] = {cell: {} for cell in tags}
    missing = []
    for cell, by_seed in tags.items():
        for s, tag in by_seed.items():
            entry = read_json(f"{LAD_INDEX}/{tag}.json")
            if not entry or entry.get("paloma_macro_loss") is None:
                missing.append(tag)
                continue
            loss[cell][s] = float(entry["paloma_macro_loss"])
            hw[cell][s] = str(entry.get("hardware"))
            history = read_json(f"{LAD_INDEX}-clg/clg-{tag}.json")
            if history:
                m, _ = clg_metrics(history, int(entry.get("num_steps") or 3030))
                gate[cell][s] = m
            else:
                missing.append(f"clg-{tag} (history)")
    print("missing:", missing, flush=True)
    pairs = {
        "clg_minus_control": paired(loss["clg"], loss["control"]),
        "clg_minus_perm": paired(loss["clg"], loss["perm"]),
        "clg_minus_bar": paired(loss["clg"], loss["bar"]),
        "perm_minus_control": paired(loss["perm"], loss["control"]),
        "control_minus_bar": paired(loss["control"], loss["bar"]),
        "cclg_minus_bar": paired(loss["cclg"], loss["bar"]),
    }
    metrics: dict = {}
    for name, p in pairs.items():
        if "mean" in p:
            metrics[name] = p["mean"]
            metrics[f"{name}_n"] = float(p["n"])
            if p.get("se") is not None:
                metrics[f"{name}_se"] = p["se"]
            for s, d in p["per_seed"].items():
                metrics[f"{name}_s{s}"] = d
    for cell in tags:
        for s, value in loss[cell].items():
            metrics[f"{cell}_validation_loss_s{s}"] = value
        g = [gate[cell][s].get("gate_sustained_abs_z") for s in gate[cell]]
        g = [v for v in g if v is not None]
        if g:
            metrics[f"{cell}_gate_sustained_abs_z_min"] = min(g)
            metrics[f"{cell}_gate_sustained_abs_z_median"] = statistics.median(g)
            metrics[f"{cell}_gate_passes"] = float(sum(v >= 1.0 for v in g))
        for s, m in gate[cell].items():
            for key in ("gate_sustained_abs_z", "gate_sign", "gate_frac_signed_z_gt1", "clg_angle_area_ratio",
                        "clg_z_final", "clg_z_max", "clg_z_min", "clg_frac_at_peak_clip", "clg_h_mean_u0.1-0.3",
                        "clg_h_mean_u0.3-0.5", "clg_zse_mean_u0.1-0.3", "clg_zse_mean_u0.3-0.5"):  # fmt: skip
                if key in m:
                    metrics[f"{cell}_{key}_s{s}"] = m[key]
    if "control" in gate and 3 in gate["control"] and "gate_sustained_abs_z" in gate["control"][3]:
        metrics["gate_sustained_abs_z"] = gate["control"][3]["gate_sustained_abs_z"]
    gate_pass = metrics.get("gate_sustained_abs_z", -math.inf) >= 1.0
    win = (metrics.get("clg_minus_control", 1.0) <= -WIN_MARGIN and metrics.get("clg_minus_perm", 1.0) <= -WIN_MARGIN
           and metrics.get("clg_minus_bar", 1.0) < 0)  # fmt: skip
    metrics["outcome_gate_pass"] = float(gate_pass)
    metrics["outcome_win"] = float(win)
    metrics["cells_missing"] = float(len(missing))
    hardware = sorted({h for cell in hw.values() for h in cell.values()})
    state = {"hardware": ",".join(hardware), "missing": missing, "pairs": pairs}
    print(json.dumps({"metrics": metrics, "state": state}, indent=1, sort_keys=True), flush=True)
    if "clg_minus_control" not in metrics and "gate_sustained_abs_z" not in metrics:
        print("no clg-control pair and no gate history: nothing to report", file=sys.stderr)
        sys.exit(1)
    write_result(metrics, {"gradient_alignment_gate_seed3": metrics.get("gate_sustained_abs_z"), **{
        k: v for k, v in state.items() if k != "pairs"}}, "", {"pairs": pairs, "tags": tags})  # fmt: skip


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] != "read":
        raise SystemExit("usage: python -m experiments.belay_loop.clg read")
    main_read()


if __name__ == "__main__":
    main()
