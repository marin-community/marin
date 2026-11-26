# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node htx (t0424, the HyperTransfer test of L1): does WN given the frozen speedrun bar's EXACT per-slice
angle path, logged from the bar on the same seed and commit, tie the bar, while the WN control trails it?

Cells (d512 ladder at 3030 steps, H100 x8, LAD_INDEX index-htx, seeds 0-3, one commit):
  bar      the frozen bar (MuonC + tl-d, LR x1, matrix decay 0.2, aux decay 0.05, x2.83 start) with ANGLE_PATH=log:
           every Muon slice's exact per-update angle theta = atan2(|u_t|, |W| + <u, W/|W|>) kept in the optimizer
           state (updates bitwise the bar's; test_htx.py), written to ``{LAD_INDEX}-apath/apath-<tag>.npz``.
  replay   WN nonsi-tld x2.83 with ANGLE_PATH=replay: every Muon slice's sphere step rotated, along its own great
           circle, to the bar's logged angle for that slice and update (same seed); the radius change of its own
           step is kept (learned log-radius on non-scale-invariant slices, none on the others). Head, gains,
           embeddings and every non-Muon group stay on WN's own recipe.
  control  WN nonsi-tld x2.83 with ANGLE_PATH=log (bitwise the plain control; logs WN's own per-slice angle path).
The bar and the replay of a seed run one after the other in one arm (``--htx-chain``), so no accelerator waits for
the source. Every cell also keeps angle_log's independent every-10-step angle measured from the parameters.

Read (prediction metrics): replay_minus_bar (htxp1) and control_minus_bar (htxp2), seed means of Paloma macro loss;
per-seed values; fraction_gap_closed = mean(control - replay) / mean(control - bar) and the per-seed tracking slope;
paired last-50-step train-loss gaps; the per-slice angle match (replay's angle measured from its parameters against
the bar's logged angle, required within 1%); the allocation difference (WN control's own angle over the bar's, by
family and window).

    python -m experiments.belay_loop.htx check   (CPU: pytest test_htx.py + the cells' configs + d512 slice layout)
    python -m experiments.belay_loop.htx read    (LAD_INDEX = index-htx; HTX_SEEDS = 0,1,2,3)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys

SEEDS = (0, 1, 2, 3)
STEPS = 3030
RUNG = "d512"
R0 = 2.8284271247461903
BAR = dict(variant="muonc-tld", lr_mult=1.0, matrix_wd=0.2, aux_wd=0.05, r0_mult=1.0, mc_init_mult=R0)
WN = dict(variant="nonsi-tld", lr_mult=1.0, matrix_wd=0.1, aux_wd=0.1, r0_mult=R0, mc_init_mult=1.0)
APATH_ENV_MODES = ("log", "replay")
# Earlier H100 x8 runs of the same two plain cells at these seeds (ledger ids; Paloma macro loss): the re-run check
# (this commit's angle-path cells, bitwise their plain cells, against them) and a pooled per-seed control - bar.
PRIOR_H100 = {
    "bar": {0: (3.0228357315063477, "r7321"), 1: (3.0286192893981934, "r7322"), 2: (3.0392391681671143, "r7323"),
            3: (3.028383255004883, "r8041")},
    "control": {0: (3.0290026664733887, "r7318"), 1: (3.030050277709961, "r7319"), 2: (3.030043601989746, "r7320"),
                3: (3.0356030464172363, "r8033")},
}  # fmt: skip
MATCH_TOL = 0.01  # the node's per-slice angle match criterion (1%)
ANGLE_FLOOR = 1e-5  # below this a float32 parameter's angle is rounding-limited (~4e-8 / angle relative error)
TIE = 0.002
TRAIL = 0.003
WINDOWS = ((0.0, 0.1), (0.1, 0.5), (0.5, 0.7937), (0.7937, 1.0))
LOSS_WINDOW = 50


def _label(cfg: dict, steps: int = STEPS) -> str:
    from experiments.belay_loop.speedrun_arm import ladder_label

    out, _ = ladder_label(cfg["variant"], cfg["lr_mult"], cfg["matrix_wd"], cfg["aux_wd"], steps, 1.0, None, 1.0, 1.0,
                          cfg["r0_mult"], None, mc_init_mult=cfg["mc_init_mult"], mc_init_law=False)  # fmt: skip
    return out


def _nsuffix(rung: str, steps: int) -> str:
    from experiments.grug.fast_track import belay_s7

    return "" if steps == belay_s7.RUNGS[rung][1] else f"-n{steps}"


def plain_tags(seeds=SEEDS, rung: str = RUNG, steps: int = STEPS) -> dict[str, dict[int, str]]:
    """The bar's and WN control's tags without the angle-path suffix (earlier nodes' runs of the same cells)."""
    ns = _nsuffix(rung, steps)
    return {cell: {s: f"{rung}-{_label(cfg, steps)}-s{s}{ns}" for s in seeds}
            for cell, cfg in (("bar", BAR), ("control", WN))}  # fmt: skip


def cell_tags(seeds=SEEDS, rung: str = RUNG, steps: int = STEPS) -> dict[str, dict[int, str]]:
    """This node's cells as ``ladder`` tags them."""
    ns = _nsuffix(rung, steps)
    cells = {"bar": _label(BAR, steps) + "-aplog", "replay": _label(WN, steps) + "-aprep",
             "control": _label(WN, steps) + "-aplog"}  # fmt: skip
    return {cell: {s: f"{rung}-{lab}-s{s}{ns}" for s in seeds} for cell, lab in cells.items()}


def _index() -> str:
    from experiments.belay_loop.speedrun_arm import LAD_INDEX

    return LAD_INDEX


def source_url(seed: int, rung: str = RUNG, steps: int = STEPS) -> str:
    """The same-seed bar's angle-path history (the mirror beside LAD_INDEX that its run writes)."""
    return f"{_index()}-apath/apath-{cell_tags((seed,), rung, steps)['bar'][seed]}.npz"


def check_replay_source(url: str, steps: int) -> None:
    """Raise unless ``url`` is a finished ``log`` history of ``steps`` updates (JAX-free; the arm's parent)."""
    from experiments.grug.fast_track.angle_path_io import read_source

    table = read_source(url, steps)
    import numpy as np

    for key, v in table.items():
        if not np.all(np.isfinite(v)) or np.any(v < 0):
            raise RuntimeError(f"htx source {url}: bad angles in {key}")


# ------------------------------------------------------------------ per-run report (the arm's parent, JAX-free)


def _jsonl(url: str) -> list[dict]:
    import fsspec

    with fsspec.open(url, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def _rel_errors(got, want):
    import numpy as np

    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    m = want > ANGLE_FLOOR
    return np.abs(got[m] / want[m] - 1.0), int(np.sum(~m))


def _err_summary(prefix: str, errs) -> dict:
    import numpy as np

    errs = np.asarray(errs, np.float64)
    if errs.size == 0:
        return {f"{prefix}_n": 0.0}
    return {f"{prefix}_n": float(errs.size), f"{prefix}_max_rel": float(np.max(errs)),
            f"{prefix}_p99_rel": float(np.quantile(errs, 0.99)), f"{prefix}_median_rel": float(np.median(errs)),
            f"{prefix}_within_1pct_frac": float(np.mean(errs <= MATCH_TOL))}  # fmt: skip


def param_match(rows: list[dict], data: dict, field_src) -> tuple[list[float], int, int]:
    """Relative errors of angle_log's parameter-measured angles (rows every 10 steps: row step t = update t + 1's
    angle, W_t -> W_t+1) against ``field_src`` (steps x slices) laid out as ``data``'s keys/names."""
    import numpy as np

    names = [str(n) for n in data["names"].tolist()]
    nsl = [int(n) for n in data["nslices"].tolist()]
    col_of, col = {}, 0
    for name, n in zip(names, nsl, strict=True):
        col_of[name] = (col, n)
        col += n
    errs: list[float] = []
    missing, below = 0, 0
    for r in rows:
        t = int(r["step"])
        if t >= field_src.shape[0]:
            continue
        for name, sl in r["slices"].items():
            if sl.get("label") == "adamh":
                continue
            if name not in col_of:
                missing += 1
                continue
            c, n = col_of[name]
            if len(sl["angle"]) != n:
                missing += 1
                continue
            e, b = _rel_errors(sl["angle"], field_src[t, c:c + n])
            errs.extend(e.tolist())
            below += b
    return errs, missing, below


def family_window_ratio(data_num: dict, field_num: str, data_den: dict, steps: int) -> dict:
    """Per family and window: median over slices of (sum of ``field_num`` angles) / (sum of the bar's angles)."""
    import numpy as np

    from experiments.grug.fast_track.law_ball import family  # pure re; no JAX use

    out: dict = {}
    num, den = np.asarray(data_num[field_num], np.float64), np.asarray(data_den["angle"], np.float64)
    names = [str(n) for n in data_den["names"].tolist()]
    nsl = [int(n) for n in data_den["nslices"].tolist()]
    if [str(n) for n in data_num["names"].tolist()] != names:
        return out
    fam_cols: dict[str, list[int]] = {}
    col = 0
    for name, n in zip(names, nsl, strict=True):
        fam_cols.setdefault(family(name), []).extend(range(col, col + n))
        col += n
    for lo, hi in WINDOWS:
        a, b = round(lo * steps), round(hi * steps)
        rn, rd = num[a:b].sum(axis=0), den[a:b].sum(axis=0)
        ratio = np.where(rd > 0, rn / np.maximum(rd, 1e-30), np.nan)
        for fam, cols in fam_cols.items():
            vals = ratio[cols]
            vals = vals[np.isfinite(vals)]
            if vals.size:
                out[f"{fam}@{lo:g}-{hi:g}"] = float(np.median(vals))
        allv = ratio[np.isfinite(ratio)]
        if allv.size:
            out[f"all@{lo:g}-{hi:g}"] = float(np.median(allv))
            out[f"all_spread@{lo:g}-{hi:g}"] = float(np.quantile(allv, 0.9) / max(np.quantile(allv, 0.1), 1e-30))
    return out


def run_report(tag: str, mode: str, source: str | None, steps: int) -> tuple[dict, dict]:
    """Per-arm metrics (prefix ``apath_``): history completeness, the replay's match to its source (in-state and
    from the parameters), the logger against the parameter measurement, and the angle area."""
    import numpy as np

    from experiments.belay_loop.speedrun_arm import log, store
    from experiments.grug.fast_track.angle_path_io import read_npz

    metrics: dict = {}
    state: dict = {}
    try:
        data = read_npz(f"{store()}/keep/apath-{tag}.npz")
    except Exception as exc:  # noqa: BLE001
        log(f"htx: no angle-path history for {tag}: {exc!r}")
        return {"apath_complete": 0.0}, {}
    count = int(data["count"])
    metrics["apath_complete"] = float(count >= steps)
    metrics["apath_count"] = float(count)
    metrics["apath_slices"] = float(data["angle"].shape[1])
    metrics["apath_nodir"] = float(int(data["nodir"]))
    ang = np.asarray(data["angle"][:steps], np.float64)
    metrics["apath_angle_area_mean_slice"] = float(np.mean(ang.sum(axis=0)))
    state["effective_angular_step"] = float(np.median(ang[: round(0.7937 * steps)]))
    state["radial_update"] = float(np.median(np.asarray(data["radial"][:steps], np.float64)))
    rows = []
    try:
        rows = _jsonl(f"{store()}/keep/angles-{tag}.jsonl")
    except Exception as exc:  # noqa: BLE001
        log(f"htx: no angle_log rows for {tag}: {exc!r}")
    if mode == "replay" and source:
        src = read_npz(source)
        if src["keys"].tolist() != data["keys"].tolist():
            raise RuntimeError(f"htx: {tag}'s slices differ from its source {source}")
        e, below = _rel_errors(ang, np.asarray(src["angle"][:steps], np.float64))
        metrics.update(_err_summary("apath_state_match", e))
        errs, missing, below_p = param_match(rows, data, np.asarray(src["angle"], np.float64))
        metrics.update(_err_summary("apath_param_match", errs))
        metrics["apath_param_match_missing"] = float(missing)
        metrics["apath_param_match_below_floor"] = float(below_p)
        inner = np.asarray(data["inner_angle"][:steps], np.float64)
        metrics["apath_inner_over_replayed_area"] = float(np.sum(inner) / max(np.sum(ang), 1e-30))
    else:
        errs, missing, below_p = param_match(rows, data, ang)
        metrics.update(_err_summary("apath_logger_vs_param", errs))
        metrics["apath_logger_vs_param_missing"] = float(missing)
    log(f"htx {tag}: " + json.dumps({k: v for k, v in metrics.items() if "match" in k or "logger" in k}))
    return metrics, state


# ------------------------------------------------------------------ chained arm: bar (log), then replay


def chain(args) -> None:
    """The bar of ``--seed`` with ANGLE_PATH=log, then WN nonsi-tld x2.83 replaying its angles (same seed), one after
    the other on this host. A rerun skips a finished cell (its store summary). result.json carries both cells'
    metrics (``bar_`` / ``replay_`` prefixes); the arm's validation_loss is the replay's."""
    from pathlib import Path  # noqa: F401

    from experiments.belay_loop.speedrun_arm import ladder, progress, run_dir, write_result

    bar_args = {"variant": args.variant, "lr_mult": args.lr_mult, "matrix_wd": args.matrix_wd, "aux_wd": args.aux_wd,
                "r0_mult": getattr(args, "r0_mult", 1.0), "mc_init_mult": getattr(args, "mc_init_mult", 1.0)}
    if any(abs(float(bar_args[k]) - float(BAR[k])) > 1e-12 for k in ("lr_mult", "matrix_wd", "aux_wd", "r0_mult",
                                                                     "mc_init_mult")) or args.variant != BAR["variant"]:
        raise ValueError(f"--htx-chain starts from the frozen bar's command ({BAR}), got {bar_args}")
    if os.environ.get("ANGLE_PATH") or os.environ.get("ELR_ALLOC") or os.environ.get("ELR_CLG"):
        raise ValueError("--htx-chain sets ANGLE_PATH itself; no ANGLE_PATH / ELR_ALLOC / ELR_CLG in its env")
    base = {**vars(args), "htx_chain": False}
    cells = (("bar", argparse.Namespace(**base), "log"),
             ("replay", argparse.Namespace(**{**base, **{k: v for k, v in WN.items()}}), "replay"))  # fmt: skip
    results = {}
    for i, (cell, cell_args, mode) in enumerate(cells):
        os.environ["ANGLE_PATH"] = mode
        ladder(cell_args)
        results[cell] = json.loads((run_dir() / "result.json").read_text())
        (run_dir() / f"result-{cell}.json").write_text(json.dumps(results[cell], indent=1, sort_keys=True))
        progress((i + 1) / len(cells), cell=cell, seed=args.seed,
                 validation_loss=results[cell]["metrics"].get("validation_loss"))  # fmt: skip
    os.environ.pop("ANGLE_PATH", None)
    metrics = {f"{cell}_{k}": v for cell, r in results.items() for k, v in r["metrics"].items()}
    state = {f"{cell}_{k}": v for cell, r in results.items() for k, v in r["state"].items()}
    metrics["validation_loss"] = results["replay"]["metrics"]["validation_loss"]
    metrics["bar_validation_loss"] = results["bar"]["metrics"]["validation_loss"]
    metrics["replay_minus_bar_seed"] = metrics["validation_loss"] - metrics["bar_validation_loss"]
    state.update({k: results["replay"]["state"].get(k) for k in ("effective_angular_step", "radial_update")})
    extra = {"cells": {cell: {"tag": r.get("tag"), "tracking_url": r.get("tracking_url")} for cell, r in results.items()},
             "rung": args.rung}  # fmt: skip
    write_result(metrics, state, results["replay"]["tracking_url"], extra)


# ------------------------------------------------------------------ read


def _paired(a: dict, b: dict) -> dict:
    seeds = sorted(set(a) & set(b))
    d = [a[s] - b[s] for s in seeds]
    out: dict = {"n": len(d), "per_seed": {str(s): v for s, v in zip(seeds, d, strict=True)}}
    if d:
        out["mean"] = statistics.fmean(d)
        if len(d) > 1:
            out["se"] = statistics.stdev(d) / math.sqrt(len(d))
    return out


def _train_last(entry: dict, steps: int) -> float | None:
    losses = {int(k): float(v) for k, v in (entry.get("train_loss_by_step") or {}).items()}
    vals = [losses[s] for s in range(steps - LOSS_WINDOW, steps) if s in losses]
    return statistics.fmean(vals) if len(vals) >= LOSS_WINDOW // 2 else None


def _end_family_norms(rows: list[dict]) -> dict:
    if not rows:
        return {}
    from experiments.grug.fast_track.law_ball import family

    last = max(rows, key=lambda r: int(r["step"]))
    sq: dict[str, float] = {}
    for name, sl in last["slices"].items():
        fam = family(name)
        sq[fam] = sq.get(fam, 0.0) + sum(n * n for n in sl["norm"])
    return {f: math.sqrt(v) for f, v in sq.items()}


def main_read() -> None:
    import numpy as np

    from experiments.belay_loop.speedrun_arm import read_json, write_result
    from experiments.grug.fast_track.angle_path_io import read_npz

    seeds = tuple(int(s) for s in os.environ.get("HTX_SEEDS", ",".join(map(str, SEEDS))).split(","))
    idx = _index()
    tags = cell_tags(seeds)
    loss: dict[str, dict[int, float]] = {c: {} for c in tags}
    train: dict[str, dict[int, float]] = {c: {} for c in tags}
    entries: dict[str, dict[int, dict]] = {c: {} for c in tags}
    missing, hw = [], set()
    for cell, by_seed in tags.items():
        for s, tag in by_seed.items():
            e = read_json(f"{idx}/{tag}.json")
            if not e or e.get("paloma_macro_loss") is None:
                missing.append(tag)
                continue
            entries[cell][s] = e
            loss[cell][s] = float(e["paloma_macro_loss"])
            hw.add(str(e.get("hardware")))
            if (v := _train_last(e, int(e.get("num_steps") or STEPS))) is not None:
                train[cell][s] = v
    print("missing:", missing, flush=True)
    pairs = {"replay_minus_bar": _paired(loss["replay"], loss["bar"]),
             "control_minus_bar": _paired(loss["control"], loss["bar"]),
             "control_minus_replay": _paired(loss["control"], loss["replay"]),
             "train50_replay_minus_bar": _paired(train["replay"], train["bar"]),
             "train50_control_minus_bar": _paired(train["control"], train["bar"]),
             "train50_control_minus_replay": _paired(train["control"], train["replay"])}  # fmt: skip
    metrics: dict = {}
    for name, p in pairs.items():
        if "mean" in p:
            metrics[name] = p["mean"]
            metrics[f"{name}_n"] = float(p["n"])
            if "se" in p:
                metrics[f"{name}_se"] = p["se"]
            for s, d in p["per_seed"].items():
                metrics[f"{name}_s{s}"] = d
    full = sorted(set(loss["control"]) & set(loss["bar"]) & set(loss["replay"]))
    if full:
        x = [loss["control"][s] - loss["bar"][s] for s in full]
        y = [loss["control"][s] - loss["replay"][s] for s in full]
        if abs(statistics.fmean(x)) > 1e-9:
            metrics["fraction_gap_closed"] = statistics.fmean(y) / statistics.fmean(x)
        sxx = sum(v * v for v in x)
        if sxx > 0:
            metrics["tracking_slope"] = sum(a * b for a, b in zip(x, y, strict=True)) / sxx  # 1 = replay is the bar
        metrics["seeds_complete"] = float(len(full))
    for cell in tags:
        for s, v in loss[cell].items():
            metrics[f"{cell}_validation_loss_s{s}"] = v
    # the earlier H100 runs of the plain bar and control: re-run differences, and pooled per-seed references
    prior = {c: {s: v for s, (v, _) in PRIOR_H100[c].items() if s in seeds} for c in PRIOR_H100}
    pooled = {c: {s: statistics.fmean([d[s] for d in (loss[c], prior[c]) if s in d])
                  for s in seeds if s in loss[c] or s in prior[c]} for c in ("bar", "control")}  # fmt: skip
    for name, p in {"bar_rerun_minus_prior": _paired(loss["bar"], prior["bar"]),
                    "control_rerun_minus_prior": _paired(loss["control"], prior["control"]),
                    "pooled_control_minus_bar": _paired(pooled["control"], pooled["bar"]),
                    "replay_minus_pooled_bar": _paired(loss["replay"], pooled["bar"]),
                    "pooled_control_minus_replay": _paired(pooled["control"], loss["replay"])}.items():  # fmt: skip
        pairs[name] = p
        if "mean" in p:
            metrics[name] = p["mean"]
            if "se" in p:
                metrics[f"{name}_se"] = p["se"]
            for s, d in p["per_seed"].items():
                metrics[f"{name}_s{s}"] = d
    # angle match and allocation, per seed
    match_all: list[float] = []
    alloc: dict[str, list[float]] = {}
    end_norms: dict[str, dict] = {}
    load_errors = []
    for s in seeds:
        try:
            bar = read_npz(f"{idx}-apath/apath-{tags['bar'][s]}.npz")
        except Exception as exc:  # noqa: BLE001
            load_errors.append(f"bar s{s}: {exc!r}")
            continue
        bar_angle = np.asarray(bar["angle"], np.float64)
        try:
            rep = read_npz(f"{idx}-apath/apath-{tags['replay'][s]}.npz")
            rows = _jsonl(f"{idx}-angles/angles-{tags['replay'][s]}.jsonl")
            errs, miss, _ = param_match(rows, rep, bar_angle)
            match_all.extend(errs)
            for k, v in _err_summary(f"angle_match_s{s}", errs).items():
                metrics[k] = v
            metrics[f"angle_match_s{s}_missing"] = float(miss)
            se, _ = _rel_errors(rep["angle"][:STEPS], bar_angle[:STEPS])
            metrics[f"angle_state_match_s{s}_max_rel"] = float(np.max(se)) if se.size else float("nan")
            for k, v in family_window_ratio(rep, "inner_angle", bar, STEPS).items():
                alloc.setdefault(f"replay_inner_over_bar/{k}", []).append(v)
            end_norms.setdefault("replay", {})[s] = _end_family_norms(rows)
        except Exception as exc:  # noqa: BLE001
            load_errors.append(f"replay s{s}: {exc!r}")
        try:
            ctl = read_npz(f"{idx}-apath/apath-{tags['control'][s]}.npz")
            for k, v in family_window_ratio(ctl, "angle", bar, STEPS).items():
                alloc.setdefault(f"control_over_bar/{k}", []).append(v)
            end_norms.setdefault("control", {})[s] = _end_family_norms(
                _jsonl(f"{idx}-angles/angles-{tags['control'][s]}.jsonl"))
        except Exception as exc:  # noqa: BLE001
            load_errors.append(f"control s{s}: {exc!r}")
        try:
            end_norms.setdefault("bar", {})[s] = _end_family_norms(_jsonl(f"{idx}-angles/angles-{tags['bar'][s]}.jsonl"))
        except Exception as exc:  # noqa: BLE001
            load_errors.append(f"bar rows s{s}: {exc!r}")
    metrics.update(_err_summary("angle_match", match_all))
    if match_all:
        metrics["angle_match_pass"] = float(max(match_all) <= MATCH_TOL)
    for k, v in alloc.items():
        if "/all" in k:
            metrics[f"alloc_{k}"] = statistics.fmean(v)
    if "replay_minus_bar" in metrics and "control_minus_bar" in metrics:
        rb, cb = metrics["replay_minus_bar"], metrics["control_minus_bar"]
        metrics["outcome"] = 1.0 if (abs(rb) <= TIE and cb >= TRAIL) else 2.0 if rb > TIE else 3.0
    metrics["cells_missing"] = float(len(missing))
    state = {"hardware": ",".join(sorted(hw)), "missing": missing, "load_errors": load_errors,
             "effective_angular_step": metrics.get("alloc_control_over_bar/all@0.1-0.5"),
             "weight_matrix_norm": end_norms,
             "allocation_by_family": {k: statistics.fmean(v) for k, v in alloc.items()}}  # fmt: skip
    print(json.dumps({"metrics": metrics, "state": {k: v for k, v in state.items() if k != "weight_matrix_norm"}},
                     indent=1, sort_keys=True), flush=True)  # fmt: skip
    if not full:
        print("no seed has all three cells: nothing to report", file=sys.stderr)
        sys.exit(1)
    write_result(metrics, state, "", {"pairs": pairs, "tags": tags})


# ------------------------------------------------------------------ check


def check() -> None:
    """CPU code check, no training: pytest test_htx.py; the cells' configs as the arms build them (each angle-path
    cell = its plain cell but the angle_path flags); the d512 bar's and WN's Muon slice layouts identical (so a
    replay's source matches slice for slice)."""
    import dataclasses
    import re
    import subprocess

    from experiments.belay_loop.speedrun_arm import build_config, ladder_label, run_dir, store, tld_start

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "-rfE", "--tb=short", "-o", "addopts=", "-p", "no:cacheprovider",
         "-n", "0", "experiments/belay_loop/test_htx.py"],
        capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )  # fmt: skip
    output = proc.stdout + proc.stderr
    (run_dir() / "pytest.txt").write_text(output)
    print(output[-8000:])
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", output)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", output)) else 0
    checks: dict = {}

    def build(cfg, extra=()):
        label, ext = ladder_label(cfg["variant"], cfg["lr_mult"], cfg["matrix_wd"], cfg["aux_wd"], STEPS, 1.0, None,
                                  1.0, 1.0, cfg["r0_mult"], None, mc_init_mult=cfg["mc_init_mult"])  # fmt: skip
        config, _ = build_config(cfg["variant"], 0, STEPS, f"checkhtx-{label}", f"{store()}/checkhtx/{label}", RUNG,
                                 ext + tuple(extra))  # fmt: skip
        return config

    bar, bar_log = build(BAR), build(BAR, ("angle_path=log",))
    ctl, ctl_log = build(WN), build(WN, ("angle_path=log",))
    rep = build(WN, ("angle_path=replay", "angle_path_source=s3://x/apath.npz"))
    same = ("model",)
    for name, (a, b, fields) in {"bar_log": (bar_log, bar, {"angle_path"}),
                                 "control_log": (ctl_log, ctl, {"angle_path"}),
                                 "replay": (rep, ctl, {"angle_path", "angle_path_source"})}.items():  # fmt: skip
        differs = {f.name for f in dataclasses.fields(a.optimizer)
                   if getattr(a.optimizer, f.name) != getattr(b.optimizer, f.name)}  # fmt: skip
        checks[f"{name}/optimizer_differs_only_in_angle_path"] = differs == fields
        checks[f"{name}/same_model_steps_batch_seed_data"] = (
            all(getattr(a, k) == getattr(b, k) for k in same)
            and a.trainer.trainer.num_train_steps == b.trainer.trainer.num_train_steps == STEPS
            and a.trainer.trainer.train_batch_size == b.trainer.trainer.train_batch_size
            and a.trainer.trainer.seed == b.trainer.trainer.seed
            and sorted(a.data.components) == sorted(b.data.components))  # fmt: skip
    b, w = bar.optimizer, ctl.optimizer
    checks["bar_is_frozen_bar"] = (b.muonw and b.muonc and b.muonw_lr_mult == 1.0 and b.muonw_matrix_weight_decay == 0.2
                                   and b.muonw_aux_weight_decay == 0.05 and abs(b.muonw_init_mult - R0) < 1e-12
                                   and b.anneal_on and b.matrix_anneal_start == tld_start(STEPS))  # fmt: skip
    checks["control_is_nonsi_tld_x2.83"] = (w.radial_muonh == "nonsi" and abs(w.radial_r0_mult - R0) < 1e-12
                                            and w.anneal_on and w.matrix_anneal_start == tld_start(STEPS))  # fmt: skip
    checks["same_model_bar_and_wn"] = bar.model == ctl.model
    # d512 slice layouts (eval_shape, no init), as both carriers label them
    import equinox as eqx
    import jax
    import numpy as np
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.angle_path import slice_layout
    from experiments.grug.fast_track.model import Transformer

    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        shapes = jax.eval_shape(lambda: Transformer.init(ctl.model, key=jax.random.key(0)))
    params = eqx.filter(shapes, lambda x: isinstance(x, jax.ShapeDtypeStruct))
    lay_b = slice_layout(params, bar.optimizer.create_mask(params))
    lay_w = slice_layout(params, ctl.optimizer.create_mask(params))
    checks["d512_slice_layout_identical"] = lay_b == lay_w and len(lay_b) > 0
    n_slices = sum(n for _, n in lay_w)
    tags = cell_tags()
    checks["tags_distinct"] = len({t for d in tags.values() for t in d.values()}) == 3 * len(SEEDS)
    ok = proc.returncode == 0 and failed == 0 and passed >= 4 and all(checks.values())
    metrics = {"htx_check_pass": float(ok), "pytest_exit": float(proc.returncode), "passed": float(passed),
               "failed": float(failed), "d512_muon_leaves": float(len(lay_w)), "d512_muon_slices": float(n_slices),
               "history_mb": 3 * STEPS * n_slices * 4 / 1e6,
               **{f"check/{k}": float(v) for k, v in checks.items()}}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps({"metrics": metrics, "state": {"tags": tags}, "cost": 0.0,
                                                       "tracking_url": ""}, indent=1, sort_keys=True))  # fmt: skip
    print(f"htx check: pytest {passed} passed {failed} failed (exit {proc.returncode}); d512 {len(lay_w)} Muon leaves, "
          f"{n_slices} slices; failed checks {[k for k, v in checks.items() if not v]}: {'PASS' if ok else 'FAIL'}",
          flush=True)  # fmt: skip
    if not ok:
        raise SystemExit("htx check failed")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"read": main_read, "check": check}[mode]()
    sys.stdout.flush()
    os._exit(0)
