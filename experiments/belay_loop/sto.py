# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node sto (proposal t0535, j13229): the measured stability edge for an early angle overshoot at d512.

Cells. d512, N = 10767, batch 128, the WN* recipe (``nonsi-tld-hlw-d512``: nonsi + tl-d, x2.83 start, hlw head
constant), stopped at u = 0.15 (``--stop-after 1615``) with the Paloma eval at the stop and no checkpoints. The matrix
angle path is a table (node elt's ELR_TABLE): the one-parameter family

    f_s(bin) = opt-fp(bin) + (s - 1) (opt-os(bin) - opt-fp(bin))       (48 post-warmup bins, elt r9520's sequences)

so s = 1 is opt-fp exactly (the peak held to u ~ 0.19), s = 2 is opt-os (FHPMB's cap-2 optimum), and every s has
first-bin factor s (``build_table``; written to elt_tables/sto_sequences.json). The planned grid is s in {1.0, 1.25,
1.52, 2.0, 2.28}; 1.52 and 2.28 are the first-bin sizes of r9530's opt-os-hl and opt-os-c4, not those sequences (their
later bins differ by up to 0.3 of the peak). The family is chosen so that only the overshoot size moves.

Per arm (``arm_report``, STO=1 in the ladder smoke): c-bar = the cosine of consecutive Muon direction steps
(update_cos.py, every 10 steps, mean over the Muon-group slices), its mean per post-warmup bin, the measured step angle
per bin, the loss-spike count, and the train and validation loss at the stop.

Spike rule: train loss x_t above its 50-step EMA m_{t-1} (alpha = 2/51) by more than 3 SD, the SD being the
exponentially weighted RMS of the residual x - m (same alpha) before step t; counted from warmup + 50 to the stop.

Registered rule (the plan, before any arm): c* = c-bar at the peak minus 0.1, from the s = 1.0 trace. Here "c-bar at
the peak" = the mean over seeds of the s = 1.0 arms' mean c-bar over bin 0 (the post-warmup bin whose factor is s,
steps 107-329), and each s is read on the same bin. edge_s = the smallest s whose seed-mean bin-0 c-bar is below c*,
linearly interpolated in s from the grid point before it; 99 when no s crosses (not found). Spike onset = the smallest
s whose arms have, on average, at least one spike step not within 3 steps of a spike of the same-seed s = 1.0 arm
(same seed = same batches, so a batch-driven bump is shared). The decision bit ``edge_in_range`` is 1 when
1.1 <= edge_s <= 1.6 and the spike onset is not below edge_s.
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

N_STEPS = 10767
STOP = 1615  # u = 0.15 of N (1615.05)
WARMUP_FRACTION = 0.01  # speedrun_arm.RECIPE_WARMUP
M_BINS = 48
GRID = (1.0, 1.25, 1.52, 2.0, 2.28, 3.0, 4.0)
ELT_TABLE = "experiments/belay_loop/elt_tables/elt_sequences.json"
STO_TABLE = "experiments/belay_loop/elt_tables/sto_sequences.json"
VARIANT = "nonsi-tld-hlw-d512"
C_DROP = 0.1
SPIKE_SD = 3.0
SPIKE_SPAN = 50
SPIKE_MATCH = 3
NOT_FOUND = 99.0
CONTROL_WINDOW = (1500, 1600)  # train-loss mean over steps 1500-1599, compared with cmb's full runs r8712 / r8713
PRIMARY_HW, PRIMARY_SEEDS = "H100", (3, 4)


def seq_name(s: float) -> str:
    return f"sto-s{s:.2f}"


def family_bins(fp: list[float], os_: list[float], s: float) -> list[float]:
    return [a + (s - 1.0) * (b - a) for a, b in zip(fp, os_, strict=True)]


def build_table(root: Path | None = None) -> dict:
    root = Path(__file__).resolve().parents[2] if root is None else root
    src = json.loads((root / ELT_TABLE).read_text())
    fp, os_ = src["sequences"]["opt-fp"]["matrix_bins"], src["sequences"]["opt-os"]["matrix_bins"]
    seqs = {seq_name(s): {"matrix_bins": family_bins(fp, os_, s), "head": "recipe", "s": s} for s in GRID}
    return {"N": src["N"], "M": src["M"], "source": f"{ELT_TABLE} (elt r9520) opt-fp / opt-os",
            "rule": "f_s = opt-fp + (s - 1) (opt-os - opt-fp)", "sequences": seqs}


def warmup_steps(steps: int = N_STEPS) -> int:
    return int(WARMUP_FRACTION * steps)


def bin_of(step: int, steps: int = N_STEPS) -> int | None:
    w = warmup_steps(steps)
    if step < w:
        return None
    return min(int((step - w) / (steps - w) * M_BINS), M_BINS - 1)


def spike_steps(losses: dict[int, float], start: int, stop: int, span: int = SPIKE_SPAN, k: float = SPIKE_SD):
    """Steps t in [start, stop) with x_t - m_{t-1} > k sd_{t-1} (EMA mean and EW RMS residual, alpha = 2/(span+1)),
    and the largest residual in SD units. The EMA runs over every logged step from the first."""
    alpha = 2.0 / (span + 1.0)
    m = var = None
    out, worst = [], -math.inf
    for t in sorted(losses):
        x = losses[t]
        if not math.isfinite(x):
            if start <= t < stop:
                out.append(t)
                worst = math.inf
            continue
        if m is None:
            m, var = x, 0.0
            continue
        r = x - m
        if start <= t < stop and var > 0:
            z = r / math.sqrt(var)
            worst = max(worst, z)
            if z > k:
                out.append(t)
        m = m + alpha * r
        var = (1 - alpha) * (var + alpha * r * r)
    return out, worst


def _series(summary: dict, key: str) -> dict[int, float]:
    rows = (summary.get("series_full") or {}).get(key) or {}
    return {int(k): float(v) for k, v in rows.items()}


def seq_of(summary: dict) -> str | None:
    for e in summary.get("opt_extra") or []:
        if str(e).startswith("elr_table_seq="):
            return str(e).split("=", 1)[1]
    return None


def s_of(summary: dict) -> float | None:
    """The cell's first-bin factor s, or None for the recipe control (no table)."""
    seq = seq_of(summary)
    if seq is None:
        return None
    m = re.fullmatch(r"sto-s(\d+\.\d+)", seq)
    if not m:
        raise ValueError(f"not a sto table sequence: {seq!r}")
    return float(m.group(1))


def arm_report(summary: dict, steps: int = N_STEPS) -> tuple[dict, dict]:
    """One stopped arm's sto metrics and state from its ladder-smoke summary. Raises when c-bar was not logged."""
    cbar = _series(summary, "cbar/hidden")
    if len(cbar) < 20:
        raise RuntimeError(f"sto: only {len(cbar)} c-bar reads in the summary (update_cos hook missing or dead)")
    head, ang = _series(summary, "cbar/head"), _series(summary, "cbar/step_angle_hidden")
    losses = {int(k): float(v) for k, v in (summary.get("train_loss_by_step") or {}).items()}
    if not losses:
        raise RuntimeError("sto: no per-step train loss in the summary")
    stop = int(summary.get("stop_after_steps") or STOP)
    w = warmup_steps(steps)
    metrics: dict = {}
    by_bin: dict[int, list] = {}
    for t, v in cbar.items():
        b = bin_of(t, steps)
        if b is not None and t < stop:
            by_bin.setdefault(b, []).append(v)
    for b, vals in sorted(by_bin.items()):
        metrics[f"cbar_bin{b}"] = statistics.fmean(vals)
    for name, ser in (("cbar_head", head), ("step_angle", ang)):
        for b in (0, 1, 2, 3):
            vals = [v for t, v in ser.items() if bin_of(t, steps) == b and t < stop]
            if vals:
                metrics[f"{name}_bin{b}"] = statistics.fmean(vals)
    warm_vals = [v for t, v in cbar.items() if t < w]
    if warm_vals:
        metrics["cbar_warmup"] = statistics.fmean(warm_vals)
    post = sorted((t, v) for t, v in cbar.items() if w <= t < stop)
    roll = [statistics.fmean(v for _, v in post[i:i + 5]) for i in range(max(len(post) - 4, 0))]
    if roll:
        metrics["cbar_min_roll5"] = min(roll)
    spikes, worst = spike_steps(losses, w + SPIKE_SPAN, stop)
    metrics["spike_count"] = float(len(spikes))
    metrics["spike_count_bin0_2"] = float(sum(1 for t in spikes if (bin_of(t, steps) or 0) <= 2))
    metrics["spike_max_z"] = worst if math.isfinite(worst) else 1e9
    last = sorted(t for t in losses if t < stop)[-50:]
    metrics["train_loss_stop_last50"] = statistics.fmean(losses[t] for t in last)
    lo, hi = CONTROL_WINDOW
    window = [losses[t] for t in losses if lo <= t < hi]
    if len(window) >= 90:
        metrics["train_loss_1500_1599"] = statistics.fmean(window)
    metrics["validation_loss_at_stop"] = summary.get("paloma_macro_loss")
    metrics["nonfinite_loss_steps"] = float(sum(1 for v in losses.values() if not math.isfinite(v)))
    s = s_of(summary)
    metrics["sto_s"] = s if s is not None else 0.0
    metrics["sto_is_recipe_control"] = float(s is None)
    state = {
        "gradient_alignment": metrics.get("cbar_bin0"),
        "effective_angular_step": metrics.get("step_angle_bin0"),
        "update_tangent_norm": metrics.get("step_angle_bin0"),
        "validation_loss": summary.get("paloma_macro_loss"),
        "tokens_per_second": summary.get("tokens_per_second"),
        "spike_steps": spikes[:50],
        "weight_matrix_norm": ((summary.get("hidden_series") or {}).get("final") or {}).get("hidden/norm_total"),
    }
    return metrics, state


# ---------------------------------------------------------------- the read


def _edge(cbar_by_s: dict[float, float], c_star: float) -> float:
    grid = sorted(cbar_by_s)
    prev = None
    for s in grid:
        c = cbar_by_s[s]
        if c < c_star:
            if prev is None or s <= 1.0:
                return s
            sp, cp = prev
            return sp + (s - sp) * (cp - c_star) / (cp - c) if cp != c else s
        prev = (s, c)
    return NOT_FOUND


def block_read(arms: list[dict]) -> dict:
    """One hardware block: arms = [{"s", "seed", "m" (arm_report metrics), "spikes"}]; s = None is the recipe."""
    cells: dict[float, list] = {}
    for a in arms:
        if a["s"] is not None:
            cells.setdefault(a["s"], []).append(a)
    if 1.0 not in cells:
        raise RuntimeError("no s = 1.0 arm in the block: c* cannot be set")
    base = {a["seed"]: a for a in cells[1.0]}
    c_peak = statistics.fmean(a["m"]["cbar_bin0"] for a in cells[1.0])
    c_star = c_peak - C_DROP
    out: dict = {"c_peak": c_peak, "c_star": c_star, "seeds": sorted({a["seed"] for a in arms})}
    cbar = {}
    excess_by_s = {}
    for s, group in sorted(cells.items()):
        cbar[s] = statistics.fmean(a["m"]["cbar_bin0"] for a in group)
        k = f"s{s:.2f}"
        out[f"cbar_bin0/{k}"] = cbar[s]
        out[f"n/{k}"] = len(group)
        for key in ("cbar_bin1", "cbar_bin2", "cbar_bin3", "cbar_min_roll5", "step_angle_bin0", "spike_count",
                    "spike_max_z", "train_loss_stop_last50", "validation_loss_at_stop", "nonfinite_loss_steps"):
            vals = [a["m"][key] for a in group if a["m"].get(key) is not None]
            if vals:
                out[f"{key}/{k}"] = statistics.fmean(vals)
        excess, dl, dv, ratio = [], [], [], []
        for a in group:
            b = base.get(a["seed"])
            if b is None:
                continue
            ref = set(b["spikes"])
            excess.append(sum(1 for t in a["spikes"] if not any(abs(t - r) <= SPIKE_MATCH for r in ref)))
            dl.append(a["m"]["train_loss_stop_last50"] - b["m"]["train_loss_stop_last50"])
            if a["m"].get("validation_loss_at_stop") is not None and b["m"].get("validation_loss_at_stop") is not None:
                dv.append(a["m"]["validation_loss_at_stop"] - b["m"]["validation_loss_at_stop"])
            if a["m"].get("step_angle_bin0") and b["m"].get("step_angle_bin0"):
                ratio.append(a["m"]["step_angle_bin0"] / b["m"]["step_angle_bin0"])
        if excess:
            excess_by_s[s] = statistics.fmean(excess)
            out[f"excess_spikes/{k}"] = excess_by_s[s]
        if dl:
            out[f"d_train_loss_vs_s1/{k}"] = statistics.fmean(dl)
        if dv:
            out[f"d_val_loss_vs_s1/{k}"] = statistics.fmean(dv)
        if ratio:
            out[f"step_angle_ratio_vs_s1/{k}"] = statistics.fmean(ratio)
    edge = _edge(cbar, c_star)
    onset = min((s for s, e in excess_by_s.items() if s > 1.0 and e >= 1.0), default=NOT_FOUND)
    out.update(edge_s=edge, edge_found=float(edge < NOT_FOUND), spike_onset_s=onset,
               edge_in_range=float(1.1 <= edge <= 1.6 and onset >= edge))
    return out


def load_arms(index: str) -> list[dict]:
    from rigging.filesystem.storage_path import StoragePath

    arms = []
    for path in StoragePath(index).ls():
        if not str(path).endswith(".json"):
            continue
        summary = json.loads(path.read_bytes())
        if summary.get("variant") != VARIANT or int(summary.get("stop_after_steps") or 0) != STOP:
            continue
        try:
            s = s_of(summary)
        except ValueError:
            continue
        m, st = arm_report(summary)
        arms.append({"s": s, "seed": int(summary["seed"]), "hw": summary.get("hardware"), "m": m,
                     "spikes": st["spike_steps"], "tag": summary.get("tag"), "url": summary.get("tracking_url")})
    return arms


def read(index: str) -> dict:
    arms = load_arms(index)
    if not arms:
        raise RuntimeError(f"sto read: no sto arms in {index}")
    by_hw: dict[str, list] = {}
    for a in arms:
        by_hw.setdefault(a["hw"] or "?", []).append(a)
    metrics: dict = {"n_arms": float(len(arms))}
    blocks = {}
    for hw, group in sorted(by_hw.items()):
        if any(a["s"] == 1.0 for a in group):
            blocks[hw] = block_read(group)
    primary = [a for a in by_hw.get(PRIMARY_HW, []) if a["seed"] in PRIMARY_SEEDS]
    have = {a["s"] for a in primary}
    need = {1.0, 1.25, 1.52, 2.0, 2.28}
    if not need <= have:
        raise RuntimeError(f"sto read: the primary H100 block lacks s = {sorted(need - have)}")
    prim = block_read(primary)
    metrics.update({k: v for k, v in prim.items() if isinstance(v, (int, float))})
    for hw, res in blocks.items():
        tag = re.sub(r"[^A-Za-z0-9]+", "_", hw.lower())
        for key in ("edge_s", "edge_found", "spike_onset_s", "edge_in_range", "c_peak", "c_star"):
            metrics[f"{tag}/{key}"] = res[key]
    controls = [a for a in arms if a["s"] is None]
    for a in controls:
        if "train_loss_1500_1599" in a["m"]:
            metrics[f"control_train_loss_1500_1599/s{a['seed']}"] = a["m"]["train_loss_1500_1599"]
    return {"metrics": metrics, "primary": prim, "blocks": blocks,
            "arms": [{k: a[k] for k in ("s", "seed", "hw", "tag", "url")} | {"m": a["m"]} for a in arms]}


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "read"
    if cmd == "table":
        print(json.dumps(build_table(), indent=1))
        return
    if cmd != "read":
        raise SystemExit(f"unknown command {cmd!r}")
    from experiments.belay_loop.speedrun_arm import SMOKE_INDEX, run_dir

    index = os.environ.get("STO_INDEX") or SMOKE_INDEX
    out = read(index)
    print(json.dumps(out["metrics"], indent=1, sort_keys=True))
    url = next((a["url"] for a in out["arms"] if a.get("url")), None)
    result = {"metrics": out["metrics"], "state": {"gradient_alignment": out["primary"].get("c_peak")},
              "cost": 0.0, "tracking_url": url, "sto": out}
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
