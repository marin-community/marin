# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node d7h read (CPU): does WN with the ruling's closed-form head multiplier (hlw) beat MuonC + tl-d given
the same x2.83 start, at the Belay d768 ladder rung?

Cells (d768 rung, 30389 steps, 8xH100, training code of 51c630743 = 200d4a13b's, plus the hlw variant ported from
ee2c5340f; the variant only sets the model's logit_mult to hlw_law.training_c("d768") = 1.4401696257710037):
  hlw   d768-nonsi-tld-hlw-d768-m1-r1-i2.82843   this node, ``$LAD_INDEX``, seeds 3-8
  c283  d768-muonc-tld-m1-w0.1-a0.05-x2.83        d7c (r7832-r7837), ``$D7C_INDEX``, seeds 3-8      (the bar)
  wnc1  d768-nonsi-tld-m1-r1-i2.82843             j12248 (r7806-r7809), ``$WNC1_INDEX``, seeds 3-6  (c = 1, labelled)
  lgt   d768-nonsi-tld-lgt-m1-r1-i2.82843         d7f (r7412/r7468/r7805/r7804) ``$D7F_INDEX`` s3-6; d7c s7-8
                                                   (learned scale: a labelled relaxation, not the ruling's form)
  c1    d768-muonc-tld-m1-w0.1-a0.05              d7f s3-6, d7c s7-8 (x1-start bar, labelled)
Same seed = same batches, so pairs are by seed. Final metric: the index entry's Paloma macro CE.

Primary (prediction d7hp1): ``hlw_minus_c283`` = paired mean over seeds 3-6, with ``hlw_minus_c283_paired_wins``.
Counts as a lead when mean <= -0.002 and wins >= 3 of 4 (``d7h_hlw_lead_counts``). Secondary, labelled: seeds 3-8.

State (measured): the effective logit scale path E_t = c x exp(s_t) x |W_head|_F x |g|_2 (lgs.eff_series) of every
cell at u = 0.1/0.3/0.5/0.7937/1.0, per-family |W| over step 0 at the same marks, tokens/s.

    READ_NOW=1 JAX_PLATFORMS=cpu LAD_INDEX=... python -m experiments.belay_loop.d7h_read
    D7H_CHECK=1 JAX_PLATFORMS=cpu LAD_INDEX=... python -m experiments.belay_loop.d7h_read   (config + aggregation check)
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

from experiments.belay_loop.speedrun_arm import LAD_INDEX, log, progress, read_json, run_dir

R0 = 2.8284271247461903
RUNG = "d768"
C_D768 = 1.4401696257710037  # hlw_law.training_c("d768"), as r3146/r3147 trained with
ROOT = "s3://marin-us-east-04a/kaiyuew/research-loop"
D7C_INDEX = os.environ.get("D7C_INDEX", f"{ROOT}/index-d7c-j12267")
WNC1_INDEX = os.environ.get("WNC1_INDEX", f"{ROOT}/index-d7c-j12248")
D7F_INDEX = os.environ.get("D7F_INDEX", f"{ROOT}/index-elr-j12165")
PRIMARY = (3, 4, 5, 6)
EXTRA = tuple(int(s) for s in os.environ.get("D7H_EXTRA_SEEDS", "7,8").split(",") if s)
LABELS = {
    "hlw": "nonsi-tld-hlw-d768-m1-r1-i2.82843",
    "c283": "muonc-tld-m1-w0.1-a0.05-x2.83",
    "wnc1": "nonsi-tld-m1-r1-i2.82843",
    "lgt": "nonsi-tld-lgt-m1-r1-i2.82843",
    "c1": "muonc-tld-m1-w0.1-a0.05",
}
CELL_SEEDS = {"hlw": PRIMARY + EXTRA, "c283": PRIMARY + EXTRA, "wnc1": PRIMARY, "lgt": PRIMARY + EXTRA,
              "c1": PRIMARY + EXTRA}  # fmt: skip
PAIRS = (("hlw", "c283"), ("hlw", "wnc1"), ("hlw", "lgt"), ("hlw", "c1"), ("lgt", "c283"), ("wnc1", "c283"))
MARGIN = 0.002
MARKS = (0.1, 0.3, 0.5, 0.7937, 1.0)


def index_of(cell: str, seed: int) -> str:
    if cell == "hlw":
        return LAD_INDEX
    if cell == "c283":
        return D7C_INDEX
    if cell == "wnc1":
        return WNC1_INDEX
    return D7F_INDEX if seed in PRIMARY else D7C_INDEX


def entry(cell: str, seed: int):
    url = f"{index_of(cell, seed)}/{RUNG}-{LABELS[cell]}-s{seed}.json"
    try:
        return read_json(url)
    except Exception as exc:  # noqa: BLE001
        log(f"unreadable {url}: {exc!r}")
        return None


def paired(diffs: list[float]) -> dict:
    n = len(diffs)
    if n == 0:
        return {"n": 0}
    mean = statistics.fmean(diffs)
    se = statistics.stdev(diffs) / math.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "se": se, "wins": sum(d < 0 for d in diffs)}


def want() -> list[tuple[str, int]]:
    return [(c, s) for c in LABELS for s in CELL_SEEDS[c]]


def look() -> dict:
    found = {}
    for c, s in want():
        e = entry(c, s)
        if e and e.get("paloma_macro_loss"):
            found[(c, s)] = e
    return found


def wait_for_entries() -> dict:
    items = want()
    primary = {(c, s) for c in ("hlw", "c283") for s in PRIMARY}
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "40")) * 3600
    extra_grace = float(os.environ.get("D7H_EXTRA_GRACE_H", "6")) * 3600
    primary_done_at = None
    while True:
        found = look()
        progress(len(found) / len(items), entries_found=len(found))
        if primary <= set(found) and primary_done_at is None:
            primary_done_at = time.time()
        if len(found) == len(items) or time.time() > deadline or os.environ.get("READ_NOW") == "1":
            return found
        if primary_done_at is not None and time.time() > primary_done_at + extra_grace:
            log("primary pairs complete; extra seeds not all in after the grace period, reading without them")
            return found
        log(f"{len(found)} of {len(items)} d768 index entries present; next look in 10 min")
        time.sleep(600)


def family_paths(e: dict) -> dict[str, list[tuple[int, float]]]:
    paths = (e.get("hidden_series") or {}).get("paths") or {}
    return {k.removeprefix("hidden/norm/"): [(int(s), float(v)) for s, v in rows]
            for k, rows in paths.items() if k.startswith("hidden/norm/") and rows}  # fmt: skip


def at(rows: list[tuple[int, float]], step: float) -> float:
    return min(rows, key=lambda r: abs(r[0] - step))[1]


def summarize(found: dict) -> tuple[dict, dict, list[str]]:
    from experiments.belay_loop.lgs import eff_series

    metrics: dict = {}
    state: dict = {"lad_index": LAD_INDEX, "d7c_index": D7C_INDEX, "wnc1_index": WNC1_INDEX, "d7f_index": D7F_INDEX,
                   "labels": LABELS}  # fmt: skip
    loss = {c: {s: found[(c, s)]["paloma_macro_loss"] for s in CELL_SEEDS[c] if (c, s) in found} for c in LABELS}
    state["loss"] = {c: {str(s): v for s, v in d.items()} for c, d in loss.items()}
    for key in ("loop_run_id", "hardware", "resumed", "tracking_url", "logit_mult"):
        state[key] = {f"{c}/s{s}": e.get(key) for (c, s), e in sorted(found.items())}
    metrics["entries_found"] = float(len(found))
    metrics["entries_off_h100"] = float(sum(e.get("hardware") != "H100" for e in found.values()))
    hlw_c = [found[("hlw", s)].get("logit_mult") for s in PRIMARY + EXTRA if ("hlw", s) in found]
    metrics["hlw_logit_mult_ok"] = float(bool(hlw_c) and all(abs(float(c or 0) - C_D768) < 1e-9 for c in hlw_c))
    for a, b in PAIRS:
        for tag, seeds in (("", PRIMARY), ("_s3_8", PRIMARY + EXTRA)):
            common = [s for s in seeds if s in loss[a] and s in loss[b]]
            diffs = [loss[a][s] - loss[b][s] for s in common]
            for s, d in zip(common, diffs):
                metrics[f"{a}_minus_{b}_s{s}"] = d
            for k, v in paired(diffs).items():
                metrics[f"{a}_minus_{b}_paired{tag}_{k}"] = v
    metrics["hlw_minus_c283"] = metrics.get("hlw_minus_c283_paired_mean")
    for c in LABELS:
        vals = [loss[c][s] for s in PRIMARY if s in loss[c]]
        if vals:
            metrics[f"{c}_mean_s3_6"] = statistics.fmean(vals)
        tps = [t for s in CELL_SEEDS[c] if (c, s) in found and (t := found[(c, s)].get("tokens_per_second"))]
        if tps:
            metrics[f"{c}_tokens_per_second"] = statistics.fmean(tps)
    # The main metric of this node's own training cell (hlw), seeds 3-6.
    metrics["validation_loss"] = metrics.get("hlw_mean_s3_6")
    n = metrics.get("hlw_minus_c283_paired_n", 0)
    metrics["d7h_hlw_lead_counts"] = float(
        n == len(PRIMARY) and metrics["hlw_minus_c283_paired_mean"] <= -MARGIN and metrics["hlw_minus_c283_paired_wins"] >= 3
    )
    # Effective logit scale path (measured; lgs.eff_series) and per-family |W| growth.
    for c in LABELS:
        logs = {u: [] for u in MARKS}
        grow: dict = {}
        for s in CELL_SEEDS[c]:
            e = found.get((c, s))
            if not e:
                continue
            steps = e.get("last_step") or e.get("rung_steps") or e.get("num_steps")
            eff = eff_series(e)
            if eff and steps:
                for u in MARKS:
                    st = min(eff, key=lambda k: abs(k - u * steps))
                    if eff[st] > 0:
                        logs[u].append(math.log(eff[st]))
                state[f"{c}/s{s}/effective_logit_scale_path"] = {str(k): eff[k] for k in sorted(eff)[:: max(1, len(eff) // 40)]}
            for fam, rows in family_paths(e).items():
                w0 = at(rows, 0)
                if w0 and w0 > 0 and steps:
                    for u in MARKS:
                        grow.setdefault(fam, {}).setdefault(u, []).append(at(rows, u * steps) / w0)
        for u, vs in logs.items():
            if vs:
                metrics[f"{c}_log_effective_logit_scale_u{u:g}"] = statistics.fmean(vs)
        for fam, by_u in grow.items():
            for u, vs in by_u.items():
                state[f"{c}/weight_matrix_norm_over_step0/{fam}/u{u:g}"] = statistics.fmean(vs)
        for u in MARKS:
            vals = [statistics.fmean(by_u[u]) for by_u in grow.values() if u in by_u]
            if vals:
                metrics[f"{c}_weight_matrix_norm_over_step0_median_u{u:g}"] = statistics.median(vals)
    for c in ("hlw", "wnc1", "lgt"):
        for u in MARKS:
            a, b = metrics.get(f"{c}_log_effective_logit_scale_u{u:g}"), metrics.get(f"c283_log_effective_logit_scale_u{u:g}")
            if a is not None and b is not None:
                metrics[f"dlog_effective_logit_scale_{c}_minus_c283_u{u:g}"] = a - b
    state["note"] = ("effective logit scale E = c x exp(s) x |W_head|_F x |g|_2 (measured, lgs.eff_series). "
                     "weight_matrix_norm: family Frobenius totals from hidden_series. update_tangent_norm, "
                     "radial_update and gradient_alignment are not logged by the ladder recipe.")  # fmt: skip
    missing = [f"{c}/s{s}" for c, s in want() if (c, s) not in found]
    return metrics, state, missing


def check() -> None:
    """CPU check: the hlw cell's label and config against WN c = 1 (only the model's logit_mult may differ), the
    reference entries' presence, and the aggregation on synthetic rows."""
    import dataclasses

    from experiments.belay_loop import hlw_law
    from experiments.belay_loop.speedrun_arm import build_config, ladder_label
    from experiments.grug.fast_track import belay_s7

    steps = belay_s7.RUNGS[RUNG][1]
    checks: dict = {}
    labh, exh = ladder_label("nonsi-tld-hlw-d768", 1.0, 0.1, 0.05, steps, r0_mult=R0)
    lab1, ex1 = ladder_label("nonsi-tld", 1.0, 0.1, 0.05, steps, r0_mult=R0)
    log(f"labels: hlw {labh} wnc1 {lab1}; extras hlw {exh}")
    checks["label_hlw"] = labh == LABELS["hlw"]
    checks["label_wnc1"] = lab1 == LABELS["wnc1"]
    checks["training_c_d768"] = hlw_law.training_c("d768") == C_D768
    h, _ = build_config("nonsi-tld-hlw-d768", 3, steps, "checkd7h-hlw", "/tmp/checkd7h/hlw", RUNG, exh)
    w, _ = build_config("nonsi-tld", 3, steps, "checkd7h-wnc1", "/tmp/checkd7h/wnc1", RUNG, ex1)
    checks["logit_mult_is_c"] = h.model.logit_mult == C_D768 and w.model.logit_mult == 1.0
    checks["model_is_wnc1_but_logit_mult"] = dataclasses.replace(h.model, logit_mult=1.0) == w.model
    checks["optimizer_equal"] = h.optimizer == w.optimizer
    checks["steps"] = h.trainer.trainer.num_train_steps == steps == 30389
    # The paired references must already be in their indexes (the read would otherwise wait on nothing).
    refs = {(c, s): entry(c, s) for c in ("c283", "wnc1", "lgt", "c1") for s in CELL_SEEDS[c]}
    present = {k: bool(e and e.get("paloma_macro_loss")) for k, e in refs.items()}
    log(f"reference entries present: {sum(present.values())} of {len(present)}; missing "
        f"{[f'{c}/s{s}' for (c, s), ok in present.items() if not ok]}")  # fmt: skip
    checks["references_c283_present"] = all(present[("c283", s)] for s in CELL_SEEDS["c283"])
    checks["references_all_present"] = all(present.values())
    ref_losses = {f"{c}/s{s}": e["paloma_macro_loss"] for (c, s), e in refs.items() if e and e.get("paloma_macro_loss")}
    # Synthetic rows: hlw 0.003 below c283 on every seed.
    fake = {}
    for c, base in (("hlw", 2.590), ("c283", 2.593), ("wnc1", 2.595), ("lgt", 2.591), ("c1", 2.598)):
        for s in CELL_SEEDS[c]:
            fake[(c, s)] = {"paloma_macro_loss": base + 0.0001 * s, "hardware": "H100", "last_step": steps,
                            "logit_mult": C_D768 if c == "hlw" else 1.0,
                            "lgs_series": {"lgs/head_norm": {"0": 60.0, str(steps): 63.0},
                                           "lgs/final_norm_gain": {"0": 27.7, str(steps): 100.0}},
                            "hidden_series": {"paths": {"hidden/norm/attn": [[0, 1.0], [steps, 3.0]]}}}  # fmt: skip
    m, _, missing = summarize(fake)
    checks["agg_hlw_minus_c283"] = abs(m["hlw_minus_c283"] + 0.003) < 1e-9 and m["hlw_minus_c283_paired_wins"] == 4
    checks["agg_counts"] = m["d7h_hlw_lead_counts"] == 1.0 and not missing and m["hlw_logit_mult_ok"] == 1.0
    checks["agg_logit_scale"] = abs(m["dlog_effective_logit_scale_hlw_minus_c283_u1"] - math.log(C_D768)) < 1e-9
    ok = all(checks.values())
    log(f"checks: {checks}")
    result = {"metrics": {"d7h_check_ok": float(ok), **{f"check_{k}": float(v) for k, v in checks.items()}},
              "state": {"reference_losses": ref_losses, "hlw_extras": list(exh)}, "cost": 0.0, "tracking_url": ""}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    if not ok:
        sys.exit(4)


def main() -> None:
    if os.environ.get("D7H_CHECK") == "1":
        check()
        return
    found = wait_for_entries()
    metrics, state, missing = summarize(found)
    urls = [u for u in state["tracking_url"].values() if u]
    primary_complete = all((c, s) in found for c in ("hlw", "c283") for s in PRIMARY)
    metrics["read_complete"] = float(primary_complete)
    metrics["all_cells_complete"] = float(not missing)
    hlw_urls = [state["tracking_url"].get(f"hlw/s{s}") for s in PRIMARY]
    result = {"metrics": metrics, "state": state, "cost": 0.0, "missing": missing,
              "tracking_url": next((u for u in hlw_urls if u), urls[0] if urls else "")}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    print(json.dumps(metrics, indent=1, sort_keys=True))
    if metrics.get("hlw_minus_c283_paired_n"):
        log(f"d7h: hlw - C-x2.83 {metrics['hlw_minus_c283_paired_mean']:+.5f} "
            f"(wins {metrics['hlw_minus_c283_paired_wins']} of {metrics['hlw_minus_c283_paired_n']})")  # fmt: skip
    if not primary_complete:
        log(f"incomplete: missing {missing}")
        sys.exit(3)


if __name__ == "__main__":
    main()
