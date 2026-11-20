# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Planner q0167 (infra j7834): on GB200, does the off-GPU (XLA) batched Newton-Schulz give the same orthogonalized
update as the QuACK (CUTLASS) one, to within bf16 rounding, before any TPU wave relies on it?

Only the 4D expert banks go through ``_newtonschulz_batched_syrk`` (the 2D/3D stacks already use plain XLA einsums), so
that is the path compared. Per cell (d512 speedrun, seed 0, the TPU smokes' commands: MuonC + tl-d lambda 0.4 aux 0.05,
and nonsi + tl-d r0 x2.83), three short runs of the same config, same seed and the same batches, ``--stop-after`` steps:

  compare  trains on QuACK's update and, from the same input at every step, also forms the XLA-path update and an
           all-f32 (HIGHEST precision) update of the same quintic iteration; logs per-slice relative Frobenius
           differences |a - b|_F / |b|_F (slice = one expert matrix of one layer).
  xla      trains on the XLA path (``GRUG_NS_GRAM=xla``).
  auto     QuACK again: the run-to-run noise floor of the train loss.

Pass rules (stated before the run): (1) the XLA path is no farther from the f32 iteration than QuACK is (median over
slices and steps of xla_vs_f32 / quack_vs_f32 <= 1.25 and the max of xla_vs_f32 <= 1.5 x the max of quack_vs_f32),
and (2) the train loss after ``--stop-after - 1`` updates differs from QuACK's by at most max(0.01, 3 x the QuACK
repeat's difference).

    python -m experiments.belay_loop.ns_path_check                (GPU host)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

from experiments.belay_loop import speedrun_arm as sa

CELLS = {
    "muonc-tld-w0.4": dict(variant="muonc-tld", lr_mult=1.0, matrix_wd=0.4, aux_wd=0.05, r0_mult=1.0),
    "nonsi-tld-i2.83": dict(variant="nonsi-tld", lr_mult=1.0, matrix_wd=0.1, aux_wd=0.05, r0_mult=2.8284271247461903),
}
MODES = ("compare", "xla", "auto")
MEDIAN_RATIO_MAX, MAX_RATIO_MAX = 1.25, 1.5
LOSS_ABS_MAX = 0.01


def log(msg: str) -> None:
    print(f"[ns_path_check {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def summarize_compare(path, steps: int) -> dict:
    rows = [json.loads(line) for line in open(path)]
    if not rows:
        raise RuntimeError(f"{path}: no NS compare rows were logged (is the expert bank on the QuACK path?)")
    per_call = len(rows) // steps if len(rows) % steps == 0 else None
    flat = {k: [v for r in rows for v in r[k]] for k in ("quack_vs_xla", "quack_vs_f32", "xla_vs_f32")}
    ratios = [x / q for x, q in zip(flat["xla_vs_f32"], flat["quack_vs_f32"], strict=True) if q > 0]
    out = {
        "rows": len(rows), "slices": len(flat["quack_vs_xla"]), "rows_per_step": per_call,
        "shapes": sorted({tuple(r["shape"]) for r in rows}),
        **{f"{k}_median": statistics.median(v) for k, v in flat.items()},
        **{f"{k}_max": max(v) for k, v in flat.items()},
        "xla_over_quack_vs_f32_median": statistics.median(ratios),
    }  # fmt: skip
    if per_call:
        out["by_step"] = [
            {k: max(v for r in rows[s * per_call:(s + 1) * per_call] for v in r[k]) for k in flat} for s in range(steps)
        ]  # fmt: skip
    out["pass_update"] = float(
        out["xla_over_quack_vs_f32_median"] <= MEDIAN_RATIO_MAX
        and out["xla_vs_f32_max"] <= MAX_RATIO_MAX * out["quack_vs_f32_max"]
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rung", default="d512")
    parser.add_argument("--num-steps", type=int, default=3030)
    parser.add_argument("--stop-after", type=int, default=11)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cells", default=",".join(CELLS))
    args = parser.parse_args()
    metrics: dict = {}
    report: dict = {"cells": {}}
    urls: dict = {}
    last = args.stop_after - 1
    for cell in args.cells.split(","):
        c = CELLS[cell]
        label, extra = sa.ladder_label(
            c["variant"], c["lr_mult"], c["matrix_wd"], c["aux_wd"], args.num_steps, r0_mult=c["r0_mult"]
        )
        losses: dict = {}
        cell_report: dict = {"label": label, "extra": list(extra)}
        for mode in MODES:
            tag = f"{args.rung}-{label}-s{args.seed}-nscheck{args.stop_after}-{mode}"
            out = sa.run_dir() / f"ns-compare-{tag}.jsonl"
            out.unlink(missing_ok=True)
            os.environ["GRUG_NS_GRAM"] = mode
            os.environ["GRUG_NS_COMPARE_OUT"] = str(out)
            summary = sa.train_child(
                c["variant"], args.seed, args.num_steps, tag, 0.0, 1.0, rung=args.rung, extra_opt=extra,
                stop_after=args.stop_after,
            )  # fmt: skip
            urls[f"{cell}/{mode}"] = summary["tracking_url"]
            losses[mode] = {int(k): v for k, v in summary["train_loss_by_step"].items()}
            cell_report[mode] = {"tracking_url": summary["tracking_url"], "step_time_s": summary.get("step_time_s"),
                                 "hardware": summary.get("hardware"), "layout": summary.get("layout"),
                                 "train_loss_by_step": summary["train_loss_by_step"]}  # fmt: skip
            if mode == "compare":
                cell_report["update"] = summarize_compare(out, args.stop_after)
                log(f"{cell}: update comparison {json.dumps({k: v for k, v in cell_report['update'].items() if k != 'by_step'})}")
        q, x, r = losses["compare"], losses["xla"], losses["auto"]
        common = sorted(set(q) & set(x) & set(r))
        if last not in common:
            raise RuntimeError(f"{cell}: step {last} missing from a run's train losses ({common})")
        d_xla = x[last] - q[last]
        d_rep = r[last] - q[last]
        cell_report["loss"] = {
            "step": last, "quack": q[last], "xla": x[last], "quack_repeat": r[last],
            "xla_minus_quack": d_xla, "repeat_minus_quack": d_rep,
            "max_abs_xla_minus_quack": max(abs(x[s] - q[s]) for s in common),
            "max_abs_repeat_minus_quack": max(abs(r[s] - q[s]) for s in common),
        }  # fmt: skip
        pass_loss = float(abs(d_xla) <= max(LOSS_ABS_MAX, 3 * abs(d_rep)))
        u = cell_report["update"]
        metrics.update({
            f"{cell}/quack_vs_xla_median": u["quack_vs_xla_median"], f"{cell}/quack_vs_xla_max": u["quack_vs_xla_max"],
            f"{cell}/quack_vs_f32_median": u["quack_vs_f32_median"], f"{cell}/quack_vs_f32_max": u["quack_vs_f32_max"],
            f"{cell}/xla_vs_f32_median": u["xla_vs_f32_median"], f"{cell}/xla_vs_f32_max": u["xla_vs_f32_max"],
            f"{cell}/xla_over_quack_vs_f32_median": u["xla_over_quack_vs_f32_median"],
            f"{cell}/train_loss_step{last}_quack": q[last], f"{cell}/train_loss_step{last}_xla": x[last],
            f"{cell}/train_loss_step{last}_xla_minus_quack": d_xla,
            f"{cell}/train_loss_step{last}_repeat_minus_quack": d_rep,
            f"{cell}/step_time_s_quack": cell_report["compare"]["step_time_s"],
            f"{cell}/step_time_s_xla": cell_report["xla"]["step_time_s"],
            f"{cell}/pass_update": u["pass_update"], f"{cell}/pass_loss": pass_loss,
        })  # fmt: skip
        report["cells"][cell] = cell_report
        log(f"{cell}: loss {json.dumps(cell_report['loss'])}, pass_update={u['pass_update']} pass_loss={pass_loss}")
    metrics["pass"] = float(all(v == 1.0 for k, v in metrics.items() if k.endswith(("/pass_update", "/pass_loss"))))
    (sa.run_dir() / "ns-path-check.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    first = next(iter(urls.values()))
    sa.write_result(metrics, {"validation_loss": None}, first, {"tracking_urls": urls, "report": "ns-path-check.json"})


if __name__ == "__main__":
    main()
