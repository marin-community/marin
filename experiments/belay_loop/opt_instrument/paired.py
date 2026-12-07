"""paired.py RUN CONTROL: Paloma delta plus the low-noise paired train-loss readout (amendment 1 item 1).

Prints, for an arm and its same-seed control:
  - final Paloma macro loss of each, and the delta (run - control);
  - mean train-loss gap (run - control) over the last 20% of training and over the anneal window
    (from matrix_anneal_start in the arm metrics; otherwise last 20% only);
  - both runs' step times and step counts.
Equal step counts pair on identical steps; different step counts (equal-time runs) are aligned on the fraction of
training, and the output says so. Unfinished runs are read over what exists and marked PARTIAL.

Usage (tiger6): /scr/kaiyue/byte-belay-env/bin/python -I $OPT/tools/paired.py r14012 r14007 [--json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import wbread  # noqa: E402
from calc import block_means, paired_gap  # noqa: E402


def read(rid: str) -> dict:
    runs = wbread.wandb_runs(rid)
    m = wbread.meta(rid, runs)
    steps, loss = wbread.series(rid, "train/loss", runs)
    m["loss_steps"], m["loss"] = steps, loss
    m["paloma_final"] = wbread.final_paloma(rid, runs)
    m["wandb"] = ["/".join(r.path) for r in runs]
    m["last_step"] = steps[-1] if steps else None
    m["filled"] = bool(wbread.spliced_ranges(rid)) and bool(wbread.finishing_every10(rid))
    return m


def paired_series(run: dict, ctl: dict) -> tuple:
    """(run steps, run loss, control steps, control loss) to pair. If either side is filled from 10-step means and the
    step counts are equal, both go to 10-step block means (calc.block_means), as the report's gap() does."""
    if (run.get("filled") or ctl.get("filled")) and run["steps"] == ctl["steps"]:
        return (*block_means(run["loss_steps"], run["loss"]), *block_means(ctl["loss_steps"], ctl["loss"]))
    return run["loss_steps"], run["loss"], ctl["loss_steps"], ctl["loss"]


def report(run: dict, ctl: dict) -> dict:
    out = {"run": run["rid"], "control": ctl["rid"]}
    for side, d in (("run", run), ("control", ctl)):
        out[side + "_paloma"] = d["paloma_final"]
        out[side + "_steps"] = d["steps"]
        out[side + "_last_logged_step"] = d["last_step"]
        out[side + "_step_time_s"] = d["step_time_s"]
        out[side + "_status"] = d["status"]
    out["paloma_delta"] = (run["paloma_final"] - ctl["paloma_final"]
                           if run["paloma_final"] is not None and ctl["paloma_final"] is not None else None)
    out["partial"] = any(d["status"] != "done" for d in (run, ctl))
    if not run["loss"] or not ctl["loss"] or not run["steps"] or not ctl["steps"]:
        out["error"] = "missing train/loss history or step count"
        return out
    # anneal window: the control's anneal start fraction (equal-time runs compress the schedule, so the run's should
    # match); both are reported
    fa_c = ctl["anneal_start"] / ctl["steps"] if ctl.get("anneal_start") else None
    fa_r = run["anneal_start"] / run["steps"] if run.get("anneal_start") else None
    out["anneal_fraction_control"], out["anneal_fraction_run"] = fa_c, fa_r
    rs, rl, cs, cl = paired_series(run, ctl)
    out["last20"] = paired_gap(rs, rl, run["steps"], cs, cl, ctl["steps"], 0.8)
    fa = fa_c if fa_c is not None else fa_r
    out["anneal"] = (paired_gap(rs, rl, run["steps"], cs, cl, ctl["steps"], fa) if fa is not None else None)
    if out["partial"]:
        # so-far readout: the last 20% of the common fraction range already logged by both
        f_hi = min(run["last_step"] / run["steps"], ctl["last_step"] / ctl["steps"])
        out["so_far_frac"] = f_hi
        out["so_far_last20"] = paired_gap(rs, rl, run["steps"], cs, cl, ctl["steps"], 0.8 * f_hi, f_hi)
    out["step_time_ratio"] = (run["step_time_s"] / ctl["step_time_s"]
                              if run["step_time_s"] and ctl["step_time_s"] else None)
    return out


def fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def show(o: dict) -> str:
    L = [f"paired readout: {o['run']} (run) vs {o['control']} (control)" + ("   [PARTIAL: a run is not done]" if o.get("partial") else "")]
    pd = o["paloma_delta"]
    L.append(f"  Paloma macro: run {fmt(o['run_paloma'])}  control {fmt(o['control_paloma'])}  "
             f"delta {'—' if pd is None else f'{pd:+.4f}'}")
    for side in ("run", "control"):
        st = o[side + "_step_time_s"]
        L.append(f"  {side:7s}: steps {o[side + '_steps']}  last logged {o[side + '_last_logged_step']}  "
                 f"step_time_s {'—' if st is None else f'{st:.4f}'}  status {o[side + '_status']}")
    if o.get("step_time_ratio"):
        L.append(f"  step time ratio run/control {o['step_time_ratio']:.4f}")
    if o.get("error"):
        L.append("  ERROR: " + o["error"])
        return "\n".join(L)
    align = o["last20"]["align"]
    L.append("  alignment: " + ("identical steps (equal step counts)" if align == "step"
                                else "FRACTION OF TRAINING (step counts differ; run interpolated onto control's fractions)"))

    def g(name, r):
        if r is None:
            return f"  {name}: — (no matrix_anneal_start in arm metrics)"
        if r["gap"] is None:
            return f"  {name}: — (no overlapping points)"
        why = ("different steps are paired" if r["align"] == "fraction" else
               "the pairs don't share batches (per-point sd > 0.02: different hardware, or a side filled from 10-step means)")
        se = (f"\n      {why}: batch-noise standard error of this gap ±{r['se']:.4f} (on top of the ±0.003 run-to-run "
              f"noise; lean on Paloma)") if r.get("se") is not None else ""
        return (f"  {name}: mean train-loss gap {r['gap']:+.4f}  (n={r['n']} paired points, "
                f"fractions {r['span'][0]:.3f}-{r['span'][1]:.3f}, sd of per-point diffs {r['sd']:.4f}){se}")

    L.append(g("last 20%", o["last20"]))
    fa = o.get("anneal_fraction_control") or o.get("anneal_fraction_run")
    L.append(g(f"anneal (from fraction {fa:.4f})" if fa else "anneal", o["anneal"]))
    if fa and o.get("anneal_fraction_run") and o.get("anneal_fraction_control") and \
            abs(o["anneal_fraction_run"] - o["anneal_fraction_control"]) > 0.005:
        L.append(f"  note: anneal starts differ: run {o['anneal_fraction_run']:.4f}, control {o['anneal_fraction_control']:.4f}; "
                 "window uses the control's")
    if o.get("partial") and o.get("so_far_last20") and o["so_far_last20"]["gap"] is not None:
        L.append(f"  so far (both logged to fraction {o['so_far_frac']:.3f}): gap over the last 20% of that "
                 f"{o['so_far_last20']['gap']:+.4f} (n={o['so_far_last20']['n']}"
                 + (f", batch-noise se ±{o['so_far_last20']['se']:.4f}: pairs don't share batches"
                    if o["so_far_last20"].get("se") is not None else "") + ")")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("control")
    ap.add_argument("--json", action="store_true", help="print the result dict as JSON")
    a = ap.parse_args(argv)
    o = report(read(a.run), read(a.control))
    print(json.dumps(o, indent=1) if a.json else show(o))
    return o


if __name__ == "__main__":
    main()
