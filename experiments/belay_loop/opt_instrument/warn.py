"""warn.py RUN: the scale early-warning (amendment 1 item 3). Reports counts and largest events; it is not a gate.

From W&B history it computes:
  1. flagged loss jumps: the 10-step-mean train loss more than 0.02 above its trailing 300-step median AND the grad
     norm (grad/norm/total) more than 10x its trailing 300-step median. Loss-only and grad-only exceedances are listed
     too, so the thresholds can be read against the data.
  2. grad norm relative to a reference run (X0281 at the same rung by default; --ref RID) at the same training fraction.
  3. per-family radius growth: d log|W| / d(training fraction) per quarter of training, for each family total
     (hidden/norm/<family>) and for the fastest-growing slice of each family (wnorm/slice/<family>/<i>). Under the
     family pin the family totals are fixed, so the slice rates carry the signal. "accelerating" = above its first
     logged size, with last-quarter rate > 1.5x the previous quarter's and > 0.2.

Usage (tiger6): /scr/kaiyue/byte-belay-env/bin/python -I $OPT/tools/warn.py r14100 [--ref r13831] [--json]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import numpy as np  # noqa: E402

import wbread  # noqa: E402
from calc import flag_jumps, growth_rates, ratio_at_fraction  # noqa: E402

# X0281 reference runs by rung (grad-norm comparison): marin-community/marin_moe holds d512-d1280, the campaign d1536.
X0281_REF = {f"d{w}": f"marin-community/marin_moe/belay-X0281d{w}-seed0" for w in (512, 768, 1024, 1280)}
X0281_REF["d1536"] = "r13831"
ACCEL_FACTOR, ACCEL_MIN = 1.5, 0.2


def rung_of(command: str, display: str = "") -> str | None:
    m = re.search(r"--rung\s+(d\d+)", command or "") or re.search(r"\b(d\d{3,4})\b", f"{command} {display}")
    return m.group(1) if m else None


def radius_report(rid: str, runs, total: int) -> dict:
    keys = []
    for r in runs[-1:]:
        keys = [k for k in r.summary.keys() if k.startswith(("hidden/norm/", "wnorm/slice/"))]
    if not keys:
        return {"available": False}
    h = wbread.sampled(rid, keys, samples=500, runs=runs)
    steps = sorted(h)
    fams: dict[str, dict] = {}
    for k in keys:
        st = [s for s in steps if k in h[s]]
        if len(st) < 4:
            continue
        f = np.array(st, float) / total
        v = np.array([h[s][k] for s in st], float)
        rates = growth_rates(f, v)
        if k.startswith("hidden/norm/"):
            fam = k[len("hidden/norm/"):]
            fams.setdefault(fam, {})["total_rates"] = rates
            fams[fam]["total_end_over_start"] = float(v[-1] / v[0]) if v[0] > 0 else None
        else:
            name = k[len("wnorm/slice/"):]
            fam, idx = name.rsplit("/", 1) if re.search(r"/\d+$", name) else (name, "-")  # 2-D leaf: one slice
            d = fams.setdefault(fam, {})
            e = float(v[-1] / v[0]) if v[0] > 0 else None
            last = rates[-1] if rates[-1] is not None else -np.inf
            if e is not None and (d.get("slice_max_end_over_start") is None or e > d["slice_max_end_over_start"]):
                d["slice_max_end_over_start"], d["slice_max_idx"] = e, idx
            if last > d.get("_slice_last_rate", -np.inf):
                d["_slice_last_rate"], d["slice_fastest_rates"], d["slice_fastest_idx"] = last, rates, idx
    for fam, d in fams.items():
        d.pop("_slice_last_rate", None)
        acc = []
        for name, size in (("total_rates", "total_end_over_start"), ("slice_fastest_rates", "slice_max_end_over_start")):
            r = d.get(name)
            if (d.get(size) or 0) <= 1.0:  # recovering from a shrink is not runaway growth
                continue
            if r and len(r) >= 2 and r[-1] is not None and r[-2] is not None:
                if r[-1] > ACCEL_MIN and r[-1] > ACCEL_FACTOR * max(r[-2], 0.0):
                    acc.append(name.replace("_rates", ""))
        d["accelerating"] = acc
    return {"available": True, "families": fams, "last_step": steps[-1] if steps else None}


def report(rid: str, ref: str | None) -> dict:
    runs = wbread.wandb_runs(rid)
    m = wbread.meta(rid, runs)
    total = m["steps"]
    out = {"rid": rid, "status": m["status"], "steps": total, "wandb": ["/".join(r.path) for r in runs]}
    disp = runs[-1].display_name if runs else ""
    out["rung"] = rung_of(m["command"], disp)
    ls, lv = wbread.series(rid, "train/loss", runs)
    gs, gv = wbread.series(rid, "grad/norm/total", runs)
    out["last_step"] = ls[-1] if ls else None
    if ls and gs:
        out["jumps"] = flag_jumps(ls, lv, gs, gv)
    else:
        out["jumps"] = None
    ref = ref or X0281_REF.get(out["rung"] or "")
    out["ref"] = ref
    if ref and gs and total:
        rruns = wbread.wandb_runs(ref)
        rm = wbread.meta(ref, rruns)
        rs, rv = wbread.series(ref, "grad/norm/total", rruns)
        if rs and rm["steps"]:
            fr = [q for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99) if q <= gs[-1] / total + 1e-9]
            out["grad_vs_ref"] = dict(zip([str(q) for q in fr], ratio_at_fraction(
                np.array(gs) / total, gv, np.array(rs) / rm["steps"], rv, fr)))
    out["radius"] = radius_report(rid, runs, total) if total else {"available": False}
    return out


def show(o: dict, top: int = 5) -> str:
    L = [f"scale early-warning: {o['rid']} (rung {o['rung']}, {o['status']}, last logged step {o['last_step']} of {o['steps']})"]
    j = o.get("jumps")
    if j is None:
        L.append("  jumps: no train/loss or grad/norm/total history")
    else:
        L.append(f"  flagged loss jumps (loss10 > median+0.02 AND grad > 10x median): {len(j['flagged'])}")
        for e in sorted(j["flagged"], key=lambda e: -e["loss_excess"])[:top]:
            L.append(f"    step {e['step']}: loss +{e['loss_excess']:.3f}, grad {e['grad']:.3g} = {e['grad_ratio']:.1f}x median "
                     f"(steps {int(e['start'])}-{int(e['end'])})")
        L.append(f"  loss-only exceedances: {len(j['loss_only'])}; grad-only exceedances: {len(j['grad_only'])}")
        for name in ("loss_only", "grad_only"):
            key = "loss_excess" if name == "loss_only" else "grad_ratio"
            for e in sorted(j[name], key=lambda e: -e[key])[:3]:
                L.append(f"    {name} step {e['step']}: loss +{e['loss_excess']:.3f}, grad {e['grad_ratio']:.1f}x median")
        if j["max_loss_excess"]:
            L.append(f"  max loss excess {j['max_loss_excess'][0]:+.3f} at step {j['max_loss_excess'][1]}; "
                     f"max grad ratio {j['max_grad_ratio'][0]:.1f}x at step {j['max_grad_ratio'][1]}")
    gr = o.get("grad_vs_ref")
    if gr:
        L.append(f"  grad norm / {o['ref']} at training fraction: " +
                 ", ".join(f"{k}: {'—' if v is None else f'{v:.2f}'}" for k, v in gr.items()))
    else:
        L.append(f"  grad norm vs reference: — (no reference run for rung {o['rung']}; pass --ref RID)")
    rad = o.get("radius") or {}
    if not rad.get("available"):
        L.append("  radius: no hidden/norm or wnorm/slice keys logged")
    else:
        fams = rad["families"]
        acc = {f: d["accelerating"] for f, d in fams.items() if d["accelerating"]}
        L.append(f"  radius growth (d log|W| / d fraction, per quarter): {len(fams)} families; accelerating: "
                 + (", ".join(f"{f} [{'+'.join(a)}]" for f, a in acc.items()) if acc else "none"))
        rows = sorted(fams.items(), key=lambda kv: -(kv[1].get("slice_max_end_over_start") or kv[1].get("total_end_over_start") or 0))
        rows = [kv for kv in rows if kv[0] in acc] + [kv for kv in rows if kv[0] not in acc][:top]
        for f, d in rows:
            tr = d.get("total_rates") or []
            sr = d.get("slice_fastest_rates") or []
            fmt = lambda r: "/".join("—" if x is None else f"{x:+.2f}" for x in r)  # noqa: E731
            L.append(f"    {f}{' [ACCEL]' if f in acc else ''}: total x{d.get('total_end_over_start') or float('nan'):.3f} rates {fmt(tr)}; "
                     f"max slice x{d.get('slice_max_end_over_start') or float('nan'):.3f} (#{d.get('slice_max_idx')}), "
                     f"fastest-slice rates {fmt(sr)}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--ref", default=None, help="grad-norm reference arm (default: X0281 at the run's rung)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    o = report(a.run, a.ref)
    print(json.dumps(o, indent=1, default=float) if a.json else show(o))
    return o


if __name__ == "__main__":
    main()
