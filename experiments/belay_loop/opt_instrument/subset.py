"""subset.py RUN: the bundle subset readout at the speedrun (lead DECISIONS 2026-12-07 10:10).

Four factors: S = Sparrow (up_g), C = column pre-norm (out), P = Polar Express, N = NorMuon 0.95, each added to default v1
(H100, s408, 3030 steps, same seed). For each of the 16 subsets it prints final Paloma, the delta vs "none" (default v1),
the step-time ratio vs none (equal-time judgement uses the ratio; delta is NOT adjusted by it), and the fit of
4 main effects + 6 pairwise interactions (calc.subset_fit) with each cell's residual and the residual sd (5 dof when all
16 cells are in). Draws figures/subset-speedrun.png (sorted deltas + the main/pair coefficient grid).

Usage (tiger6): /scr/kaiyue/byte-belay-env/bin/python -I subset.py [SC=r14400 SP=r14401 ...] [--json] [--no-figure]
Cells not given on the command line come from REUSED; a cell whose run is not done is listed and left out of the fit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import wbread  # noqa: E402
from calc import subset_fit  # noqa: E402

FACTORS = "SCPN"
NAMES = {"S": "Sparrow", "C": "column pre-norm", "P": "Polar Express", "N": "NorMuon"}
SHORT = {"S": "Sparrow", "C": "pre-norm", "P": "PE", "N": "NorMuon"}  # figure labels
REUSED = {"": "r14007", "S": "r14008", "C": "r14016", "P": "r14018", "N": "r14039", "SCPN": "r14300"}


def canon(key: str) -> str:
    key = "" if key.lower() in ("none", "-", "") else key.upper()
    assert set(key) <= set(FACTORS) and len(set(key)) == len(key), f"bad subset {key!r}"
    return "".join(f for f in FACTORS if f in key)


def label(key: str) -> str:
    return "none (default v1)" if not key else " + ".join(SHORT[f] for f in key)


def read(cells: dict) -> list[dict]:
    L = wbread.ledger()
    out = []
    for key, rid in cells.items():
        e = L.get(rid) or {}
        m = e.get("metrics") or {}
        out.append({"cell": key, "rid": rid, "status": e.get("status"), "device": e.get("device"),
                    "paloma": m.get("paloma_macro_loss") if e.get("status") == "done" else None,
                    "step_time_s": m.get("step_time_s")})
    return out


def table(rows: list[dict]) -> dict:
    base = next((r for r in rows if r["cell"] == ""), None)
    if not base or base["paloma"] is None:
        return {"rows": rows, "error": "the none cell (default v1) has no final Paloma"}
    for r in rows:
        r["delta"] = r["paloma"] - base["paloma"] if r["paloma"] is not None else None
        r["step_ratio"] = (r["step_time_s"] / base["step_time_s"]
                           if r["step_time_s"] and base["step_time_s"] else None)
    devices = {r["device"] for r in rows if r["delta"] is not None}
    fit = subset_fit({r["cell"]: r["delta"] for r in rows if r["delta"] is not None}, FACTORS)
    for r in rows:
        r["fitted"], r["residual"] = fit["fitted"].get(r["cell"]), fit["residual"].get(r["cell"])
    return {"rows": rows, "fit": fit, "devices": sorted(d for d in devices if d)}


def show(o: dict) -> str:
    L = ["bundle subset readout, speedrun (Paloma delta vs none = default v1; equal steps, same seed)"]
    if o.get("error"):
        return "\n".join(L + ["  ERROR: " + o["error"]])
    if len(o["devices"]) > 1:
        L.append(f"  WARNING: cells on mixed hardware {o['devices']}: the fit has no hardware term")
    fmt = lambda x, nd=4, sg=True: "—" if x is None else (f"{x:+.{nd}f}" if sg else f"{x:.{nd}f}")  # noqa: E731
    L.append(f"  {'cell':5s} {'run':7s} {'status':8s} {'Paloma':>7s} {'delta':>8s} {'step x':>7s} {'fitted':>8s} {'resid':>8s}")
    for r in sorted(o["rows"], key=lambda r: (len(r["cell"]), [FACTORS.index(c) for c in r["cell"]])):
        L.append(f"  {r['cell'] or 'none':5s} {r['rid']:7s} {str(r['status']):8s} {fmt(r['paloma'], sg=False):>7s} "
                 f"{fmt(r['delta']):>8s} {fmt(r.get('step_ratio'), 3, False):>7s} {fmt(r.get('fitted')):>8s} "
                 f"{fmt(r.get('residual')):>8s}")
    f = o["fit"]
    L.append(f"  fit: {f['n_cells']} cells, rank {f['rank']}, {f['dof']} residual dof, residual sd "
             f"{'—' if f['residual_sd'] is None else f'{f['residual_sd']:.4f}'}")
    c = f["coef"]
    L.append("  main effects (adding one part to default v1): " +
             ", ".join(f"{k} {fmt(c[k])}" for k in FACTORS))
    L.append("  pairwise interactions (extra from both beyond the two mains): " +
             ", ".join(f"{a}{b} {fmt(c[a + b])}" for i, a in enumerate(FACTORS) for b in FACTORS[i + 1:]))
    L.append("  (— = not identified by the cells in so far)")
    return "\n".join(L)


def figure(o: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rows = sorted([r for r in o["rows"] if r.get("delta") is not None], key=lambda r: r["delta"])
    fig = plt.figure(figsize=(14, 7.2))
    a1 = fig.add_axes([0.20, 0.17, 0.43, 0.72])
    y = np.arange(len(rows))
    a1.barh(y, [r["delta"] for r in rows], color="#1F77B4", height=0.7)
    a1.axvline(0, color="black", lw=1)
    a1.axvline(-0.003, color="#5F6368", lw=1, ls="--")
    a1.set_yticks(y, [label(r["cell"]) for r in rows], fontsize=9)
    a1.invert_yaxis()
    lo = min(r["delta"] for r in rows)
    for yi, r in zip(y, rows):
        if r.get("step_ratio"):
            a1.text(max(r["delta"], 0) + 0.0004, yi, f"step ×{r['step_ratio']:.3f}", va="center", fontsize=8,
                    color="#3C4043")
    a1.set_xlim(min(lo * 1.15, -0.004), 0.008)
    a1.set_xlabel("final Paloma − default v1 (below 0 = better); dashed = −0.003")
    a1.grid(axis="x", alpha=0.4, ls="--")
    a1.set_title("Speedrun subsets of the bundle (H100, equal steps)", loc="left", fontweight="bold")

    c = o["fit"]["coef"]
    M = np.full((4, 4), np.nan)
    for i, a in enumerate(FACTORS):
        M[i, i] = c[a] if c[a] is not None else np.nan
        for j in range(i + 1, 4):
            v = c[a + FACTORS[j]]
            M[i, j] = v if v is not None else np.nan
    a2 = fig.add_axes([0.74, 0.36, 0.22, 0.46])
    vmax = max(0.004, np.nanmax(np.abs(M)) if np.isfinite(M).any() else 0.004)
    a2.imshow(np.ma.masked_invalid(M), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    for i in range(4):
        for j in range(4):
            if j < i:
                continue
            v = M[i, j]
            dark = np.isfinite(v) and abs(v) > 0.6 * vmax
            a2.text(j, i, "—" if not np.isfinite(v) else f"{v:+.4f}", ha="center", va="center", fontsize=9,
                    color="white" if dark else "black")
    a2.set_xticks(range(4), [SHORT[f] for f in FACTORS], rotation=30, ha="right", fontsize=9)
    a2.set_yticks(range(4), [SHORT[f] for f in FACTORS], fontsize=9)
    a2.set_title("Fit: main effects (diagonal),\npairwise interactions (above)", fontsize=11, fontweight="bold")
    sd = o["fit"]["residual_sd"]
    fig.text(0.70, 0.12, f"{o['fit']['n_cells']} cells, {o['fit']['dof']} residual dof, residual sd "
             + ("—" if sd is None else f"{sd:.4f}") + "\n— = not identified yet", fontsize=9, color="#3C4043")
    fig.text(0.01, 0.045, "Sparrow = Sparrow up_g; pre-norm = column pre-norm (out); PE = Polar Express; NorMuon = NorMuon 0.95.",
             fontsize=8.5, color="#5F6368")
    fig.text(0.01, 0.02, "Each part added to default v1 (s408, 3030 steps, same seed). Step-time ratio vs default v1 "
             "printed beside each bar; deltas are not adjusted for it (equal-time is judged with the ratio).",
             fontsize=8.5, color="#5F6368")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", nargs="*", help="CELL=RID, e.g. SC=r14400 (CELL letters from SCPN; 'none' for default v1)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--figure", default=os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..",
                                                    "..", "figures", "subset-speedrun.png"))
    a = ap.parse_args(argv)
    cells = {canon(k): v for k, v in REUSED.items()}
    for s in a.cells:
        k, v = s.split("=", 1)
        cells[canon(k)] = v
    o = table(read(cells))
    print(json.dumps(o, indent=1, default=float) if a.json else show(o))
    if not a.no_figure and not o.get("error"):
        figure(o, os.path.realpath(a.figure))
        print("figure:", os.path.realpath(a.figure))
    return o


if __name__ == "__main__":
    main()
