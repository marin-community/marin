"""subset.py RUN: the bundle subset readout at the speedrun (lead DECISIONS 2026-12-07 10:10, 24 configs from 10:24).

Four factors: S = Sparrow (up_g), C = column pre-norm (out), P = Polar Express, N = NorMuon 0.95, each added to default v1
(H100, s408, 3030 steps, same seed). For each of the 16 subsets it prints final Paloma, the delta vs "none" (default v1),
the step-time ratio vs none (equal-time judgement uses the ratio; delta is NOT adjusted by it), and the fit of
4 main effects + 6 pairwise interactions (calc.subset_fit) with each cell's residual and the residual sd (5 dof when all
16 cells are in). Draws figures/subset-speedrun.png (sorted deltas + the main/pair coefficient grid).

OKLS half (DECISIONS 10:24): O = OKLS (r14358's kernel) replacing the Muon direction; P does not exist under OKLS, so its
cells are O + subsets of {S, C, N} (8). It is fitted on its own (intercept = OKLS alone vs default v1, mains + pairs of
S/C/N under OKLS), and the OKLS on/off contrast delta(O + k) - delta(k) is printed for every k both halves have.
Every cell prints its step-time ratio and a star when it is above 1.01 (not equal-time safe; ">5% slower" also shown).
The pick (calc.equal_time_pick, lead 10:40): the move rule (ON >= 0.003, OFF any gain, lowest of the qualifying) from
default v1 on equal-steps deltas gives X. A starred X is judged by its one equal-time speedrun (EQUAL_TIME, e.g. O =
r14365), and the move-rule pick over the equal-time-safe cells wins if it beats that value under the move rule.

Hardware (lead DECISIONS 12:25): Muon cells may run on TPU v4. Each cell's delta and step ratio are taken against the
"none" run on its own hardware (TPU: r13998; H100: r14007). The Muon-half fit (calc.subset_fit_hw) has a hardware
intercept (TPU - H100), anchored by the configs run on both pools (TPU_ANCHORS: none r13998, S r13999); it is printed
with its se beside the two direct anchor differences. The OKLS half stays on H100.

Usage (tiger6): /scr/kaiyue/byte-belay-env/bin/python -I subset.py [SC=r14400 OSCN=r14402 ...] [--json] [--no-figure]
Cells not given on the command line come from REUSED; a cell whose run is not done is listed and left out of the fit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import wbread  # noqa: E402
from calc import EQUAL_TIME_SAFE, device_class, equal_time_pick, on_off_contrast, subset_fit, subset_fit_hw  # noqa: E402

FACTORS = "SCPN"          # Muon half
OKLS_FACTORS = "SCN"      # OKLS half (no Polar Express under OKLS)
ORDER = "O" + FACTORS     # key order: O first
NAMES = {"O": "OKLS", "S": "Sparrow", "C": "column pre-norm", "P": "Polar Express", "N": "NorMuon"}
SHORT = {"O": "OKLS", "S": "Sparrow", "C": "pre-norm", "P": "PE", "N": "NorMuon"}  # figure labels
REUSED = {"": "r14007", "S": "r14008", "C": "r14016", "P": "r14018", "N": "r14039", "SCPN": "r14300", "O": "r14358"}
# the same configs on TPU v4 (same seed, steps and batches): the hardware-intercept anchors (lead 12:25)
TPU_ANCHORS = {"": "r13998", "S": "r13999"}
SLOW = 1.05               # display: ">5% slower"
# the one equal-time speedrun of a config whose step ratio is > 1.01 (lead 10:40): cell -> run id
EQUAL_TIME = {"O": "r14365"}  # OKLS stable at 2864 steps (roots/2 kernel, x1.058 settings)


def canon(key: str) -> str:
    key = "" if key.lower() in ("none", "-", "") else key.upper()
    assert set(key) <= set(ORDER) and len(set(key)) == len(key), f"bad subset {key!r}"
    assert not ("O" in key and "P" in key), f"{key!r}: Polar Express does not exist under OKLS"
    return "".join(f for f in ORDER if f in key)


def sort_key(key: str):
    return ("O" in key, len(key), [ORDER.index(c) for c in key])


def label(key: str) -> str:
    return "none (default v1)" if not key else " + ".join(SHORT[f] for f in key)


def flag(ratio) -> str:
    """'*' = not equal-time safe (ratio > 1.01: its equal-steps delta flatters it at equal time); '>5% slower' shown too."""
    if ratio is None or ratio <= EQUAL_TIME_SAFE:
        return ""
    return "* >5% slower" if ratio > SLOW else "*"


def read(cells: dict, anchors: dict = TPU_ANCHORS) -> list[dict]:
    """One row per cell (the run given or reused) plus one per TPU anchor (anchor=True: fit only, not a table cell)."""
    L = wbread.ledger()
    out = []
    for key, rid, anchor in [(k, v, False) for k, v in cells.items()] + [(k, v, True) for k, v in anchors.items()]:
        e = L.get(rid) or {}
        m = e.get("metrics") or {}
        out.append({"cell": key, "rid": rid, "status": e.get("status"), "device": e.get("device"),
                    "tpu": device_class(e.get("device")) == "tpu", "anchor": anchor,
                    "paloma": m.get("paloma_macro_loss") if e.get("status") == "done" else None,
                    "step_time_s": m.get("step_time_s")})
    for r in out:
        rid = EQUAL_TIME.get(r["cell"])
        if rid:
            e = L.get(rid) or {}
            m = e.get("metrics") or {}
            r["equal_time"] = {"rid": rid, "status": e.get("status"), "steps": m.get("steps"),
                               "paloma": m.get("paloma_macro_loss") if e.get("status") == "done" else None}
    return out


def hw_name(tpu: bool) -> str:
    return "TPU" if tpu else "H100"


def table(rows: list[dict]) -> dict:
    """Deltas and step ratios vs the none run on each row's own hardware; the Muon-half fit with a hardware intercept
    on Paloma minus the H100 none run (anchors included); the OKLS half fit (H100 only) as before."""
    base = {t: next((r for r in rows if r["cell"] == "" and r["tpu"] == t and r["paloma"] is not None), None)
            for t in (False, True)}
    if base[False] is None:
        return {"rows": rows, "error": "the none cell (default v1, H100) has no final Paloma"}
    for r in rows:
        b = base[r["tpu"]]
        r["delta"] = r["paloma"] - b["paloma"] if r["paloma"] is not None and b else None
        r["step_ratio"] = (r["step_time_s"] / b["step_time_s"] if b and r["step_time_s"] and b["step_time_s"] else None)
        r["flag"] = flag(r["step_ratio"])
    cells = [r for r in rows if not r["anchor"] and r["delta"] is not None]
    have = {r["cell"]: r["delta"] for r in cells}
    ratios = {r["cell"]: r["step_ratio"] for r in cells}
    eq = {}
    for r in rows:
        er = r.get("equal_time")
        if er and er["paloma"] is not None and base[r["tpu"]]:
            eq[r["cell"]] = er["delta"] = er["paloma"] - base[r["tpu"]]["paloma"]
    p0 = base[False]["paloma"]
    obs = [(r["cell"], r["tpu"], r["paloma"] - p0) for r in rows if "O" not in r["cell"] and r["paloma"] is not None]
    fit = subset_fit_hw(obs, FACTORS)
    okls = {k.replace("O", ""): v for k, v in have.items() if "O" in k}
    fit_o = subset_fit(okls, OKLS_FACTORS) if okls else None
    for r in rows:
        if "O" in r["cell"]:
            k = r["cell"].replace("O", "")
            r["fitted"] = fit_o["fitted"].get(k) if fit_o else None
            r["residual"] = fit_o["residual"].get(k) if fit_o else None
        else:
            # on the row's delta scale: the fit is vs the H100 none run, the delta vs its own hardware's none run
            f = fit["fitted"].get((r["cell"], r["tpu"]))
            r["fitted"] = None if f is None or r["delta"] is None else f - (r["paloma"] - p0 - r["delta"])
            r["residual"] = fit["residual"].get((r["cell"], r["tpu"]))
    # direct anchor differences TPU - H100 for each config on both pools
    pal = {(r["cell"], r["tpu"]): r for r in rows if r["paloma"] is not None and "O" not in r["cell"]}
    direct = {k: pal[(k, True)]["paloma"] - pal[(k, False)]["paloma"]
              for k in sorted({k for k, t in pal}, key=sort_key) if (k, True) in pal and (k, False) in pal}
    fit = dict(fit, fitted={f"{k}/{hw_name(t)}": v for (k, t), v in fit["fitted"].items()},
               residual={f"{k}/{hw_name(t)}": v for (k, t), v in fit["residual"].items()}, direct=direct,
               direct_rids={k: (pal[(k, True)]["rid"], pal[(k, False)]["rid"]) for k in direct})
    okls_tpu = sorted(r["rid"] for r in cells if "O" in r["cell"] and r["tpu"])
    return {"rows": rows, "fit": fit, "fit_okls": fit_o, "okls_on_tpu": okls_tpu,
            "tpu_cells": sorted(r["cell"] or "none" for r in cells if r["tpu"]),
            "contrast": on_off_contrast(have, "O", OKLS_FACTORS), "pick": equal_time_pick(have, ratios, eq)}


def show(o: dict) -> str:
    L = ["bundle subset readout, speedrun (Paloma delta vs none = default v1 on the same hardware; equal steps, same seed)"]
    if o.get("error"):
        return "\n".join(L + ["  ERROR: " + o["error"]])
    if o.get("okls_on_tpu"):
        L.append(f"  WARNING: OKLS cells on TPU {o['okls_on_tpu']}: the OKLS half fit has no hardware term")
    fmt = lambda x, nd=4, sg=True: "—" if x is None else (f"{x:+.{nd}f}" if sg else f"{x:.{nd}f}")  # noqa: E731
    L.append(f"  {'cell':5s} {'hw':4s} {'run':7s} {'status':8s} {'Paloma':>7s} {'delta':>8s} {'step x':>7s} "
             f"{'fitted':>8s} {'resid':>8s}  equal time")
    for r in sorted(o["rows"], key=lambda r: (r["anchor"], sort_key(r["cell"]))):
        L.append(f"  {r['cell'] or 'none':5s} {hw_name(r['tpu']):4s} {r['rid']:7s} {str(r['status']):8s} "
                 f"{fmt(r['paloma'], sg=False):>7s} "
                 f"{fmt(r['delta']):>8s} {fmt(r.get('step_ratio'), 3, False):>7s} {fmt(r.get('fitted')):>8s} "
                 f"{fmt(r.get('residual')):>8s}  {r.get('flag', '')}" + ("  (anchor: fit only)" if r["anchor"] else "")
                 + (f"  equal-time run {r['equal_time']['rid']} ({r['equal_time']['steps']} steps): "
                    f"{fmt(r['equal_time'].get('delta'))}" if r.get("equal_time") else ""))

    def fit_lines(f, factors, title, main_txt):
        if f is None:
            return [f"  {title}: no cells yet"]
        sd = "—" if f["residual_sd"] is None else f"{f['residual_sd']:.4f}"
        c = f["coef"]
        unit = "runs (cell × hardware)" if "hardware" in f["coef"] else "cells"
        out = [f"  {title}: {f['n_cells']} {unit}, rank {f['rank']}, {f['dof']} residual dof, residual sd {sd}"]
        if "O" in title:
            out.append(f"    OKLS alone vs default v1 (intercept): {fmt(c['intercept'])}")
        if "hardware" in c:
            se = "" if f.get("hardware_se") is None else f" ± {f['hardware_se']:.4f}"
            out.append(f"    hardware offset TPU − H100 (fit): {fmt(c['hardware'])}{se}; direct: " +
                       ", ".join(f"{k or 'none'} {fmt(v)} ({f['direct_rids'][k][0]} − {f['direct_rids'][k][1]})"
                                 for k, v in f["direct"].items()))
        out.append(f"    main effects ({main_txt}): " + ", ".join(f"{k} {fmt(c[k])}" for k in factors))
        out.append("    pairwise interactions (extra from both beyond the two mains): " +
                   ", ".join(f"{a}{b} {fmt(c[a + b])}" for i, a in enumerate(factors) for b in factors[i + 1:]))
        return out

    L += fit_lines(o["fit"], FACTORS, "Muon half fit (with a TPU − H100 intercept)", "adding one part to default v1")
    L += fit_lines(o.get("fit_okls"), OKLS_FACTORS, "OKLS half fit (O + subsets of S/C/N)", "adding one part to OKLS")
    if o.get("contrast"):
        L.append("  OKLS on/off contrast, delta(O + k) - delta(k): " +
                 ", ".join(f"{k or 'none'} {fmt(v)}" for k, v in sorted(o["contrast"].items(), key=lambda kv: sort_key(kv[0]))))
    pk = o["pick"]
    L.append("  move rule from default v1 (ON >= 0.003, OFF any gain, lowest of the qualifying; equal-steps deltas): " +
             " -> ".join(k or "none" for k in pk["path"]))
    if pk.get("safe_path"):
        L.append("  same over the equal-time-safe cells (ratio <= 1.01): " + " -> ".join(k or "none" for k in pk["safe_path"]))
    L.append(f"  PICK: {pk['winner'] or 'none'}  ({pk['why']})")
    L.append("  (— = not identified by the cells in so far; * = step ratio > 1.01, not equal-time safe)")
    if o.get("tpu_cells"):
        L.append(f"  caveat: cells {', '.join(o['tpu_cells'])} ran on TPU v4 and are compared with TPU default v1 "
                 "(r13998); the speedrun TPU − H100 Paloma offset is ~ −0.005 (the fit line above gives it with se).")
    return "\n".join(L)


def figure(o: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rows = sorted([r for r in o["rows"] if r.get("delta") is not None and not r["anchor"]], key=lambda r: r["delta"])
    fig = plt.figure(figsize=(14, 7.2))
    a1 = fig.add_axes([0.20, 0.17, 0.40, 0.72])
    y = np.arange(len(rows))
    a1.barh(y, [r["delta"] for r in rows], color=["#FF7F0E" if "O" in r["cell"] else "#1F77B4" for r in rows],
            height=0.7)
    a1.axvline(0, color="black", lw=1)
    a1.axvline(-0.003, color="#5F6368", lw=1, ls="--")
    a1.set_yticks(y, [label(r["cell"]) + (" (TPU)" if r["tpu"] else "") for r in rows], fontsize=9)
    a1.invert_yaxis()
    lo = min(r["delta"] for r in rows)
    for yi, r in zip(y, rows):
        if r.get("step_ratio"):
            et = r.get("equal_time") or {}
            a1.text(max(r["delta"], 0) + 0.0004, yi, f"step ×{r['step_ratio']:.3f}" + (" *" if r["flag"] else "")
                    + (f"; equal time {et['delta']:+.4f}" if et.get("delta") is not None else ""),
                    va="center", fontsize=8, color="#3C4043")
            if et.get("delta") is not None:
                a1.plot([et["delta"]], [yi], marker="D", color="black", ms=6, zorder=3)
    a1.set_xlim(min(lo * 1.15, -0.004), 0.011)
    a1.set_xlabel("final Paloma − default v1 on the same hardware (below 0 = better); dashed = −0.003")
    a1.grid(axis="x", alpha=0.4, ls="--")
    hw = "H100 and TPU v4" if o.get("tpu_cells") else "H100"
    a1.set_title(f"Speedrun subsets, {hw}, equal steps\n(blue: Muon + parts; orange: OKLS + parts)", loc="left",
                 fontweight="bold", fontsize=11.5)

    def grid(ax, fit, factors, title):
        n = len(factors)
        M = np.full((n, n), np.nan)
        if fit is not None:
            c = fit["coef"]
            for i, a in enumerate(factors):
                M[i, i] = c[a] if c[a] is not None else np.nan
                for j in range(i + 1, n):
                    v = c[a + factors[j]]
                    M[i, j] = v if v is not None else np.nan
        vmax = max(0.004, np.nanmax(np.abs(M)) if np.isfinite(M).any() else 0.004)
        ax.imshow(np.ma.masked_invalid(M), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        for i in range(n):
            for j in range(i, n):
                v = M[i, j]
                dark = np.isfinite(v) and abs(v) > 0.6 * vmax
                ax.text(j, i, "—" if not np.isfinite(v) else f"{v:+.4f}", ha="center", va="center", fontsize=8.5,
                        color="white" if dark else "black")
        ax.set_xticks(range(n), [SHORT[f] for f in factors], rotation=30, ha="right", fontsize=8.5)
        ax.set_yticks(range(n), [SHORT[f] for f in factors], fontsize=8.5)
        sd = None if fit is None else fit["residual_sd"]
        sub = ("no cells yet" if fit is None else f"{fit['n_cells']} {'runs' if 'hardware' in fit['coef'] else 'cells'}, "
               f"{fit['dof']} dof, residual sd "
               + ("—" if sd is None else f"{sd:.4f}"))
        ax.set_title(f"{title}\n{sub}", fontsize=9.5, fontweight="bold")

    f = o["fit"]
    hwt = "" if f["coef"].get("hardware") is None else (
        f"\nTPU − H100 offset {f['coef']['hardware']:+.4f}" + ("" if f["hardware_se"] is None else f" ± {f['hardware_se']:.4f}"))
    grid(fig.add_axes([0.73, 0.55, 0.22, 0.30]), f, FACTORS, "Muon half: mains (diagonal), pairs" + hwt)
    of = o.get("fit_okls")
    t2 = "OKLS half: mains, pairs" + ("" if of is None or of["coef"]["intercept"] is None
                                      else f" (OKLS alone {of['coef']['intercept']:+.4f})")
    grid(fig.add_axes([0.76, 0.14, 0.16, 0.25]), of, OKLS_FACTORS, t2)
    fig.text(0.01, 0.045, "Sparrow = Sparrow up_g; pre-norm = column pre-norm (out); PE = Polar Express; NorMuon = NorMuon 0.95; OKLS = r14358's kernel in place of Muon. — = not identified yet.",
             fontsize=8.5, color="#5F6368")
    fig.text(0.01, 0.02, "Each part added to default v1 (s408, 3030 steps, same seed). Step-time ratio beside each bar; * = ratio > 1.01 "
             "(not equal-time safe); black diamond = that config's own equal-time speedrun. TPU cells vs TPU default v1.",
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
