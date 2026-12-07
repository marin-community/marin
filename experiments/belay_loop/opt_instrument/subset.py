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
from calc import EQUAL_TIME_SAFE, equal_time_pick, on_off_contrast, subset_fit  # noqa: E402

FACTORS = "SCPN"          # Muon half
OKLS_FACTORS = "SCN"      # OKLS half (no Polar Express under OKLS)
ORDER = "O" + FACTORS     # key order: O first
NAMES = {"O": "OKLS", "S": "Sparrow", "C": "column pre-norm", "P": "Polar Express", "N": "NorMuon"}
SHORT = {"O": "OKLS", "S": "Sparrow", "C": "pre-norm", "P": "PE", "N": "NorMuon"}  # figure labels
REUSED = {"": "r14007", "S": "r14008", "C": "r14016", "P": "r14018", "N": "r14039", "SCPN": "r14300", "O": "r14358"}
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


def read(cells: dict) -> list[dict]:
    L = wbread.ledger()
    out = []
    for key, rid in cells.items():
        e = L.get(rid) or {}
        m = e.get("metrics") or {}
        out.append({"cell": key, "rid": rid, "status": e.get("status"), "device": e.get("device"),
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


def table(rows: list[dict]) -> dict:
    base = next((r for r in rows if r["cell"] == ""), None)
    if not base or base["paloma"] is None:
        return {"rows": rows, "error": "the none cell (default v1) has no final Paloma"}
    for r in rows:
        r["delta"] = r["paloma"] - base["paloma"] if r["paloma"] is not None else None
        r["step_ratio"] = (r["step_time_s"] / base["step_time_s"]
                           if r["step_time_s"] and base["step_time_s"] else None)
        r["flag"] = flag(r["step_ratio"])
    devices = {r["device"] for r in rows if r["delta"] is not None}
    have = {r["cell"]: r["delta"] for r in rows if r["delta"] is not None}
    ratios = {r["cell"]: r["step_ratio"] for r in rows if r["delta"] is not None}
    eq = {}
    for r in rows:
        er = r.get("equal_time")
        if er and er["paloma"] is not None:
            eq[r["cell"]] = er["delta"] = er["paloma"] - base["paloma"]
    fit = subset_fit({k: v for k, v in have.items() if "O" not in k}, FACTORS)
    okls = {k.replace("O", ""): v for k, v in have.items() if "O" in k}
    fit_o = subset_fit(okls, OKLS_FACTORS) if okls else None
    for r in rows:
        f, k = (fit_o, r["cell"].replace("O", "")) if "O" in r["cell"] else (fit, r["cell"])
        r["fitted"] = f["fitted"].get(k) if f else None
        r["residual"] = f["residual"].get(k) if f else None
    return {"rows": rows, "fit": fit, "fit_okls": fit_o, "devices": sorted(d for d in devices if d),
            "contrast": on_off_contrast(have, "O", OKLS_FACTORS), "pick": equal_time_pick(have, ratios, eq)}


def show(o: dict) -> str:
    L = ["bundle subset readout, speedrun (Paloma delta vs none = default v1; equal steps, same seed)"]
    if o.get("error"):
        return "\n".join(L + ["  ERROR: " + o["error"]])
    if len(o["devices"]) > 1:
        L.append(f"  WARNING: cells on mixed hardware {o['devices']}: the fits have no hardware term")
    fmt = lambda x, nd=4, sg=True: "—" if x is None else (f"{x:+.{nd}f}" if sg else f"{x:.{nd}f}")  # noqa: E731
    L.append(f"  {'cell':5s} {'run':7s} {'status':8s} {'Paloma':>7s} {'delta':>8s} {'step x':>7s} {'fitted':>8s} "
             f"{'resid':>8s}  equal time")
    for r in sorted(o["rows"], key=lambda r: sort_key(r["cell"])):
        L.append(f"  {r['cell'] or 'none':5s} {r['rid']:7s} {str(r['status']):8s} {fmt(r['paloma'], sg=False):>7s} "
                 f"{fmt(r['delta']):>8s} {fmt(r.get('step_ratio'), 3, False):>7s} {fmt(r.get('fitted')):>8s} "
                 f"{fmt(r.get('residual')):>8s}  {r.get('flag', '')}"
                 + (f"  equal-time run {r['equal_time']['rid']} ({r['equal_time']['steps']} steps): "
                    f"{fmt(r['equal_time'].get('delta'))}" if r.get("equal_time") else ""))

    def fit_lines(f, factors, title, main_txt):
        if f is None:
            return [f"  {title}: no cells yet"]
        sd = "—" if f["residual_sd"] is None else f"{f['residual_sd']:.4f}"
        c = f["coef"]
        out = [f"  {title}: {f['n_cells']} cells, rank {f['rank']}, {f['dof']} residual dof, residual sd {sd}"]
        if "O" in title:
            out.append(f"    OKLS alone vs default v1 (intercept): {fmt(c['intercept'])}")
        out.append(f"    main effects ({main_txt}): " + ", ".join(f"{k} {fmt(c[k])}" for k in factors))
        out.append("    pairwise interactions (extra from both beyond the two mains): " +
                   ", ".join(f"{a}{b} {fmt(c[a + b])}" for i, a in enumerate(factors) for b in factors[i + 1:]))
        return out

    L += fit_lines(o["fit"], FACTORS, "Muon half fit", "adding one part to default v1")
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
    return "\n".join(L)


def figure(o: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rows = sorted([r for r in o["rows"] if r.get("delta") is not None], key=lambda r: r["delta"])
    fig = plt.figure(figsize=(14, 7.2))
    a1 = fig.add_axes([0.20, 0.17, 0.40, 0.72])
    y = np.arange(len(rows))
    a1.barh(y, [r["delta"] for r in rows], color=["#FF7F0E" if "O" in r["cell"] else "#1F77B4" for r in rows],
            height=0.7)
    a1.axvline(0, color="black", lw=1)
    a1.axvline(-0.003, color="#5F6368", lw=1, ls="--")
    a1.set_yticks(y, [label(r["cell"]) for r in rows], fontsize=9)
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
    a1.set_xlabel("final Paloma − default v1 (below 0 = better); dashed = −0.003")
    a1.grid(axis="x", alpha=0.4, ls="--")
    a1.set_title("Speedrun subsets, H100, equal steps\n(blue: Muon + parts; orange: OKLS + parts)", loc="left",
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
        sub = ("no cells yet" if fit is None else f"{fit['n_cells']} cells, {fit['dof']} dof, residual sd "
               + ("—" if sd is None else f"{sd:.4f}"))
        ax.set_title(f"{title}\n{sub}", fontsize=9.5, fontweight="bold")

    grid(fig.add_axes([0.73, 0.55, 0.22, 0.33]), o["fit"], FACTORS, "Muon half: mains (diagonal), pairs")
    of = o.get("fit_okls")
    t2 = "OKLS half: mains, pairs" + ("" if of is None or of["coef"]["intercept"] is None
                                      else f" (OKLS alone {of['coef']['intercept']:+.4f})")
    grid(fig.add_axes([0.76, 0.14, 0.16, 0.25]), of, OKLS_FACTORS, t2)
    fig.text(0.01, 0.045, "Sparrow = Sparrow up_g; pre-norm = column pre-norm (out); PE = Polar Express; NorMuon = NorMuon 0.95; OKLS = r14358's kernel in place of Muon. — = not identified yet.",
             fontsize=8.5, color="#5F6368")
    fig.text(0.01, 0.02, "Each part added to default v1 (s408, 3030 steps, same seed). Step-time ratio beside each bar; * = ratio > 1.01 "
             "(not equal-time safe); black diamond = that config's own equal-time speedrun.",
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
