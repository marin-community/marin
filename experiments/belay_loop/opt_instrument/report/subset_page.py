"""Report page: the bundle subset search (person, DECISIONS 2026-12-07 10:0x).

Finds every team arm that is default v1 plus some subset of the bundle's parts and nothing else, and draws:
  - the speedrun table: 16 Muon subsets of S/C/P/N and 8 OKLS subsets of S/C/N (Polar Express has no OKLS path);
  - the d512 coordinate descent: every such run at d512, oldest first (one round per seed);
  - the d768 checks.
Each bar is final Paloma minus default v1 at the same setting (H100 control); running or queued cells show progress.
Cells are recognised from the arm's command, so new runs appear without editing this file.
"""
from __future__ import annotations

import itertools
import shlex
import textwrap

import matplotlib.pyplot as plt
import numpy as np

import discover
import wb
from calc import subset_fit

BLUE, ORANGE, GRAY, GRID = "#1F77B4", "#FF7F0E", "#5F6368", "#B0B0B0"
PART = {"MUON_SPARROW": ("1", "S"), "MUON_PRE_NORM": ("out", "C"), "MUON_COEF": ("polar_express", "P"),
        "MUON_NORMUON": ("0.95", "N")}
OKLS_KNOBS = {"OKLS": "1", "OKLS_IMPL": "kernel", "OKLS_EPS": "0", "OKLS_EPS_REL": "0.03", "OKLS_WARM_RIDGE": "0",
              "OKLS_MM": "tf32", "OKLS_CANS_DELTA": "1e-4", "OKLS_REFRESH": "3"}  # the shipped kernel (r14358)
ALLOWED_FLAGS = {"--rung", "--num-steps", "--grad-accum", "--variant", "--seed", "--r0-mult"}
R0 = 2.8284271247461903
CONTROL = {"speedrun": "r14007", "d512": "r14006", "d768": "r13944"}
ORDER = "OSCPN"
SHORT = {"O": "OKLS", "S": "Sparrow", "C": "pre-norm", "P": "PE", "N": "NorMuon"}
CELLS = ([("".join(c)) for k in range(5) for c in itertools.combinations("SCPN", k)]
         + ["O" + "".join(c) for k in range(4) for c in itertools.combinations("SCN", k)])


def _same(a, b):
    try:
        return float(a) == float(b)
    except ValueError:
        return a == b


def cell_of(cmd):
    """The subset key ("" = default v1, letters from OSCPN) of a ladder command, or None if it changes anything else."""
    toks = shlex.split(cmd)
    if "bash" not in toks or "ladder" not in toks:
        return None
    env = dict(t.split("=", 1) for t in toks[1:toks.index("bash")] if "=" in t)
    env = {discover.ALIASES.get(k, k): v for k, v in env.items() if k not in discover.LOGGING}
    args = toks[toks.index("ladder") + 1:]
    flags = {a: (args[i + 1] if i + 1 < len(args) and not args[i + 1].startswith("--") else "1")
             for i, a in enumerate(args) if a.startswith("--")}
    if set(flags) - ALLOWED_FLAGS or not flags.get("--variant", "").startswith("softcap-tld-hlw"):
        return None
    if "--r0-mult" in flags and abs(float(flags["--r0-mult"]) - R0) > 1e-9:
        return None
    key = ""
    okls = {k: v for k, v in env.items() if k.startswith("OKLS")}
    if okls:
        if set(okls) != set(OKLS_KNOBS) or not all(_same(okls[k], v) for k, v in OKLS_KNOBS.items()):
            return None
        key += "O"
    for k, v in env.items():
        if k.startswith("OKLS"):
            continue
        if k in discover.DEFAULT_ENV:
            if not _same(v, discover.DEFAULT_ENV[k]):
                return None
        elif k in PART and _same(v, PART[k][0]):
            key += PART[k][1]
        else:
            return None
    if any(k not in env and k not in discover.NOOP_IF_UNSET for k in discover.DEFAULT_ENV):
        return None
    return "".join(c for c in ORDER if c in key)


def label(key):
    return "default v1" if not key else " + ".join(SHORT[c] for c in key)


def runs():
    """[{rid, cell, setting, seed, steps, device, status, paloma, step_time, frac}] for every subset arm."""
    L = wb.wbread.ledger()
    out = []
    for a in discover.arms():
        if a["ladder"] != "8 blocks" or a["status"] in ("cancelled",):
            continue
        d = L.get(a["rid"]) or {}
        key = cell_of(d.get("command", ""))
        if key is None:
            continue
        m = d.get("metrics") or {}
        rows = wb.wbread.progress_rows(a["rid"])
        frac = rows[-1].get("fraction") if rows else None
        out.append(dict(rid=a["rid"], cell=key, setting=a["setting"], seed=a["seed"], steps=a["steps"],
                        device=a["device"], status=a["status"],
                        paloma=m.get("paloma_macro_loss") if a["status"] == "done" else None,
                        step_time=m.get("step_time_s"), frac=frac))
    for setting, rid in CONTROL.items():  # the controls were launched outside the team's worktrees
        d = L.get(rid) or {}
        m = d.get("metrics") or {}
        dev = (d.get("device") or "").lower()
        out.append(dict(rid=rid, cell="", setting=setting, seed="408" if setting == "speedrun" else "8",
                        steps=discover.RUNG_STEPS[setting], device="tpu" if dev.startswith("v") else dev,
                        status=d.get("status"), paloma=m.get("paloma_macro_loss") if d.get("status") == "done" else None,
                        step_time=m.get("step_time_s"), frac=1.0))
    return out


def _control(setting):
    d = (wb.wbread.ledger().get(CONTROL[setting]) or {}).get("metrics") or {}
    return d.get("paloma_macro_loss"), d.get("step_time_s")


def _pick(cands):
    """One run per speedrun cell: finished first, then H100 (the control's hardware), then the newest."""
    return sorted(cands, key=lambda r: (r["paloma"] is None, r["device"] not in ("h100", "gpu"),
                                        -int(r["rid"][1:])))[0]


def _status_text(r):
    if r["paloma"] is not None:
        return ""
    if r["status"] == "failed":
        return "failed"
    return f"running {100 * r['frac']:.0f}%" if r["frac"] else (r["status"] or "queued")


def _bars(ax, rows, base, title, xlim=(-0.03, 0.015)):
    """Horizontal bars of Δ Paloma; unfinished rows as hollow markers with their status."""
    y = np.arange(len(rows))
    for yi, r in zip(y, rows):
        col = ORANGE if r["cell"].startswith("O") else BLUE
        if r["paloma"] is not None and base is not None:
            dlt = r["paloma"] - base
            ax.barh(yi, dlt, color=col, height=0.68, alpha=0.9 if not r.get("best") else 1.0,
                    edgecolor="black" if r.get("best") else col, linewidth=1.6 if r.get("best") else 0)
            note = f"{dlt:+.4f}" + (f"  step ×{r['ratio']:.3f}" if r.get("ratio") else "")
            ax.text(max(dlt, 0) + 0.0006, yi, note, va="center", fontsize=7.5, color="#3C4043")
        else:
            ax.barh(yi, xlim[1] - xlim[0], left=xlim[0], color="none", edgecolor=col, height=0.68, ls=":", lw=0.8)
            ax.text(xlim[0] + 0.0008, yi, _status_text(r), va="center", fontsize=7.5, color=GRAY, style="italic")
    ax.set_yticks(y, [r["name"] for r in rows], fontsize=7.8)
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=1)
    ax.axvline(-0.003, color=GRAY, lw=1, ls="--")
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.85, alpha=0.65)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")


def _xlim(rows, base):
    ds = [r["paloma"] - base for r in rows if r["paloma"] is not None and base is not None]
    lo = min(ds + [-0.006]); hi = max(ds + [0.004])
    pad = 0.15 * (hi - lo)
    return lo - pad, hi + 3.5 * pad  # room for the value labels on the right


def _fit_text(table, base):
    lines = []
    for half, factors, prefix in (("Muon", "SCPN", ""), ("OKLS", "SCN", "O")):
        vals = {r["cell"][len(prefix):]: r["paloma"] - base for r in table
                if r["paloma"] is not None and base is not None and r["cell"].startswith(prefix)
                and (prefix or not r["cell"].startswith("O"))}
        if prefix:  # OKLS half relative to OKLS alone
            if "" not in vals:
                continue
            b0 = vals[""]
            vals = {k: v - b0 for k, v in vals.items()}
        if len(vals) < 2:
            continue
        f = subset_fit(vals, factors)
        c = f["coef"]
        fmt = lambda v: "—" if v is None else f"{v:+.4f}"  # noqa: E731
        mains = ", ".join(f"{SHORT[k]} {fmt(c[k])}" for k in factors)
        pairs = ", ".join(f"{SHORT[a]}×{SHORT[b]} {fmt(c[a + b])}" for a, b in itertools.combinations(factors, 2))
        sd = "—" if f["residual_sd"] is None else f"{f['residual_sd']:.4f}"
        ref = "default v1" if not prefix else "OKLS alone"
        lines.append(f"{half} half ({f['n_cells']} cells, residual sd {sd}): adding one part to {ref}: {mains}. "
                     f"Extra from a pair beyond its two parts: {pairs}.")
    return lines or ["Fit of main effects and pairs appears once at least two cells of a half have finished."]


def page_subsets(pdf, out_png):
    allr = runs()
    fig = plt.figure(figsize=(16, 10.5))
    fig.text(0.03, 0.965, "Bundle subset search · which parts to keep (speedrun → d512 → d768)", fontsize=15,
             weight="bold")
    fig.text(0.03, 0.94, "Each bar: final Paloma − default v1 at the same setting (H100 control; below 0 = better). "
             "Blue = Muon subsets, orange = OKLS subsets; dotted = not finished. Dashed line = −0.003.",
             fontsize=9.5, color=GRAY)

    # speedrun table: one run per cell, all 24 cells listed
    base, t_base = _control("speedrun")
    sr = [r for r in allr if r["setting"] == "speedrun"]
    table = []
    for key in CELLS:
        cands = [r for r in sr if r["cell"] == key]
        r = dict(_pick(cands)) if cands else dict(rid="", cell=key, paloma=None, status="not launched", frac=None,
                                                    device="", step_time=None)
        r["name"] = label(key) + (" (TPU)" if r["device"] == "tpu" else "")
        if r.get("step_time") and t_base and r["device"] in ("h100", "gpu"):
            r["ratio"] = r["step_time"] / t_base
        table.append(r)
    done = [r for r in table if r["paloma"] is not None]
    if done:
        min(done, key=lambda r: r["paloma"])["best"] = True
    table.sort(key=lambda r: (r["paloma"] is None, r["paloma"] if r["paloma"] is not None else 0,
                              CELLS.index(r["cell"])))
    a1 = fig.add_axes([0.19, 0.20, 0.27, 0.70])
    _bars(a1, table, base, f"Speedrun: all 24 subsets ({len(done)}/24 finished)", _xlim(table, base))
    a1.set_xlabel("final Paloma − default v1 (equal steps; step-time ratio beside each bar)", fontsize=9)

    # d512 descent and d768 checks: every subset run, oldest first
    for i, (setting, pos) in enumerate((("d512", [0.705, 0.50, 0.275, 0.40]), ("d768", [0.705, 0.20, 0.275, 0.20]))):
        b, _ = _control(setting)
        rows = sorted([dict(r) for r in allr if r["setting"] == setting], key=lambda r: int(r["rid"][1:]))
        for r in rows:
            extra = [f"s{r['seed']}"]
            if r["steps"] != discover.RUNG_STEPS.get(setting):
                extra.append(f"{r['steps']} steps")
            if r["device"] == "tpu":
                extra.append("TPU")
            r["name"] = f"{label(r['cell'])} ({', '.join(extra)})"
        fin = [r for r in rows if r["paloma"] is not None]
        if fin:
            min(fin, key=lambda r: r["paloma"])["best"] = True
        ax = fig.add_axes(pos)
        what = "coordinate descent, oldest first" if setting == "d512" else "the d512 winner"
        if rows:
            _bars(ax, rows, b, f"{setting}: {what}", _xlim(rows, b))
        else:
            ax.axis("off")
            ax.set_title(f"{setting}: {what}", loc="left", fontsize=11, fontweight="bold")
            ax.text(0, 0.5, "no runs yet", fontsize=10, color=GRAY, style="italic")
        if setting == "d768" and rows:
            ax.set_xlabel("final Paloma − default v1 (equal time)", fontsize=9)

    notes = _fit_text(table, base) + [
        "Move rule (person 2026-12-07): turning a part on needs ≥0.003 better Paloma; turning a part off moves on any "
        "improvement. Outlined bar = lowest Paloma so far at that setting. Polar Express has no OKLS path, so the "
        "OKLS half is Sparrow × pre-norm × NorMuon. Runs are found from their commands: default v1 plus only these "
        "parts (OKLS = the shipped kernel settings). Speedrun picks one run per cell: finished, then H100, then newest."]
    y = 0.135
    for n in notes:
        for ln in textwrap.wrap(n, 205):
            fig.text(0.03, y, ln, fontsize=8.5, color="#3C4043")
            y -= 0.018
    pdf.savefig(fig)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
