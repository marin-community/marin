"""Report page: OKLS kernel speed against default v1 (the person's target: at most 5% step-time overhead).

Two sources, both on 8xH100 at d512:
- full training runs (measured): an OKLS run's step time over its control's (W&B step_time_s, or the median step time of
  the logged train-loss timestamps while the run is still going);
- okls_bench arms (estimated): the optimizer update alone, timed on the real d512 tree. The extra update time over the
  Muon cell, divided by default v1's full step time, estimates the step-time overhead (no overlap with forward/backward
  assumed). Each bench arm's result.json is read from the campaign's runs/<id>/.
The instrument agent adds new arm ids to KERNEL_FULL and KERNEL_BENCH as the okls agent reports them.
"""
import textwrap
import json
import re

import numpy as np
import matplotlib.pyplot as plt

import wb
import discover

BLUE, ORANGE, GRAY, GRID, LIGHT = "#1F77B4", "#FF7F0E", "#5F6368", "#B0B0B0", "#9AA0A6"
TARGET = 5.0  # percent
RUNS = wb.OPT.parent.parent / "runs"

# (OKLS full run, its same-config Muon control, plain name)
KERNEL_FULL = [
    ("r13980", "r13914", "release port, release defaults (old Adam side)"),
    ("r13985", "r13914", "release port, β2 .9 (old Adam side)"),
    ("r13982", "r13914", "release port, LR ×0.7 (old Adam side)"),
    ("r14019", "r14007", "release port on default v1"),
    ("r14085", "r14007", "OKLS kernel bf16x3 on default v1"),
    ("r14086", "r14007", "OKLS kernel bf16x3 roots/4 on default v1"),
]
# okls_bench arms, oldest first
# okls_bench arms are found in the ledger (discover.bench_arms): the latest finished one per hardware is shown case by
# case, and each queued or running one as a single "waiting" row.
SCOPES = [("okls_root", "inverse roots (CANS)", BLUE), ("okls_ema", "factor EMA", "#2CA02C"),
          ("okls_dir", "preconditioned direction", "#9467BD"), ("okls_warm", "warm start", "#8C564B"),
          ("other_okls", "other OKLS ops", "#17BECF"), ("muon_ns", "Muon Newton–Schulz", LIGHT), ("other", "other", "#DDDDDD")]


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(True, axis="x", color=GRID, linestyle="--", linewidth=0.85, alpha=0.65)
    for s in ax.spines.values():
        s.set_color("black"); s.set_linewidth(1.2)


def runtime_step(c):
    """Median seconds per step from the logged train-loss timestamps (includes per-step logging, so it reads higher
    than the trainer's own step_time_s; only ever compared with the same measure)."""
    if not c:
        return None
    rows = [(s, t) for s, t, _ in c.get("train", []) if t is not None and s >= 50]
    rates = [(t2 - t1) / (s2 - s1) for (s1, t1), (s2, t2) in zip(rows, rows[1:]) if 0 < s2 - s1 <= 50 and t2 > t1]
    return float(np.median(rates)) if len(rates) >= 20 else None


def pair_times(a, b):
    """(t_a, t_b) measured the same way: both trainer step_time_s when both runs are done, else both runtime medians."""
    if a and b and a.get("step_time_s") and b.get("step_time_s"):
        return float(a["step_time_s"]), float(b["step_time_s"])
    ta, tb = runtime_step(a), runtime_step(b)
    return (ta, tb) if ta and tb else (None, None)


def cell_name(cell):
    cell, _, ablate = cell.partition("!")
    if ablate:
        return cell_name(cell) + " without " + ablate.replace(",", ", ") + " (timing by difference)"
    if cell == "muon":
        return "Muon (default v1's update)"
    if cell == "okls":
        return "release port"
    kv = dict(x.split("=", 1) for x in cell.partition(":")[2].split(",") if "=" in x)
    name = "batched kernel" if kv.get("okls_impl") == "kernel" else "release port"
    if kv.get("okls_mm") == "bf16x3":
        name += ", bf16×3 GEMMs"
    if kv.get("okls_refresh_every"):
        name += f", roots every {kv['okls_refresh_every']} steps"
    rest = {k: v for k, v in kv.items() if k not in ("okls_impl", "okls_mm", "okls_refresh_every")}
    return name + "".join(f", {k}={v}" for k, v in rest.items())


def bench(rid):
    """(state, cells) for an okls_bench arm; cells = [(cell, result dict)], requested-but-missing cells as None."""
    d = RUNS / rid
    spec = json.loads((d / "spec.json").read_text()) if (d / "spec.json").exists() else {}
    m = re.search(r"--cells\s+(['\"]?)(\S+)\1", spec.get("command", ""))
    if m:
        raw = m.group(2)
        sep = "+" if "+" in raw else (";" if ";" in raw else ",")
        asked = [x for x in raw.split(sep) if x]
    else:
        asked = []
    if not (d / "result.json").exists():
        return ("queued" if not (d / "attempts").exists() else "running"), [(c, None) for c in asked]
    got = {r["cell"]: r for r in json.loads((d / "result.json").read_text()).get("results", [])}
    cells = [(c, got.get(c)) for c in asked] + [(c, r) for c, r in got.items() if c not in asked]
    return "done", cells


def page_kernel(pdf, out_png, default_rid="r14007", fallback_rid="r13914", controls=()):
    d, f = wb.run(default_rid), wb.run(fallback_rid)
    if d and d.get("step_time_s"):
        t_ref, ref_note = float(d["step_time_s"]), ""
    else:  # default v1 still running: the old-Adam-side Muon step time, scaled by the two runs' runtime ratio
        ra, rb = runtime_step(d), runtime_step(f)
        t_ref = float(f["step_time_s"]) * (ra / rb) if f and f.get("step_time_s") and ra and rb else None
        ref_note = ", estimated while it runs"
    rows = []  # (group, label, overhead %, detail, status)
    full = list(KERNEL_FULL)
    known = {r for r, _, _ in full}
    for rid, ctrl, label, _, _, _ in discover.pairs(controls, known, stream="okls", setting="speedrun", device="gpu"):
        full.append((rid, ctrl, label.removeprefix("default v1 + ")))
    for okls, ctrl, name in full:
        a, b = pair_times(wb.run(okls), wb.run(ctrl))
        if a and b:
            rows.append(("full", name, 100 * (a / b - 1), f"{1e3 * a:.0f} vs {1e3 * b:.0f} ms/step", "", okls))
        else:
            rows.append(("full", name, None, "", "waiting for the run to finish", okls))
    profiles = []
    benches = discover.bench_arms()
    latest = {}
    for rid, status, dev in benches:
        if status == "done" and (RUNS / rid / "result.json").exists():
            latest[dev] = rid
    pending = [(rid, status, dev) for rid, status, dev in benches if status in ("queued", "running", "submitted")]
    for rid in sorted(latest.values()):
        state, cells = bench(rid)
        muon = next((r for c, r in cells if c == "muon" and r), None)
        hw = next((r.get("hardware") for c, r in cells if r), "H100") or "H100"
        grp = "bench" if hw == "H100" else "bench-other"
        log = RUNS / rid / "stdout.log"
        cut = log.exists() and "command not found" in log.read_text(errors="ignore")
        dropped = ("never ran: the launch command lost this case (shell split the case list)" if cut
                   else "never ran: the benchmark stopped before this case")
        for cell, r in cells:
            if cell == "muon":
                if r:
                    rows.append((grp, cell_name(cell), 0.0,
                                 f"update {r['update_ms_median']:.1f} ms = {100 * r['update_ms_median'] / 1e3 / t_ref:.0f}% of a step"
                                 if t_ref and grp == "bench" else f"update {r['update_ms_median']:.1f} ms", "reference", rid))
                continue
            lab = cell_name(cell)
            if r is None:
                rows.append((grp, lab, None, "", dropped if state == "done" else
                             ("waiting for H100" if state == "queued" else "running"), rid))
            elif muon and grp == "bench-other":
                extra = r["update_ms_median"] - muon["update_ms_median"]
                rows.append((grp, lab, None, "", f"+{extra:.1f} ms over Muon's update "
                             f"({r['update_ms_median']:.1f} vs {muon['update_ms_median']:.1f} ms)", rid))
            elif muon and t_ref:
                extra = r["update_ms_median"] - muon["update_ms_median"]
                rows.append((grp, lab, 100 * extra / 1e3 / t_ref, f"update {r['update_ms_median']:.1f} ms", "", rid))
                if r.get("profile") and r["profile"].get("by_scope_ms_per_call"):
                    profiles.append((lab, r["profile"]["by_scope_ms_per_call"]))
            else:
                rows.append((grp, lab, None, f"update {r['update_ms_median']:.1f} ms", "no Muon cell to compare", rid))

    for rid, status, dev in pending:
        _, cells = bench(rid)
        rows.append(("bench" if dev == "h100" else "bench-other", f"next benchmark ({len(cells)} cases)", None, "",
                     ("running" if status == "running" else f"waiting for {dev.upper()}"), rid))
    fig = plt.figure(figsize=(15, 7.2))
    # the profile panel exists only when a profile has finished; otherwise the bars get the whole width (person 2026-12-06)
    if profiles:
        a1 = fig.add_axes([0.37, 0.14, 0.36, 0.78]); a2 = fig.add_axes([0.82, 0.14, 0.16, 0.78])
    else:
        a1 = fig.add_axes([0.37, 0.14, 0.56, 0.78]); a2 = None
    vals = [r[2] for r in rows if r[2] is not None]
    hi = max([TARGET * 2] + vals) * 1.6
    y = 0
    ticks, labels, seps = [], [], []
    for gi, (grp, head) in enumerate([("full", "Full training runs, speedrun (measured)"),
                                      ("bench", "Optimizer-only benchmark, d512 tree, H100 (estimated)"),
                                      ("bench-other", "Optimizer-only benchmark, d512 tree, GB200 (no GB200 step time yet: ms only)")]):
        if gi:
            seps.append(y - 0.5)
        a1.text(0, y, head, fontsize=10, weight="bold", va="center", ha="left", transform=a1.get_yaxis_transform())
        ticks.append(y); labels.append(""); y += 1
        for g, lab, v, detail, status, rid in rows:
            if g != grp:
                continue
            ticks.append(y); labels.append(lab)
            a1.text(1.005, y, rid, va="center", ha="left", fontsize=7.5, color=GRAY, transform=a1.get_yaxis_transform())
            if v is None:
                a1.text(TARGET + hi * 0.015, y, status, va="center", ha="left", fontsize=8.8, color=GRAY, style="italic")
            elif status == "reference":
                a1.text(TARGET + hi * 0.015, y, "reference (0%): " + detail, va="center", ha="left", fontsize=8.8, color=GRAY)
            else:
                col = BLUE if v <= TARGET else "#6FA8DC"
                a1.barh(y, v, color=col, height=0.62)
                a1.text(v + hi * 0.01, y, f"{v:+.0f}%   {detail}", va="center", ha="left", fontsize=8.8)
            y += 1
    for s in seps:
        a1.axhline(s, color="#DDDDDD", lw=1)
    a1.axvline(TARGET, color=ORANGE, lw=2, ls="--", label=f"target: ≤ {TARGET:.0f}% slower than default v1")
    a1.axvline(0, color="black", lw=1.2)
    a1.tick_params(axis="y", length=0)
    a1.set_yticks(ticks, labels, fontsize=9); a1.set_ylim(y - 0.5, -0.5); a1.set_xlim(0, hi)
    a1.set_xlabel("step-time overhead vs default v1 (%), 8×H100; lower is better")
    a1.set_title("OKLS kernel speed · step-time overhead per implementation", loc="left")
    a1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=9); style(a1)

    if profiles:
        names = [p[0].split("  [")[0] for p in profiles]
        left = np.zeros(len(profiles))
        for key, nice, col in SCOPES:
            v = np.array([p[1].get(key, 0.0) for p in profiles])
            if v.any():
                a2.barh(range(len(profiles)), v, left=left, color=col, height=0.6, label=nice)
                left += v
        a2.set_yticks(range(len(profiles)), names, fontsize=9); a2.set_ylim(len(profiles) - 0.5, -0.5)
        a2.set_xlabel("device time per update on GPU 0 (ms)")
        a2.legend(frameon=False, fontsize=8.5, loc="lower right"); style(a2)
        a2.set_title("Where the update time goes", loc="left")
    ref_txt = f"{1e3 * t_ref:.0f} ms" if t_ref else "—"
    fig.text(0.01, 0.012,
             f"Measured rows: OKLS step time ÷ its Muon control's − 1, same config and seed. Estimated rows: (OKLS update − Muon "
             f"update) ÷ default v1's step time ({ref_txt}{ref_note}), assuming the update does not overlap forward/backward. "
             "Bars at or under the orange line meet the target; equal-time OKLS runs start once one does.",
             fontsize=8.8, color=GRAY, wrap=True)
    fig.texts[-1].set_text(textwrap.fill(fig.texts[-1].get_text(), 190))
    pdf.savefig(fig); fig.savefig(out_png, dpi=150); plt.close(fig)
