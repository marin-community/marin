"""Forecast plots for the Mix25 hinted ladder, in the Delphi forecast style.

Left panel: fit d512-d1024, extrapolate to held-out d1536. Right panel: fit all four rungs, extrapolate to Mochi base.
Fitted rungs are filled dots; held-out observations are an empty circle (d1536) and a star (Mochi base); each forecast
at the target is a hollow marker in its law's colour.

Usage: python plot_forecasts.py <fit module dir> <results dir> <benchmark label> <mochi observed> <out png>
"""

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from marin.scaling_laws.hinted_fit import ForecastKind, HintMethod, fit_ladder

fit_path, results, label, mochi_observed, out = sys.argv[1:6]
spec = importlib.util.spec_from_file_location("fitmod", fit_path)
fm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fm)

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
SERIES = {
    ForecastKind.MASKING: "#2a78d6",
    ForecastKind.TRUNCATION: "#eb6834",
    ForecastKind.HINTED_ENSEMBLE: "#1baf7a",
    ForecastKind.SIGMOID_BASELINE: "#6b6a64",
}
LABEL = {
    ForecastKind.MASKING: "Masking law, H=0",
    ForecastKind.TRUNCATION: "Truncation law, H=0",
    ForecastKind.HINTED_ENSEMBLE: "Hinted ensemble",
    ForecastKind.SIGMOID_BASELINE: "Sigmoid baseline",
}
plt.rcParams.update(
    {"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150, "savefig.bbox": "tight"}
)

table = fm.load(Path(results))
rungs = list(fm.RUNGS)
caps = np.array([fm.capability(r) for r in rungs])
acc = table[table["method"] == "none"].groupby("rung")["rate"].mean().reindex(rungs).to_numpy()
mochi_cap, mochi_acc = fm.TARGET_CAPABILITY, float(mochi_observed)


def curves(fit, grid):
    c = {
        ForecastKind.MASKING: fit.joint[HintMethod.MASKING].predict(grid, 0.0),
        ForecastKind.TRUNCATION: fit.joint[HintMethod.TRUNCATION].predict(grid, 0.0),
        ForecastKind.SIGMOID_BASELINE: fit.sigmoid_baseline.predict(grid),
    }
    c[ForecastKind.HINTED_ENSEMBLE] = (c[ForecastKind.MASKING] + c[ForecastKind.TRUNCATION]) / 2
    return c


def panel(ax, n_fit, target_cap, target_acc, target_name, target_marker):
    fit = fit_ladder(fm.ladder(table, rungs[:n_fit]))
    grid = np.linspace(caps[0] - 0.2, target_cap + 0.25, 300)
    for k, y in curves(fit, grid).items():
        ax.plot(grid, y, color=SERIES[k], lw=2, ls="--" if k is ForecastKind.SIGMOID_BASELINE else "-", label=LABEL[k])
    fc = fit.forecasts(target_cap)
    for k in SERIES:
        ax.plot(target_cap, fc[k], "D", color="white", mec=SERIES[k], mew=1.6, ms=6, zorder=6)
    ax.plot(caps[:n_fit], acc[:n_fit], "o", color=INK, ms=6, mec="white", mew=1, label="Unhinted, fitted rungs", zorder=5)
    if n_fit < len(rungs):
        ax.plot(caps[n_fit:], acc[n_fit:], "o", color="white", ms=8, mec=INK, mew=1.6, label="Unhinted, held out", zorder=7)
    ax.plot(target_cap, target_acc, target_marker, color="white" if target_marker == "o" else "#f2c12e",
            mec=INK, mew=1.4, ms=8 if target_marker == "o" else 15, zorder=8,
            label=None if target_marker == "o" else f"{target_name} observed")
    ax.plot([], [], "D", color="white", mec=INK, mew=1.4, ms=6, label="Forecasts at target")
    ax.axvline(caps[n_fit - 1] + 0.05, color=MUTED, lw=0.8, ls=":")
    text = "\n".join(
        [f"{target_name} observed {target_acc:.3f}"]
        + [f"{LABEL[k].split(',')[0].lower()}: {fc[k]:.3f} ({fc[k] - target_acc:+.3f})" for k in SERIES]
    )
    ax.text(0.03, 0.62, text, transform=ax.transAxes, fontsize=8, color=INK, va="top")
    ticks, names = list(caps), list(rungs)
    if target_cap not in caps:
        ticks, names = ticks + [target_cap], names + [target_name.split()[0]]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{n}\n{10**t:.0e}".replace("e+", "e") for n, t in zip(names, ticks)], fontsize=7.5)
    ax.set_xlabel("Training compute (FLOPs)")
    ax.grid(color=GRID, lw=0.6)
    return fit


fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
panel(axes[0], len(rungs) - 1, caps[-1], acc[-1], rungs[-1], "o")
axes[0].set_title(f"Held-out {rungs[-1]}, fit on {rungs[0]}–{rungs[-2]}", fontsize=10, loc="left")
panel(axes[1], len(rungs), mochi_cap, mochi_acc, fm.TARGET_NAME, "*")
axes[1].set_title(f"{fm.TARGET_NAME}, fit on all rungs", fontsize=10, loc="left")
axes[0].set_ylabel(f"Unhinted {label} accuracy")
for ax in axes:
    ax.set_ylim(bottom=0)
axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
fig.suptitle(f"{label}: forecasts (hollow) vs observed (filled = fitted, empty/star = held out)",
             fontsize=11, x=0.02, ha="left")
fig.tight_layout()
fig.savefig(out)
print("wrote", out)
