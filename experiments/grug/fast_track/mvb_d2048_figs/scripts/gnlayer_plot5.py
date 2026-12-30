# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-layer routed-expert gradient norms, runs 1-5, over run 5's steps so far."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D

D = "/private/tmp/claude-501/s/462385201261/scratchpad/gnlayer/"
z = np.load(D + "gn5.npz")
RUNS = [
    ("mvb-d2048-1-mochi", "Run 1: Mochi"),
    ("mvb-d2048-2-mxfp8", "Run 2: + MXFP8"),
    ("mvb-d2048-3-belayarch", "Run 3: + Belay architecture"),
    ("mvb-d2048-4-belayopt", "Run 4: + Belay optimizer"),
    ("mvb-d2048-5-simple", "Run 5: simplified"),
]
SHORT = dict(zip([r for r, _ in RUNS], ["Run 1", "Run 2", "Run 3", "Run 4", "Run 5"]))
STYLE = {
    RUNS[0][0]: ("#257de0", "-"),
    RUNS[1][0]: ("#257de0", "--"),
    RUNS[2][0]: ("#f47230", "-"),
    RUNS[3][0]: ("#f47230", "--"),
    RUNS[4][0]: ("#00a67e", "-"),
}
INK, MUTE, GRID, AXIS = "#1a1a1a", "#5f5f5f", "#e7e7e7", "#c2c2c2"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": MUTE,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "axes.titlecolor": INK,
    }
)
smax = int(z[f"{RUNS[4][0]}/steps"].max())
# Heatmaps.
blues = LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
allv = np.concatenate([z[f"{r}/gn"][:, z[f"{r}/steps"] >= 200].ravel() for r, _ in RUNS])
norm = LogNorm(vmin=np.percentile(allv, 1), vmax=np.percentile(allv, 99.5))
fig, axes = plt.subplots(1, 5, figsize=(18, 4.8), sharey=True, constrained_layout=True)
for ax, (r, title) in zip(axes, RUNS):
    im = ax.pcolormesh(z[f"{r}/steps"] / 1000, np.arange(32), z[f"{r}/gn"], norm=norm, cmap=blues, shading="nearest")
    ax.set_title(title, loc="left", fontsize=12)
    ax.set_ylim(31.5, -0.5)
    ax.set_xlabel("step (thousands)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("layer")
cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
cb.set_label("routed-expert gradient norm (log)", color=MUTE)
cb.outline.set_visible(False)
fig.savefig(D + "heatmaps5.png", dpi=130, facecolor="white")
# Layer profiles in three windows.
WINDOWS = [(200, 800), (1500, 2500), (smax - 1000, smax)]
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True, constrained_layout=True)
for ax, (lo, hi) in zip(axes, WINDOWS):
    placed = []
    for r, _ in RUNS:
        steps, gn = z[f"{r}/steps"], z[f"{r}/gn"]
        prof = np.median(gn[:, (steps >= lo) & (steps <= hi)], axis=1)
        c, ls = STYLE[r]
        ax.plot(np.arange(32), prof, color=c, ls=ls, lw=2)
        y = prof[-1]
        for py in placed:
            if abs(np.log(y / py)) < 0.1:
                y = py / 1.13
        placed.append(y)
        ax.text(31.5, y, SHORT[r], color=INK, fontsize=10, va="center")
    ax.set_yscale("log")
    ax.set_title(f"Steps {lo:,}–{hi:,} (median)", loc="left", fontsize=13)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("layer")
    ax.set_xlim(0, 35)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("routed-expert gradient norm")
fig.legend(
    [Line2D([], [], color=STYLE[r][0], ls=STYLE[r][1], lw=2) for r, _ in RUNS],
    [t for _, t in RUNS],
    loc="outside upper center",
    ncol=5,
    frameon=False,
)
fig.savefig(D + "profiles5.png", dpi=130, facecolor="white")
for lo, hi in WINDOWS:
    print(f"window {lo}-{hi}")
    for r, _ in RUNS:
        steps, gn = z[f"{r}/steps"], z[f"{r}/gn"]
        p = np.median(gn[:, (steps >= lo) & (steps <= hi)], axis=1)
        print(
            f"  {SHORT[r]}: L0 {p[0]:.2e} L15 {p[15]:.2e} L31 {p[31]:.2e} mean {p.mean():.2e} max/min {p.max()/p.min():.1f}"
        )
