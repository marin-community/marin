# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap, LogNorm

D = "/private/tmp/claude-501/s/462385201261/scratchpad/gnlayer/"
z = np.load(D + "gn.npz")
RUNS = [
    ("mvb-d2048-1-mochi", "Run 1: Mochi"),
    ("mvb-d2048-2-mxfp8", "Run 2: Mochi + MXFP8"),
    ("mvb-d2048-3-belayarch", "Run 3: Belay architecture"),
    ("mvb-d2048-4-belayopt", "Run 4: Belay arch + optimizer"),
]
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
blues = LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
allv = np.concatenate([z[f"{r}/gn"].ravel() for r, _ in RUNS])
norm = LogNorm(vmin=np.percentile(allv, 1), vmax=np.percentile(allv, 99.5))
fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharey=True, constrained_layout=True)
for ax, (r, title) in zip(axes.ravel(), RUNS):
    steps, gn = z[f"{r}/steps"], z[f"{r}/gn"]
    im = ax.pcolormesh(steps / 1000, np.arange(32), gn, norm=norm, cmap=blues, shading="nearest")
    ax.set_title(title, loc="left", fontsize=13)
    ax.set_xlim(0, 81)
    ax.set_ylim(31.5, -0.5)
    ax.set_xlabel("training step (thousands)")
    ax.set_ylabel("layer")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
cb.set_label("routed-expert gradient norm (log scale)", color=MUTE)
cb.outline.set_visible(False)
fig.savefig(D + "heatmaps.png", dpi=130, facecolor="white")

WINDOWS = [((4e3, 8e3), "Steps 4k–8k"), ((28e3, 34e3), "Steps 28k–34k"), ((54e3, 59.7e3), "Steps 54k–59.7k")]
STYLE = {
    RUNS[0][0]: ("#257de0", "-"),
    RUNS[1][0]: ("#257de0", "--"),
    RUNS[2][0]: ("#f47230", "-"),
    RUNS[3][0]: ("#f47230", "--"),
}
SHORT = {RUNS[0][0]: "Run 1", RUNS[1][0]: "Run 2", RUNS[2][0]: "Run 3", RUNS[3][0]: "Run 4"}
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True, constrained_layout=True)
for ax, ((lo, hi), title) in zip(axes, WINDOWS):
    placed = []
    for r, _ in RUNS:
        steps, gn = z[f"{r}/steps"], z[f"{r}/gn"]
        m = (steps >= lo) & (steps <= hi)
        prof = np.median(gn[:, m], axis=1)
        c, ls = STYLE[r]
        ax.plot(np.arange(32), prof, color=c, ls=ls, lw=2)
        if r != RUNS[1][0]:
            y = prof[-1]
            for py in placed:
                if abs(np.log(y / py)) < 0.09:
                    y = py / 1.12
            placed.append(y)
            ax.text(31.4, y, "Runs 1–2" if r == RUNS[0][0] else SHORT[r], color=INK, fontsize=10, va="center")
    ax.set_yscale("log")
    ax.set_title(title, loc="left", fontsize=13)
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([2e-4, 5e-4, 1e-3, 2e-3, 5e-3]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("layer")
    ax.set_xlim(0, 34.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("median routed-expert gradient norm")
from matplotlib.lines import Line2D

fig.legend(
    [Line2D([], [], color=STYLE[r][0], ls=STYLE[r][1], lw=2) for r, _ in RUNS],
    [t for _, t in RUNS],
    loc="outside upper center",
    ncol=4,
    frameon=False,
)
fig.savefig(D + "profiles.png", dpi=130, facecolor="white")
for r, _ in RUNS:
    steps, gn = z[f"{r}/steps"], z[f"{r}/gn"]
    m = (steps >= 54e3) & (steps <= 59.7e3)
    p = np.median(gn[:, m], axis=1)
    print(
        r,
        "L0",
        f"{p[0]:.2e}",
        "L31",
        f"{p[31]:.2e}",
        "max/min",
        f"{p.max()/p.min():.1f}",
        "argmax",
        int(p.argmax()),
        "global-layer mean / kda mean",
        f"{p[[3,7,11,15,19,23,27,31]].mean()/np.delete(p,[3,7,11,15,19,23,27,31]).mean():.2f}",
    )
