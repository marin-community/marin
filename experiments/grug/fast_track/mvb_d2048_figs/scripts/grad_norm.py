# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Global grad norm of mvb-d2048 runs 1-6 (log scale, spikes above 5x the 5,000-step rolling median)."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from numpy.lib.stride_tricks import sliding_window_view

D = "/private/tmp/claude-501/s/462385201261/scratchpad/mvbfigs/"
z = np.load(D + "hist.npz")
RUNS = [
    ("mvb-d2048-1-mochi", "Run 1: Mochi"),
    ("mvb-d2048-2-mxfp8", "Run 2: + MXFP8"),
    ("mvb-d2048-3-belayarch", "Run 3: + Belay architecture"),
    ("mvb-d2048-4-belayopt", "Run 4: + Belay optimizer"),
    ("mvb-d2048-5-simple", "Run 5: simplified (running)"),
    ("mvb-d2048-6-sqrtd", "Run 6: + AttnRes 1/sqrt(D) (6b from 14.6k, running)"),
]
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8b5cf6", "#e84393"]
INK, MUTE, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": MUTE,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
    }
)


def rolling(x, w, fn):
    xp = np.pad(x, w // 2, mode="edge")
    return fn(sliding_window_view(xp, w), axis=-1)[: len(x)]


fig, axes = plt.subplots(len(RUNS), 1, figsize=(15, 15), sharex=True, constrained_layout=True)
for ax, (r, title), c in zip(axes, RUNS, COL):
    t = z[f"{r}/train"]
    s, g = t[:, 0], t[:, 2]
    med = rolling(g, 501, np.median)  # W&B has the norm every 10th step: 501 samples = 5,000 steps
    hit = (g > 5 * med) & (s > 1000)
    ax.plot(s / 1e3, g, color=c, lw=0.4, alpha=0.55)
    ax.plot(s / 1e3, med, color=INK, lw=1.2)
    ax.plot(s[hit] / 1e3, g[hit], "o", ms=5, mfc="none", mec=INK, mew=1)
    ax.set_yscale("log")
    ax.set_title(f"{title}: {hit.sum()} steps above 5x the rolling median, max {g[s > 1000].max():.3g}", fontsize=12)
    ax.set_ylabel("global grad norm")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    print(r, int(hit.sum()), float(g[s > 1000].max()), float(np.median(g[s > s.max() - 2000])))
axes[-1].set_xlabel("step (thousands)")
fig.legend(
    [
        Line2D([], [], color=MUTE, lw=1),
        Line2D([], [], color=INK, lw=1.2),
        Line2D([], [], marker="o", ls="none", mfc="none", mec=INK),
    ],
    ["norm every 10th step (pre-clip)", "5,000-step rolling median", "spike (> 5x rolling median)"],
    loc="outside upper center",
    ncol=3,
    frameon=False,
)
fig.savefig(D + "grad_norm.png", dpi=130, facecolor="white")
