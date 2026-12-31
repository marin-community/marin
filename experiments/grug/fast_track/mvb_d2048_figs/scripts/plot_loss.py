# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Loss and eval curves of mvb-d2048 runs 1-6 for the issue comment (reads pull.py / pull_full.py output)."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D = "/private/tmp/claude-501/s/462385201261/scratchpad/mvbfigs/"
z = np.load(D + "hist.npz")
FULL = np.load(D + "full_step.npz")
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
LAW_RUN0 = 2.349
# Runs 5-6's train/loss includes its early aux LM loss until step 2,000; its curve starts after that window.
AUX_END = 2000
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


def clean(ax, ygrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def rolling(x, w, fn):
    pad = w // 2
    xp = np.pad(x, pad, mode="edge")
    from numpy.lib.stride_tricks import sliding_window_view

    return fn(sliding_window_view(xp, w), axis=-1)[: len(x)]


def legend(fig):
    fig.legend(
        [Line2D([], [], color=c, lw=2.2) for c in COL],
        [t for _, t in RUNS],
        loc="outside upper center",
        ncol=3,
        frameon=False,
    )


# Loss curves: train CE, eval Paloma macro, eval delta vs run 1.
fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
for (r, _), c in zip(RUNS, COL):
    fs, fl = FULL[f"{r}/loss"].T  # every step
    k = 800
    mean = np.convolve(fl, np.ones(k) / k, mode="valid")  # full windows only: no edge padding
    ms = fs[k // 2 : k // 2 + len(mean)]
    keep = ms >= AUX_END + k // 2 if r.endswith(("5-simple", "6-sqrtd")) else np.ones_like(ms, bool)
    axes[0].plot(ms[keep] / 1e3, mean[keep], color=c, lw=1.8)
    e = z[f"{r}/eval"]
    axes[1].plot(e[:, 0] / 1e3, e[:, 1], color=c, lw=2, marker="o", ms=4)
e1 = z[f"{RUNS[0][0]}/eval"]
for (r, _), c in zip(RUNS[1:], COL[1:]):
    e = z[f"{r}/eval"]
    common = np.intersect1d(np.round(e[:, 0]), np.round(e1[:, 0]))
    d = [e[np.round(e[:, 0]) == s, 1][0] - e1[np.round(e1[:, 0]) == s, 1][0] for s in common]
    axes[2].plot(common / 1e3, d, color=c, lw=2, marker="o", ms=4)
axes[1].plot([80.68], [LAW_RUN0], marker="D", ms=8, color=MUTE, ls="none")
axes[1].annotate(
    "Run 0: ladder law\nprediction 2.349",
    (80.68, LAW_RUN0),
    (62, 2.43),
    color=INK,
    fontsize=10,
    arrowprops=dict(arrowstyle="-", color=MUTE),
)
axes[0].set(title="Training loss (centered 800-step mean)", xlabel="step (thousands)", ylim=(1.25, 1.75))
axes[1].set(title="Eval Paloma macro loss (dropless)", xlabel="step (thousands)", ylim=(2.25, 2.75))
axes[2].axhline(0, color=AXIS, lw=1)
axes[2].set(title="Eval Paloma macro minus run 1, same step", xlabel="step (thousands)")
for ax in axes:
    ax.axvline(64.544, color=AXIS, lw=1, ls=":")
    clean(ax)
axes[0].text(65.2, 1.73, "80%: data phase 2", color=MUTE, fontsize=9)
legend(fig)
fig.savefig(D + "loss_curves.png", dpi=130, facecolor="white")
