# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run 2 (MXFP8) minus run 1 (bf16): train-loss gap and eval gaps."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/private/tmp/claude-501/s/462385201261/scratchpad/mvbfigs/"
full, hist = np.load(D + "full_step.npz"), np.load(D + "hist.npz")
R1, R2 = "mvb-d2048-1-mochi", "mvb-d2048-2-mxfp8"
INK, MUTE, GRID, AXIS, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230"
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
s1, l1 = full[f"{R1}/loss"].T
s2, l2 = full[f"{R2}/loss"].T
common, i1, i2 = np.intersect1d(s1, s2, return_indices=True)
d = l2[i2] - l1[i1]
k = 800
dm = np.convolve(d, np.ones(k) / k, mode="valid")
e1, e2 = hist[f"{R1}/eval"], hist[f"{R2}/eval"]
ce, j1, j2 = np.intersect1d(np.round(e1[:, 0]), np.round(e2[:, 0]), return_indices=True)

fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), constrained_layout=True)
ax = axes[0]
ax.plot(common[k // 2 : k // 2 + len(dm)] / 1e3, dm, color=INK, lw=1.8)
ax.axhline(0, color=AXIS, lw=1)
ax.set(
    title="Train loss, run 2 minus run 1 (same step, centered 800-step mean)",
    xlabel="step (thousands)",
    ylabel="loss gap",
)
ax = axes[1]
ax.plot(ce / 1e3, e2[j2, 1] - e1[j1, 1], color=BLUE, lw=2, marker="o", ms=4)
ax.plot(ce / 1e3, e2[j2, 2] - e1[j1, 2], color=ORANGE, lw=2, marker="o", ms=4)
ax.axhline(0, color=AXIS, lw=1)
x_end = ce[-1] / 1e3
ax.annotate(
    "Paloma macro", (x_end, e2[j2[-1], 1] - e1[j1[-1], 1]), (6, -14), textcoords="offset points", color=INK, fontsize=10
)
ax.annotate(
    "uncheatable macro",
    (x_end, e2[j2[-1], 2] - e1[j1[-1], 2]),
    (6, 6),
    textcoords="offset points",
    color=INK,
    fontsize=10,
)
ax.set(title="Eval loss, run 2 minus run 1 (dropless)", xlabel="step (thousands)", ylabel="loss gap")
ax.set_xlim(right=x_end + 18)
for ax in axes:
    ax.axvline(22.332, color=AXIS, lw=1, ls=":")
    ax.axvline(64.544, color=AXIS, lw=1, ls=":")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].text(22.8, axes[0].get_ylim()[1] * 0.92, "mix phase 2", color=MUTE, fontsize=9)
axes[0].text(65.0, axes[0].get_ylim()[1] * 0.92, "cooldown mix", color=MUTE, fontsize=9)
fig.savefig(D + "gap_run2_run1.png", dpi=130, facecolor="white")
for a, b in [(0, 22332), (22332, 64544), (64544, 81000)]:
    m = (common >= a) & (common < b)
    print(f"train gap {a}-{b}: {d[m].mean():+.4f}")
print("eval paloma gaps", np.round(e2[j2, 1] - e1[j1, 1], 4))
print("eval unc gaps", np.round(e2[j2, 2] - e1[j1, 2], 4))
