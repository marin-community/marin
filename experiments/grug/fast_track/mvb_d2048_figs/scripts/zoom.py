# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Every-step spike detection and zoomed windows (20 steps before, 50 after) for mvb-d2048 runs 1-4."""

import json
import math

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view as sw

D = "/private/tmp/claude-501/s/462385201261/scratchpad/mvbfigs/"
z = np.load(D + "full_step.npz")
RUNS = [
    ("mvb-d2048-1-mochi", "Run 1"),
    ("mvb-d2048-2-mxfp8", "Run 2"),
    ("mvb-d2048-3-belayarch", "Run 3"),
    ("mvb-d2048-4-belayopt", "Run 4"),
    ("mvb-d2048-5-simple", "Run 5"),
    ("mvb-d2048-6-sqrtd", "Run 6"),
]
COL = {
    "mvb-d2048-1-mochi": "#257de0",
    "mvb-d2048-2-mxfp8": "#f47230",
    "mvb-d2048-3-belayarch": "#00b894",
    "mvb-d2048-4-belayopt": "#f2a600",
    "mvb-d2048-5-simple": "#8b5cf6",
    "mvb-d2048-6-sqrtd": "#e84393",
}
INK, MUTE, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
THRESH, BEFORE, AFTER = 0.06, 20, 50
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": MUTE,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
    }
)

spikes = []
summary = {}
for r, name in RUNS:
    s, l = z[f"{r}/loss"].T
    med = np.median(sw(np.pad(l, 50, mode="edge"), 101), axis=-1)[: len(l)]
    res = l - med
    idx = np.where((res > THRESH) & (s > 1000))[0]
    # Merge adjacent steps into one event, keyed by its peak.
    events = []
    for i in idx:
        if events and s[i] - s[events[-1][-1]] <= 5:
            events[-1].append(i)
        else:
            events.append([i])
    peaks = [max(e, key=lambda i: res[i]) for e in events]
    summary[r] = [[int(s[i]), round(float(res[i]), 3)] for i in peaks]
    spikes += [(r, name, int(s[i]), float(res[i]), float(med[i])) for i in peaks]
    print(r, len(s), "spikes", summary[r])
json.dump(summary, open(D + "loss_spikes_full.json", "w"))

n = len(spikes)
cols = 3
rows = math.ceil(n / cols)
fig, axes = plt.subplots(
    rows * 2, cols, figsize=(15, 3.1 * rows * 2), constrained_layout=True, gridspec_kw={"height_ratios": [1.6, 1] * rows}
)
for k, (r, name, step, d, base) in enumerate(spikes):
    ax, axg = axes[2 * (k // cols), k % cols], axes[2 * (k // cols) + 1, k % cols]
    s, l = z[f"{r}/loss"].T
    gs, g = z[f"{r}/grad"].T
    m = (s >= step - BEFORE) & (s <= step + AFTER)
    mg = (gs >= step - BEFORE) & (gs <= step + AFTER)
    ax.plot(s[m] - step, l[m], color=COL[r], lw=1.6, marker="o", ms=2.5)
    ax.axhline(base, color=MUTE, lw=1, ls=":")
    ax.set_title(f"{name}, step {step:,}: loss +{d:.2f}", fontsize=11)
    ax.set_ylabel("train loss")
    axg.plot(gs[mg] - step, g[mg], color=INK, lw=1.2, marker="o", ms=2.5)
    axg.set_yscale("log")
    axg.set_ylabel("grad norm")
    axg.set_xlabel("steps from spike")
    for a in (ax, axg):
        a.axvline(0, color=AXIS, lw=1)
        a.set_xlim(-BEFORE - 1, AFTER + 1)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
for k in range(n, rows * cols):
    axes[2 * (k // cols), k % cols].axis("off")
    axes[2 * (k // cols) + 1, k % cols].axis("off")
fig.suptitle(
    f"Loss spikes (> {THRESH} above the 101-step median), {BEFORE} steps before to {AFTER} after; dotted line = local median",
    x=0.01,
    ha="left",
    color=INK,
    fontsize=12,
)
fig.savefig(D + "spike_zoom.png", dpi=120, facecolor="white")
