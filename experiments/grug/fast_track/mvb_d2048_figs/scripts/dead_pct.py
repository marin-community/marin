# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Dead routed-expert units per layer, linear percent axis (layer 0 clipped and labeled)."""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

D = "/private/tmp/claude-501/s/462385201261/scratchpad/mvbfigs/"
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
dead = json.load(open(D + "dead.json"))
RUNS = [
    ("mvb-d2048-3-belayarch", "Run 3: + Belay architecture", "#00b894"),
    ("mvb-d2048-4-belayopt", "Run 4: + Belay optimizer", "#f2a400"),
]
YMAX = 4.0
fig, ax = plt.subplots(figsize=(15, 5), constrained_layout=True)
x = np.arange(32)
for k, (r, name, c) in enumerate(RUNS):
    v = dead[r]
    pct = np.array(v["dead"]) / v["units"] * 100
    xs = x + (k - 0.5) * 0.4
    ax.bar(
        xs,
        np.minimum(pct, YMAX),
        width=0.38,
        color=c,
        edgecolor="white",
        linewidth=1,
        label=f"{name} (step {v['step']:,}): {sum(v['dead']) / (32 * v['units']) * 100:.2f}% of all routed units dead",
    )
    for xi, p in zip(xs, pct):
        if p > YMAX:
            ax.text(xi + (k - 0.5) * 0.7, YMAX * 1.01, f"{p:.0f}%", ha="center", va="bottom", color=INK, fontsize=10)
ax.set_ylim(0, YMAX * 1.1)
ax.set_yticks(np.arange(0, YMAX + 0.01, 0.5))
ax.yaxis.set_major_formatter(PercentFormatter(decimals=1))
ax.set(
    xlabel="layer",
    ylabel="dead units in the layer",
    title="Dead routed-expert units per layer (% of the layer's 786,432 units; layer 0 bars cut at 4%, value printed)",
)
ax.set_xticks(x)
ax.legend(frameon=False, loc="upper right")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.savefig(D + "dead_units.png", dpi=130, facecolor="white")
