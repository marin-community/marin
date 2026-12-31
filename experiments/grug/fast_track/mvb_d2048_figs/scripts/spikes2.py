# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Loss-spike overview from every-step train/loss."""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from numpy.lib.stride_tricks import sliding_window_view as sw

D = "/private/tmp/claude-501/s/462385201261/scratchpad/mvbfigs/"
full, hist = np.load(D + "full_step.npz"), np.load(D + "hist.npz")
RUNS = [
    ("mvb-d2048-1-mochi", "Run 1: Mochi"),
    ("mvb-d2048-2-mxfp8", "Run 2: + MXFP8"),
    ("mvb-d2048-3-belayarch", "Run 3: + Belay architecture"),
    ("mvb-d2048-4-belayopt", "Run 4: + Belay optimizer"),
    ("mvb-d2048-5-simple", "Run 5: simplified (running)"),
    ("mvb-d2048-6-sqrtd", "Run 6: + AttnRes 1/sqrt(D) (6b from 14.6k, running)"),
]
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8b5cf6", "#e84393"]
INK, MUTE, GRID, AXIS, RED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ec4647"
THRESH = 0.06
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


def resid(s, v, w):
    med = np.median(sw(np.pad(v, w // 2, mode="edge"), w), axis=-1)[: len(v)]
    return v - med


out = {}
fig, axes = plt.subplots(len(RUNS), 1, figsize=(15, 15.5), sharex=True, constrained_layout=True)
for ax, (r, title), c in zip(axes, RUNS, COL):
    s1, l1 = full[f"{r}/loss"].T
    r1 = resid(s1, l1, 101)
    t = hist[f"{r}/train"]
    s2, r2, g2 = t[:, 0], resid(t[:, 0], t[:, 1], 51), t[:, 2]
    hits = {int(a): float(b) for a, b in zip(s1[(r1 > THRESH) & (s1 > 1000)], r1[(r1 > THRESH) & (s1 > 1000)])}
    merged = {}
    for k in sorted(hits):  # one event per run of steps within 5 of each other, keyed by its peak
        prev = max(merged) if merged else None
        if prev is not None and k - prev <= 5:
            if hits[k] > merged[prev]:
                del merged[prev]
                merged[k] = hits[k]
        else:
            merged[k] = hits[k]
    hits = merged
    gmap = dict(zip(s2.astype(int), g2))
    out[r] = [[k, round(v, 3), round(float(gmap[k]), 1) if k in gmap else None] for k, v in sorted(hits.items())]
    ax.plot(s1 / 1e3, r1, color=c, lw=0.45)
    hs = np.array(sorted(hits)) if hits else np.zeros(0)
    hv = np.array([hits[k] for k in sorted(hits)]) if hits else np.zeros(0)
    ax.plot(hs / 1e3, hv, "o", ms=6, mfc="none", mec=INK, mew=1.1)
    for n, (k, v) in enumerate(sorted(sorted(hits.items(), key=lambda kv: -kv[1])[:3])):
        ax.annotate(
            f"step {k:,}: +{v:.2f}",
            (k / 1e3, v),
            (-110 if n == 0 and len(hits) > 1 else 6, 4 + 10 * (n % 2)),
            textcoords="offset points",
            fontsize=9,
            color=INK,
        )
    e = hist[f"{r}/eval"]
    up = np.where(np.diff(e[:, 1]) > 0)[0] + 1
    for i in up:
        ax.axvline(e[i, 0] / 1e3, color=RED, lw=1.2, ls="--")
    ax.set_title(
        f"{title}: {len(hits)} loss spikes (> {THRESH} above the local median), {len(up)} eval regressions", fontsize=12
    )
    ax.set_ylim(-0.15, max(0.15, (hv.max() if len(hv) else 0) * 1.25))
    ax.set_ylabel("loss − local median")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
axes[-1].set_xlabel("step (thousands)")
fig.legend(
    [Line2D([], [], marker="o", ls="none", mfc="none", mec=INK), Line2D([], [], color=RED, ls="--")],
    [f"loss spike (> {THRESH}; run 1's largest deviation is 0.053)", "eval Paloma macro higher than the previous eval"],
    loc="outside upper center",
    ncol=2,
    frameon=False,
)
fig.savefig(D + "spikes.png", dpi=130, facecolor="white")
json.dump(out, open(D + "loss_spikes.json", "w"))
for r, _ in RUNS:
    print(r, out[r])
