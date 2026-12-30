# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Figures for the mvb-d2048 issue comment: loss/eval curves, spikes, grad norms, dead routed units."""

import json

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
]
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTE, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LAW_RUN0 = 2.349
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
        ncol=4,
        frameon=False,
    )


# 1. Loss curves: train CE, eval Paloma macro, eval delta vs run 1.
fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
for (r, _), c in zip(RUNS, COL):
    fs, fl = FULL[f"{r}/loss"].T  # every step
    k = 800
    mean = np.convolve(fl, np.ones(k) / k, mode="valid")  # full windows only: no edge padding
    axes[0].plot((fs[k // 2 : k // 2 + len(mean)]) / 1e3, mean, color=c, lw=1.8)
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
axes[1].set(title="Eval Paloma macro loss (dropless)", xlabel="step (thousands)", ylim=(2.28, 2.75))
axes[2].axhline(0, color=AXIS, lw=1)
axes[2].set(title="Eval Paloma macro minus run 1, same step", xlabel="step (thousands)")
for ax in axes:
    ax.axvline(64.544, color=AXIS, lw=1, ls=":")
    clean(ax)
axes[0].text(65.2, 1.73, "80%: data phase 2", color=MUTE, fontsize=9)
legend(fig)
fig.savefig(D + "loss_curves.png", dpi=130, facecolor="white")

# 2. Spikes: train CE minus its rolling median; eval regressions marked.
spikes = {}
fig, axes = plt.subplots(4, 1, figsize=(15, 10), sharex=True, constrained_layout=True)
for ax, (r, title), c in zip(axes, RUNS, COL):
    t = z[f"{r}/train"]
    s, ce = t[:, 0], t[:, 1]
    resid = ce - rolling(ce, 501, np.median)
    mad = rolling(np.abs(resid), 501, np.median)
    hit = (resid > np.maximum(8 * 1.4826 * mad, 0.05)) & (s > 1000)
    spikes[r] = {"loss_spikes": [[int(a), round(float(b), 3)] for a, b in zip(s[hit], resid[hit])]}
    ax.plot(s / 1e3, resid, color=c, lw=0.5)
    ax.plot(s[hit] / 1e3, resid[hit], "o", ms=5, mfc="none", mec=INK, mew=1)
    e = z[f"{r}/eval"]
    up = np.where(np.diff(e[:, 1]) > 0)[0] + 1
    spikes[r]["eval_regressions"] = [[int(e[i, 0]), round(float(e[i, 1] - e[i - 1, 1]), 4)] for i in up]
    for i in up:
        ax.axvline(e[i, 0] / 1e3, color="#ec4647", lw=1.2, ls="--")
    ax.set_title(f"{title}: {hit.sum()} loss spikes, {len(up)} eval regressions", fontsize=12)
    ax.set_ylim(-0.15, max(0.3, float(np.nanmax(resid[s > 1000])) * 1.1))
    ax.set_ylabel("CE − rolling median")
    clean(ax)
axes[-1].set_xlabel("step (thousands)")
fig.legend(
    [Line2D([], [], marker="o", ls="none", mfc="none", mec=INK), Line2D([], [], color="#ec4647", ls="--")],
    [
        "loss spike (> 8 robust SDs and > 0.05 above the 500-step median)",
        "eval Paloma macro higher than the previous eval",
    ],
    loc="outside upper center",
    ncol=2,
    frameon=False,
)
fig.savefig(D + "spikes.png", dpi=130, facecolor="white")

# 3. Grad norm: total, log scale, spikes > 5x rolling median.
fig, axes = plt.subplots(4, 1, figsize=(15, 10), sharex=True, constrained_layout=True)
for ax, (r, title), c in zip(axes, RUNS, COL):
    t = z[f"{r}/train"]
    s, g = t[:, 0], t[:, 2]
    med = rolling(g, 501, np.median)
    hit = (g > 5 * med) & (s > 1000)
    spikes[r]["grad_spikes"] = [
        [int(a), round(float(b), 2), round(float(b / m), 1)] for a, b, m in zip(s[hit], g[hit], med[hit])
    ]
    ax.plot(s / 1e3, g, color=c, lw=0.4, alpha=0.55)
    ax.plot(s / 1e3, med, color=INK, lw=1.2)
    ax.plot(s[hit] / 1e3, g[hit], "o", ms=5, mfc="none", mec=INK, mew=1)
    ax.set_yscale("log")
    ax.set_title(f"{title}: {hit.sum()} steps above 5x the rolling median", fontsize=12)
    ax.set_ylabel("global grad norm")
    clean(ax)
axes[-1].set_xlabel("step (thousands)")
fig.legend(
    [
        Line2D([], [], color=MUTE, lw=1),
        Line2D([], [], color=INK, lw=1.2),
        Line2D([], [], marker="o", ls="none", mfc="none", mec=INK),
    ],
    ["per-step norm (pre-clip)", "500-step rolling median", "spike (> 5x rolling median)"],
    loc="outside upper center",
    ncol=3,
    frameon=False,
)
fig.savefig(D + "grad_norm.png", dpi=130, facecolor="white")

# 4. Dead routed units per layer (runs 3 and 4).
dead = json.load(open(D + "dead.json"))
fig, ax = plt.subplots(figsize=(15, 4.8), constrained_layout=True)
x = np.arange(32)
for k, (r, c) in enumerate([("mvb-d2048-3-belayarch", COL[2]), ("mvb-d2048-4-belayopt", COL[3])]):
    v = dead[r]
    pct = np.array(v["dead"]) / v["units"] * 100
    ax.bar(
        x + (k - 0.5) * 0.4,
        pct,
        width=0.38,
        color=c,
        edgecolor="white",
        linewidth=1,
        label=f"{dict(RUNS)[r]} (step {v['step']:,}): {sum(v['dead']):,} units, {sum(v['dead']) / (32 * v['units']) * 100:.2f}%",
    )
ax.set_yscale("log")
ax.set(
    xlabel="layer",
    ylabel="routed units with weight norm < 1% of the layer median (%)",
    title="Dead routed-expert units per layer (512 experts x 1,536 units = 786,432 per layer)",
)
ax.set_xticks(x)
ax.legend(frameon=False, loc="upper right")
clean(ax)
fig.savefig(D + "dead_units.png", dpi=130, facecolor="white")

json.dump(spikes, open(D + "spikes.json", "w"))
for r, _ in RUNS:
    sp = spikes[r]
    top = sorted(sp["grad_spikes"], key=lambda a: -a[2])[:5]
    print(
        r,
        "loss",
        len(sp["loss_spikes"]),
        sorted(sp["loss_spikes"], key=lambda a: -a[1])[:4],
        "| eval up",
        sp["eval_regressions"],
        "| grad",
        len(sp["grad_spikes"]),
        top,
    )
