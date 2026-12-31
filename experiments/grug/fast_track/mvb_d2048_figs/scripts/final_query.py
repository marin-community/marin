# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Final AttnRes readout query, run 5 vs run 6 (6b from step 14,600), with run 6 expressed as its effective query.

Run 6 divides the AttnRes logits by sqrt(2048), so its effective query is the raw parameter / sqrt(2048) and the
gradient with respect to the effective query is the raw gradient * sqrt(2048). Reads pull_final_query.py output."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D = "/private/tmp/claude-501/s/462385201261/scratchpad/mvbfigs/"
z = np.load(D + "final_query.npz")
K = list(z["keys"])
SQRT_D = np.sqrt(2048)
CUT = 14600
C5, C6, C6B = "#8b5cf6", "#e84393", "#f4a3c8"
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


def col(a, key):
    return a[:, 1 + K.index(key)]


r5 = z["mvb-d2048-5-simple"]
r6 = z["mvb-d2048-6-sqrtd"]
r6 = r6[r6[:, 0] <= CUT]
r6b = z["mvb-d2048-6b-pesafe"]
r6b = r6b[r6b[:, 0] > CUT]
series = [(r5, C5, 1.0, 1.0), (r6, C6, 1 / SQRT_D, SQRT_D), (r6b, C6B, 1 / SQRT_D, SQRT_D)]

fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
ax = axes.ravel()
for a, c, pscale, gscale in series:
    s = a[:, 0] / 1e3
    ax[0].plot(s, col(a, "params/norm/attn_res_query_final") * pscale, color=c, lw=1.8)
    g = col(a, "grad/norm/attn_res_query_final") * gscale
    ok = np.isfinite(g)
    ax[1].plot(s[ok], g[ok], color=c, lw=0.6)
    ax[2].plot(s, col(a, "train/attn_res/final_entropy"), color=c, lw=0.8)
    ax[3].plot(s, col(a, "train/attn_res/final_max_weight"), color=c, lw=0.8)
ax[0].set(title="Effective final-query norm\n(run 6: parameter norm / sqrt(2048))", xlabel="step (thousands)")
ax[1].set(title="Grad norm w.r.t. the effective final query\n(run 6: logged grad norm x sqrt(2048))", xlabel="step (thousands)")
ax[2].set(title="Final readout entropy (nats)", xlabel="step (thousands)")
ax[3].set(title="Final readout max weight", xlabel="step (thousands)")

# Readout weight per source at run 6b's latest logged step and the same step of run 5.
step = int(r6b[-1, 0])
i5 = int(np.argmin(np.abs(r5[:, 0] - step)))
src = [f"w_g64_b{i:02d}" for i in range(8)] + ["w_g64_p"]
labels = [f"b{i}" for i in range(8)] + ["partial"]
w5 = np.array([r5[i5, 1 + K.index("train/attn_res/" + k)] for k in src])
w6 = np.array([r6b[-1, 1 + K.index("train/attn_res/" + k)] for k in src])
x = np.arange(len(src))
ax[4].bar(x - 0.2, w5, 0.38, color=C5)
ax[4].bar(x + 0.2, w6, 0.38, color=C6B)
ax[4].set_xticks(x, labels)
ax[4].set(title=f"Final readout weight per source, step {step:,}", ylabel="mean weight")

# Raw parameter norms, to show the sqrt(2048) gap directly.
for a, c, _, _ in series:
    ax[5].plot(a[:, 0] / 1e3, col(a, "params/norm/attn_res_query_final"), color=c, lw=1.8)
ax[5].set(title="Raw final-query parameter norm", xlabel="step (thousands)")
for a_ in ax:
    for sp in ("top", "right"):
        a_.spines[sp].set_visible(False)
    a_.grid(axis="y", color=GRID, lw=0.8)
    a_.set_axisbelow(True)
for a_ in (ax[0], ax[1], ax[2], ax[3], ax[5]):
    a_.axvline(CUT / 1e3, color=AXIS, lw=1, ls=":")
fig.legend(
    [Line2D([], [], color=c, lw=2.2) for c in (C5, C6, C6B)],
    ["Run 5 (no logit scale, query LR 0.05x, decay)", "Run 6 (logits / sqrt(2048), query LR 1x, no decay)", "Run 6b (run 6 from step 14,600)"],
    loc="outside upper center",
    ncol=3,
    frameon=False,
)
fig.savefig(D + "final_query_r5_r6.png", dpi=130, facecolor="white")

# Numbers for the caption.
for name, a, ps, gs in [("r5", r5, 1, 1), ("r6", r6, 1 / SQRT_D, SQRT_D), ("r6b", r6b, 1 / SQRT_D, SQRT_D)]:
    for st in (2000, 5000, 10000, 14000, 18000):
        m = (a[:, 0] >= st - 250) & (a[:, 0] < st + 250)
        if m.any():
            g = col(a, "grad/norm/attn_res_query_final")[m] * gs
            print(name, st, "eff_norm %.3f" % np.median(col(a, "params/norm/attn_res_query_final")[m] * ps),
                  "eff_grad %.3f" % np.nanmedian(g), "entropy %.3f" % np.median(col(a, "train/attn_res/final_entropy")[m]),
                  "maxw %.3f" % np.median(col(a, "train/attn_res/final_max_weight")[m]),
                  "logged %.3f" % np.median(col(a, "train/attn_res/query_norm_g64")[m]))
print("weights step", step, "r5", w5.round(3).tolist(), "r6b", w6.round(3).tolist())
