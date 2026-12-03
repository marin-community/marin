"""Stack the per-rung contamination plots into one image: rows = rungs, columns = hint curves | dose-response."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

PLOTS = Path("/Users/dml/.claude/jobs/d6afba72/tmp/contam/plots")
RUNGS = ["d512", "d768", "d1024", "d1536"]

fig, axes = plt.subplots(len(RUNGS), 2, figsize=(22, 5.2 * len(RUNGS)), gridspec_kw={"width_ratios": [2.7, 1.5]})
for row, rung in enumerate(RUNGS):
    for col, kind in enumerate(["hint_curves", "dose_response"]):
        ax = axes[row, col]
        ax.imshow(mpimg.imread(PLOTS / f"contam_{rung}_{kind}.png"))
        ax.axis("off")
fig.tight_layout(pad=0.4)
out = PLOTS / "contam_all_rungs.png"
fig.savefig(out, dpi=110)
print("wrote", out)
