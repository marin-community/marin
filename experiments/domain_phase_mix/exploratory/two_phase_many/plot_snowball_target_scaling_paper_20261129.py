# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paper figure (half width): target-metric scaling of the optimized mixture and proportional mixing, out to the 67B run.

The three forecast anchors of issue #6044 (d512, d768, d1024; about 5,000 tokens per active parameter), trained on the
optimized two-phase mixture and on proportional mixing with only the weights changed, scored on the target metric (mean
BPB of HumanEval 10-shot and GSM8K 5-shot reference solutions) at their final checkpoints. Each arm's law
``L = E + A C^-alpha`` shares one floor E, calibrated so that the mixture's law passes through the 67B run's measured
value (both arms are scored on the same reference solutions); solid over the anchors, dotted beyond.
Horizontal segments run from each mixture point to
proportional's law at the same loss; labels give the compute multiple, as in the paper's main scaling figure.

Run from the repository root:
    uv run --offline --no-sync python -m \
        experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_target_scaling_paper_20261129
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.optimize import brentq

from experiments.domain_phase_mix.exploratory.two_phase_many.plot_scaling_curves_placeholder_20260905 import (
    DPI,
    INK,
    PLOT_STYLE,
    PROPORTIONAL_COLOR,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_calibrated_target_20261128 import law
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_proportional_ladder_20261128 import (
    ARMS,
    WIDTHS,
    problem_bpb,
    target_mean,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_scaling_20261113 import (
    EXTRAPOLATION_STYLE,
    LABEL_BACKGROUND,
    LABEL_FONTSIZE,
    MIXTURE_COLOR,
    OUTPUT,
    style_axis,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.score_snowball_logprob_targets_20261114 import (
    FINAL,
    checkpoints,
)

for _file in ("NotoSans-Regular.ttf", "NotoSans-Bold.ttf", "NotoSans-Italic.ttf"):  # Figure 1's typeface
    if (_font := Path.home() / "Library/Fonts" / _file).is_file():
        font_manager.fontManager.addfont(str(_font))
NOTO_RC = {  # replaces PLOT_STYLE's DejaVu Sans (2026-12-04)
    "font.family": ["Noto Sans", "DejaVu Sans"],  # DejaVu only for glyphs Noto lacks (arrows and a few math signs)
    "mathtext.fontset": "custom",
    "mathtext.rm": "Noto Sans",
    "mathtext.it": "Noto Sans:italic",
    "mathtext.bf": "Noto Sans:bold",
    "mathtext.fallback": "stixsans",
}

FIGSIZE = (2.69, 1.62)  # printed 1:1 in a 0.49\linewidth minipage beside the caption
SEGMENT_WIDTH = 0.9  # as in the paper's scaling figure (fig:r1)
AXIS_PAD = 1.12  # room to the right of the longest segment
MULTIPLE_FONTSIZE = 5.8  # fig:r1's half-width multiples
X_TICKS = [1e20, 1e21, 1e22, 1e23]
Y_TICKS = [0.25, 0.3, 0.4, 0.5, 0.6]
STEM = "r_large_scale_target"


def main() -> None:
    plt.rcParams.update({**PLOT_STYLE, **NOTO_RC})
    finals = {c.model: c for c in checkpoints() if c.stage == FINAL}
    compute = np.array([finals[w].flops for w in WIDTHS])
    run_compute = finals["d2560"].flops
    measured = target_mean(problem_bpb(finals["d2560"].label))
    loss = {
        arm: np.array([target_mean(problem_bpb(f"{prefix}{finals[w].label}")) for w in WIDTHS])
        for arm, (prefix, _) in ARMS.items()
    }
    floor = brentq(
        lambda e: float(law(compute, loss["mixture"], e)(run_compute)) - measured, 0.0, loss["mixture"].min() - 1e-4
    )
    laws = {arm: law(compute, y, floor) for arm, y in loss.items()}
    proportional_at_run = float(laws["proportional"](run_compute))
    points = [*zip(compute, loss["mixture"], strict=True), (run_compute, measured)]
    matches = [10 ** brentq(lambda lc, y=y: float(laws["proportional"](10**lc)) - y, 19, 27) for _, y in points]
    right = max(matches) * AXIS_PAD

    figure, axis = plt.subplots(figsize=FIGSIZE)
    for arm, (_, color) in ARMS.items():
        inside = np.geomspace(compute.min(), compute.max(), 100)
        beyond = np.geomspace(compute.max(), right, 100)
        axis.plot(inside, laws[arm](inside), color=color, linewidth=1.3, zorder=2)
        axis.plot(beyond, laws[arm](beyond), color=color, linewidth=1.1, linestyle=EXTRAPOLATION_STYLE, zorder=2)
        axis.plot(
            compute,
            loss[arm],
            linestyle="none",
            marker="o",
            markersize=3.4,
            color=color,
            markeredgecolor="white",
            zorder=4,
        )
    # As in the paper's scaling figure: a horizontal segment from each mixture point to proportional's law at the same
    # loss, and the compute multiple at the point's lower left (the first point's 4 pt further right, 3 pt lower).
    for index, ((x, y), equivalent) in enumerate(zip(points, matches, strict=True)):
        axis.plot(
            [x, equivalent], [y, y], color=PROPORTIONAL_COLOR, linewidth=SEGMENT_WIDTH, solid_capstyle="butt", zorder=3
        )
        offset = (2.5, -5.5) if index == 0 else (-1.5, -2.5)
        axis.annotate(
            f"{equivalent / x:.1f}\N{MULTIPLICATION SIGN}",
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=MULTIPLE_FONTSIZE,
            fontweight="bold",
            color=PROPORTIONAL_COLOR,
            bbox=LABEL_BACKGROUND,
            zorder=6,
        )
    axis.plot(
        [run_compute],
        [measured],
        linestyle="none",
        marker="*",
        markersize=7.5,
        color=MIXTURE_COLOR,
        markeredgecolor=INK,
        markeredgewidth=0.7,
        zorder=6,
    )
    labels = [
        ("Proportional", compute[2], loss["proportional"][2], (4, 3), "left", "bottom", PROPORTIONAL_COLOR),
        ("Optimized\nmixture", compute[0], 0.33, (0, 0), "left", "top", MIXTURE_COLOR),
    ]
    for text, x, y, offset, ha, va, color in labels:
        axis.annotate(
            text,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=LABEL_FONTSIZE,
            color=color,
            bbox=LABEL_BACKGROUND,
            zorder=7,
        )
    style_axis(axis, Y_TICKS, X_TICKS)
    axis.set_xlim(compute[0] / 3, right)  # room for the first point's multiple
    axis.set_ylim(0.222, 0.64)
    axis.set_xlabel("Training compute (FLOPs)", color=INK, fontsize=8)
    axis.set_ylabel("Code and math BPB", color=INK, fontsize=8)
    figure.tight_layout(pad=0.2)
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT / f"{STEM}.{suffix}", dpi=DPI)
    summary = {
        "floor": floor,
        "measured_67b": measured,
        "proportional_at_67b": proportional_at_run,
        "mixture_vs_proportional_at_67b": measured / proportional_at_run - 1,
        "proportional_compute_multiple_at_67b": matches[-1] / run_compute,
        "proportional_compute_multiples_at_anchors": [m / c for m, c in zip(matches[:-1], compute, strict=True)],
        "anchors": {arm: [float(v) for v in y] for arm, y in loss.items()},
        "anchor_residuals": {arm: [float(x) for x in laws[arm](compute) / loss[arm] - 1] for arm in loss},
        "compute": [float(c) for c in compute],
        "run_compute": run_compute,
    }
    (OUTPUT / f"{STEM}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
