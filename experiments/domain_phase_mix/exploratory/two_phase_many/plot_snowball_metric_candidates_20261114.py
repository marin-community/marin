# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Draft figure: two metrics on which the curated mixture beats proportional and its ladder predicts the 67B run.

Each panel draws the matched-compute ladders of issue #6757 with the compute multiple of the curated mixture, the
curated ladder's law extended to the 67B run's compute, and the run's measured value. The proportional ladder's
law is not extended: no proportional run exists at that scale to test it against. Left, Uncheatable BPB (the
run's final in-training evaluation). Right, HumanEval 10-shot BPB, the code half of the mixture's objective.

Run from the repository root:
    uv run --offline --no-sync python -m \
        experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_metric_candidates_20261114
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from experiments.domain_phase_mix.exploratory.two_phase_many.compute_equivalence_20260915 import (
    equivalences,
    fit_baseline,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_scaling_curves_placeholder_20260905 import (
    DPI,
    INK,
    PLOT_STYLE,
    PROPORTIONAL_COLOR,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_extrapolation_20261113 import (
    COMPUTE_AT_8T,
    FINAL_RUN,
    TOKENS_AT_8T,
    TOKENS_FINAL,
    drop_one_scale,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_objective_ladders_20261113 import (
    task_curves,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_scaling_20261113 import (
    EXTRAPOLATION_STYLE,
    LABEL_BACKGROUND,
    LABEL_FONTSIZE,
    MIXTURE_COLOR,
    OUTPUT,
    style_axis,
)

COLORS = {"proportional": PROPORTIONAL_COLOR, "mixture": MIXTURE_COLOR}
HUMANEVAL = "logprob_humaneval_10shot"
FIGSIZE = (5.5, 2.35)


def draw_panel(
    axis: plt.Axes,
    curves: dict[str, dict[float, float]],
    compute_final: float,
    measured: float,
    *,
    title: str,
    y_label: str,
    y_ticks: list[float],
    y_limits: tuple[float, float],
) -> dict:
    fits = {arm: fit_baseline(title, arm, curves[arm]) for arm in COLORS}
    for arm, color in COLORS.items():
        fit = fits[arm]
        inside = np.linspace(fit.log_compute_min, fit.log_compute_max, 200)
        axis.plot(10**inside, [fit.loss(x) for x in inside], color=color, linewidth=1.3, zorder=2)
        axis.plot(
            list(curves[arm]),
            list(curves[arm].values()),
            linestyle="none",
            marker="o",
            markersize=3.2,
            color=color,
            markeredgecolor="white",
            zorder=4,
        )
    law = fits["mixture"]
    beyond = np.linspace(law.log_compute_max, np.log10(compute_final), 300)
    axis.plot(
        10**beyond,
        [law.loss(x) for x in beyond],
        color=MIXTURE_COLOR,
        linewidth=1.1,
        linestyle=EXTRAPOLATION_STYLE,
        zorder=2,
    )
    axis.plot(
        [compute_final],
        [measured],
        linestyle="none",
        marker="*",
        markersize=7.5,
        color=MIXTURE_COLOR,
        markeredgecolor=INK,
        markeredgewidth=0.7,
        zorder=6,
    )
    multiples = equivalences(fits["proportional"], curves["mixture"])
    for row in multiples:
        axis.annotate(
            f"{row.multiplier:.1f}\N{MULTIPLICATION SIGN}",
            (row.mariner_compute, row.mariner_loss),
            xytext=(-2.5, -3.5),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=LABEL_FONTSIZE,
            fontweight="bold",
            color=PROPORTIONAL_COLOR,
            zorder=6,
            bbox=LABEL_BACKGROUND,
        )
    predicted = float(law.loss(np.log10(compute_final)))
    axis.text(
        0.985,
        0.955,
        f"67B run\nladder's law {predicted:.3f}\nmeasured {measured:.3f}",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=LABEL_FONTSIZE,
        color=INK,
        linespacing=1.3,
        bbox=LABEL_BACKGROUND,
        zorder=6,
    )
    scales = sorted(curves["mixture"])
    style_axis(axis, y_ticks, [scales[0], scales[-1], compute_final])
    axis.set_xlim(scales[0] / 9, compute_final * 2.6)
    axis.set_ylim(*y_limits)
    axis.set_ylabel(y_label, color=INK, fontsize=8)
    axis.set_title(title, loc="left", fontsize=8, fontweight="bold", color=INK)
    return {
        "curated_law_at_67b_compute": predicted,
        "measured": measured,
        "relative_error": predicted / measured - 1,
        "curated_law_leaving_one_scale_out": drop_one_scale(curves["mixture"], compute_final),
        "proportional_law_at_67b_compute": float(fits["proportional"].loss(np.log10(compute_final))),
        "multiples": [float(row.multiplier) for row in multiples],
        "curated_below_proportional_by": [
            float(1 - curves["mixture"][scale] / curves["proportional"][scale]) for scale in scales
        ],
    }


def main() -> None:
    plt.rcParams.update(PLOT_STYLE)
    compute_final = COMPUTE_AT_8T * TOKENS_FINAL / TOKENS_AT_8T
    ladder = pd.read_csv(OUTPUT / "ladder_uncheatable_bpb.csv")
    uncheatable = {
        arm: dict(zip(rows.flops, rows.uncheatable_macro_bpb, strict=True))
        for arm, rows in ladder.groupby("arm")
        if arm in COLORS
    }
    history = pd.read_csv(OUTPUT / "eval_history.csv")
    final_run = history[history.run.str.contains(FINAL_RUN)]
    measured_uncheatable = float(final_run.loc[final_run.step == final_run.step.max(), "uncheatable_macro_bpb"].iloc[0])
    task_values = pd.read_csv(OUTPUT / "ladder_task_values.csv")
    task_values = task_values[task_values.metric == "bpb"]
    target = json.loads((OUTPUT / "snowball_target_summary.json").read_text())

    figure, (left, right) = plt.subplots(1, 2, figsize=FIGSIZE)
    summary = {
        "uncheatable": draw_panel(
            left,
            uncheatable,
            compute_final,
            measured_uncheatable,
            title="Uncheatable Eval",
            y_label="BPB",
            y_ticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            y_limits=(0.48, 1.04),
        ),
        "humaneval": draw_panel(
            right,
            task_curves(task_values, [HUMANEVAL]),
            compute_final,
            target["tasks"][HUMANEVAL]["bpb"],
            title="HumanEval (code)",
            y_label="BPB",
            y_ticks=[0.2, 0.25, 0.3, 0.4, 0.5, 0.7],
            y_limits=(0.185, 0.76),
        ),
    }
    summary["humaneval"]["measured_ci95"] = target["tasks"][HUMANEVAL]["bpb_ci95"]
    figure.supxlabel("Training compute (FLOPs; log scale)", fontsize=8, color=INK, y=0.0)
    line = {"marker": "o", "markersize": 3.2, "markeredgecolor": "white", "linewidth": 1.3}
    handles = [
        Line2D([], [], label="Proportional", color=PROPORTIONAL_COLOR, **line),
        Line2D([], [], label="Curated mixture", color=MIXTURE_COLOR, **line),
        Line2D(
            [],
            [],
            label="Measured 67B run",
            color=MIXTURE_COLOR,
            marker="*",
            markersize=7.5,
            markeredgecolor=INK,
            markeredgewidth=0.7,
            linestyle="none",
        ),
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=LABEL_FONTSIZE,
        handlelength=1.6,
        columnspacing=1.2,
        bbox_to_anchor=(0.5, 1.0),
        labelcolor=INK,
    )
    figure.subplots_adjust(left=0.085, right=0.972, bottom=0.185, top=0.83, wspace=0.32)
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT / f"metric_candidates.{suffix}", dpi=DPI)
    (OUTPUT / "metric_candidates_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
