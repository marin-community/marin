# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Draft figure: the 67B run's preregistered forecast, and the target metric with a floor calibrated to the 67B run.

Left: the forecast of issue #6044 as registered on 2026-06-27: Paloma loss of the three anchors at their 80% marks,
``L = 1.4 + A C^-alpha`` with the floor fixed in advance, and the 67B run's measured loss at its own 80% mark.
Middle and right: the target metric (mean BPB of HumanEval 10-shot and GSM8K 5-shot reference solutions) and
Uncheatable Eval macro BPB at the anchors' final checkpoints, for the optimized mixture and for proportional mixing in
the same recipe. Three anchors do not fix a floor
and none was registered for this metric, so on each metric one floor, shared by both arms (both are scored on the same
text), is calibrated so that the mixture's law passes through the 67B run's measured value. Proportional's law with
that floor estimates what proportional mixing would have reached at the 67B run's compute, and how much more compute
it would need to match the run.

Run from the repository root:
    uv run --offline --no-sync python -m \
        experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_calibrated_target_20261128
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
from scipy.optimize import brentq

from experiments.domain_phase_mix.exploratory.two_phase_many.plot_scaling_curves_placeholder_20260905 import (
    DPI,
    INK,
    PLOT_STYLE,
    PROPORTIONAL_COLOR,
)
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
    compute_label,
    draw_forecast,
    fixed_floor_law,
    style_axis,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.score_snowball_logprob_targets_20261114 import (
    FINAL,
    checkpoints,
)

FIGSIZE = (7.2, 2.35)
X_TICKS = [1e20, 1e21, 1e22, 1e23]


def law(compute: np.ndarray, loss: np.ndarray, floor: float):
    amplitude, exponent = fixed_floor_law(compute, loss, floor)
    return lambda c: floor + amplitude * np.asarray(c, dtype=float) ** (-exponent)


def draw_calibrated(
    axis: plt.Axes,
    compute: np.ndarray,
    loss: dict[str, np.ndarray],
    run: tuple[float, float],
    *,
    title: str,
    y_label: str,
    y_ticks: list[float],
    y_limits: tuple[float, float],
) -> dict:
    """Both arms' laws with one floor, calibrated so that the mixture's law passes through the 67B run."""
    snow_compute, measured = run
    floor = brentq(
        lambda e: float(law(compute, loss["mixture"], e)(snow_compute)) - measured, 0.0, loss["mixture"].min() - 1e-4
    )
    laws = {arm: law(compute, y, floor) for arm, y in loss.items()}
    for arm, (_, color) in ARMS.items():
        inside = np.geomspace(compute.min(), compute.max(), 100)
        beyond = np.geomspace(compute.max(), snow_compute, 100)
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
    proportional_at_run = float(laws["proportional"](snow_compute))
    match = 10 ** brentq(lambda lc: float(laws["proportional"](10**lc)) - measured, 19, 27)
    axis.plot(
        [snow_compute],
        [proportional_at_run],
        linestyle="none",
        marker="o",
        markersize=4.2,
        markerfacecolor="white",
        markeredgecolor=PROPORTIONAL_COLOR,
        markeredgewidth=1.1,
        zorder=5,
    )
    axis.plot(
        [snow_compute, match],
        [measured, measured],
        color=PROPORTIONAL_COLOR,
        linewidth=0.9,
        linestyle=EXTRAPOLATION_STYLE,
        zorder=3,
    )
    axis.annotate(
        f"{match / snow_compute:.1f}\N{MULTIPLICATION SIGN}",
        (match, measured),
        xytext=(2, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=LABEL_FONTSIZE,
        fontweight="bold",
        color=PROPORTIONAL_COLOR,
        bbox=LABEL_BACKGROUND,
        zorder=6,
    )
    axis.plot(
        [snow_compute],
        [measured],
        linestyle="none",
        marker="*",
        markersize=7.5,
        color=MIXTURE_COLOR,
        markeredgecolor=INK,
        markeredgewidth=0.7,
        zorder=6,
    )
    axis.text(
        0.985,
        0.955,
        f"floor {floor:.3f} (calibrated)\nproportional {proportional_at_run:.3f}\nmeasured {measured:.3f}",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=LABEL_FONTSIZE,
        color=INK,
        linespacing=1.3,
        bbox=LABEL_BACKGROUND,
        zorder=7,
    )
    style_axis(axis, y_ticks, X_TICKS)
    axis.set_xlim(1.2e19, match * 5.5)
    axis.set_ylim(*y_limits)
    axis.set_ylabel(y_label, color=INK, fontsize=8)
    axis.set_title(title, loc="left", fontsize=8, fontweight="bold", color=INK)
    return {
        "floor": floor,
        "measured_67b": measured,
        "proportional_at_67b": proportional_at_run,
        "mixture_vs_proportional_at_67b": measured / proportional_at_run - 1,
        "proportional_compute_multiple_at_67b": match / snow_compute,
        "anchor_residuals": {arm: [float(x) for x in laws[arm](compute) / loss[arm] - 1] for arm in loss},
        "anchors": {arm: [float(v) for v in y] for arm, y in loss.items()},
    }


def main() -> None:
    plt.rcParams.update(PLOT_STYLE)
    finals = {c.model: c for c in checkpoints() if c.stage == FINAL}
    compute = np.array([finals[w].flops for w in WIDTHS])
    snow_compute = finals["d2560"].flops
    target = {
        arm: np.array([target_mean(problem_bpb(f"{prefix}{finals[w].label}")) for w in WIDTHS])
        for arm, (prefix, _) in ARMS.items()
    }
    evals = pd.read_csv(OUTPUT / "ladder_67b_recipe_evals.csv").replace({"arm": {"curated": "mixture"}})
    uncheatable = {arm: evals[evals.arm == arm].sort_values("width").uncheatable_macro_bpb.to_numpy() for arm in ARMS}
    snow_uncheatable = float(evals[evals.arm == "snowball"].uncheatable_macro_bpb.iloc[0])

    figure, (left, middle, right) = plt.subplots(1, 3, figsize=FIGSIZE)
    summary = {
        "forecast": draw_forecast(left, pd.read_csv(OUTPUT / "forecast_points.csv")),
        "calibrated_target": draw_calibrated(
            middle,
            compute,
            target,
            (snow_compute, target_mean(problem_bpb(finals["d2560"].label))),
            title="Target metric",
            y_label="BPB (HumanEval, GSM8K)",
            y_ticks=[0.25, 0.3, 0.4, 0.5, 0.6],
            y_limits=(0.232, 0.66),
        ),
        "calibrated_uncheatable": draw_calibrated(
            right,
            compute,
            uncheatable,
            (snow_compute, snow_uncheatable),
            title="Uncheatable Eval",
            y_label="Macro BPB",
            y_ticks=[0.5, 0.6, 0.7, 0.8],
            y_limits=(0.48, 0.93),
        ),
    }
    left.set_title("Paloma forecast", loc="left", fontsize=8, fontweight="bold", color=INK)
    box = left.texts[-1]  # draw_forecast's forecast-and-measured box; the empty lower left fits a narrow panel
    box.set_position((0.04, 0.05))
    box.set_horizontalalignment("left")
    box.set_verticalalignment("bottom")
    left.xaxis.set_major_locator(FixedLocator(X_TICKS))
    left.set_xticklabels([compute_label(tick) for tick in X_TICKS])
    left.set_xlim(1.2e19, left.get_xlim()[1])
    figure.supxlabel("Training compute (FLOPs; log scale)", fontsize=8, color=INK, y=0.0)
    circle = {"marker": "o", "markersize": 3.4, "markeredgecolor": "white", "linewidth": 1.3}
    handles = [
        Line2D([], [], color=PROPORTIONAL_COLOR, label="Proportional", **circle),
        Line2D([], [], color=MIXTURE_COLOR, label="Optimized mixture", **circle),
        Line2D(
            [],
            [],
            color=MIXTURE_COLOR,
            marker="*",
            markersize=7.5,
            markeredgecolor=INK,
            markeredgewidth=0.7,
            linestyle="none",
            label="67B run, measured",
        ),
        Line2D(
            [],
            [],
            marker="o",
            markersize=4.2,
            markerfacecolor="white",
            markeredgecolor=PROPORTIONAL_COLOR,
            markeredgewidth=1.1,
            linestyle="none",
            label="Proportional, extrapolated",
        ),
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=6.3,
        handlelength=1.6,
        columnspacing=1.1,
        bbox_to_anchor=(0.5, 1.0),
        labelcolor=INK,
    )
    figure.subplots_adjust(left=0.065, right=0.99, bottom=0.17, top=0.82, wspace=0.36)
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT / f"forecast_and_calibrated_target.{suffix}", dpi=DPI)
    (OUTPUT / "forecast_and_calibrated_target_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
