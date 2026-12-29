# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Preview: the optimized target for the curated mixture in the 67B run's training regime, against the 67B run.

The three anchors of the preregistered forecast (issue #6044) share the 67B run's store, mixture and tokens per
parameter. Their final checkpoints and the 67B run's were scored on the two target tasks with the same request
files and scorer (``score_snowball_logprob_targets_20261114.py``). Three points do not fix the floor of the law
``L = E + A C^-alpha``, and no floor was registered for this metric, so the forecast is drawn as a band: from the
zero-floor law to the law that passes through all three anchors. The matched-compute ladders of issue #6757 train
for about 70 tokens per active parameter instead of 5,000; they are drawn for reference and are not extended.

Intervals resample problems within each task, jointly for every checkpoint, and refit the laws on each draw.

Run from the repository root:
    uv run --offline --no-sync python -m \
        experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_target_anchors_20261114
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.optimize import brentq

from experiments.domain_phase_mix.exploratory.two_phase_many.compute_equivalence_20260915 import fit_baseline
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_scaling_curves_placeholder_20260905 import (
    DPI,
    INK,
    PLOT_STYLE,
    PROPORTIONAL_COLOR,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_objective_ladders_20261113 import (
    TARGET_TASKS,
    task_curves,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_regimes_20261114 import (
    exact_floor,
    floor_law,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_scaling_20261113 import (
    LABEL_FONTSIZE,
    MIXTURE_COLOR,
    OUTPUT,
    style_axis,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.score_snowball_logprob_targets_20261114 import (
    FINAL,
    MARK,
)

SNOWBALL = "d2560"
COLORS = {"proportional": PROPORTIONAL_COLOR, "mixture": MIXTURE_COLOR}
FIGSIZE = (5.5, 2.6)
X_TICKS = [1e18, 1e19, 1e20, 1e21, 1e22, 1e23]
Y_TICKS = [0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
TASK_TITLES = {"logprob_humaneval_10shot": "HumanEval, 10-shot", "logprob_gsm8k_5shot": "GSM8K, 5-shot"}
REPORTED_FLOORS = (0.0, 0.05, 0.1, 0.15, 0.2)
BOOTSTRAP_DRAWS = 2_000
BOOTSTRAP_SEED = 20261114


def band_floor(compute: np.ndarray, loss: np.ndarray) -> float:
    """The floor of the law through all three anchors when they flatten in log-log space, else zero."""
    slopes = np.diff(np.log(loss)) / np.diff(np.log(compute))
    return exact_floor(compute, loss) if slopes[1] > slopes[0] else 0.0


def band_at(compute: np.ndarray, loss: np.ndarray, at: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """The zero-floor law and the three-point law at ``at``."""
    return floor_law(compute, loss, 0.0, at), floor_law(compute, loss, band_floor(compute, loss), at)


def matching_floor(compute: np.ndarray, loss: np.ndarray, at: float, measured: float) -> float | None:
    """The fixed floor whose law passes through ``measured`` at ``at``, when one exists below the anchors."""

    def gap(floor: float) -> float:
        return float(floor_law(compute, loss, floor, at)) - measured

    upper = loss.min() - 1e-4
    return float(brentq(gap, 0.0, upper)) if gap(0.0) * gap(upper) < 0 else None


def problem_values(rows: pd.DataFrame, tasks: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """Per task, bits per byte with one row per checkpoint and one column per problem."""
    return {task: rows[rows.task == task].pivot(index="checkpoint", columns="doc_id", values="bpb") for task in tasks}


def checkpoint_means(values: dict[str, pd.DataFrame], labels: list[str], picks: dict[str, np.ndarray] | None):
    """Mean over tasks of each checkpoint's mean over problems; ``picks`` resamples the problems of each task."""
    per_task = []
    for task, table in values.items():
        matrix = table.loc[labels].to_numpy()
        per_task.append(matrix.mean(axis=1) if picks is None else matrix[:, picks[task]].mean(axis=2))
    return np.mean(per_task, axis=0)


def forecast(scores: pd.DataFrame, values: dict[str, pd.DataFrame], rng: np.random.Generator) -> dict:
    """The anchors' band at the 67B run's compute and its error against the measured value."""
    anchors = scores[(scores.model != SNOWBALL) & (scores.stage == FINAL)].sort_values("flops")
    target = scores[scores.model == SNOWBALL].iloc[0]
    labels = [*anchors.checkpoint, target.checkpoint]
    compute = anchors.flops.to_numpy(float)
    loss = checkpoint_means(values, labels, None)
    low, high = (float(v) for v in band_at(compute, loss[:3], float(target.flops)))

    picks = {task: rng.integers(0, table.shape[1], (BOOTSTRAP_DRAWS, table.shape[1])) for task, table in values.items()}
    draws = checkpoint_means(values, labels, picks)
    draw_bands = np.array([band_at(compute, draws[:3, b], float(target.flops)) for b in range(BOOTSTRAP_DRAWS)])
    inside = (draw_bands[:, 0] <= draws[3]) & (draws[3] <= draw_bands[:, 1])

    def spread(samples: np.ndarray) -> list[float]:
        return [float(v) for v in np.percentile(samples, [2.5, 97.5])]

    marks = scores[(scores.model != SNOWBALL) & (scores.stage == MARK)].sort_values("flops")
    mark_loss = checkpoint_means(values, list(marks.checkpoint), None)
    return {
        "anchors": dict(zip(anchors.model, loss[:3].tolist(), strict=True)),
        "anchors_compute": compute.tolist(),
        "anchors_at_80_percent": dict(zip(marks.model, mark_loss.tolist(), strict=True)),
        "measured": float(loss[3]),
        "measured_ci95": spread(draws[3]),
        "compute": float(target.flops),
        "zero_floor_law": low,
        "zero_floor_law_ci95": spread(draw_bands[:, 0]),
        "three_point_law": high,
        "three_point_law_ci95": spread(draw_bands[:, 1]),
        "three_point_floor": band_floor(compute, loss[:3]),
        "zero_floor_law_minus_measured_ci95": spread(draw_bands[:, 0] - draws[3]),
        "three_point_law_minus_measured_ci95": spread(draw_bands[:, 1] - draws[3]),
        "share_of_draws_with_measured_inside_band": float(inside.mean()),
        "floor_matching_measured": matching_floor(compute, loss[:3], float(target.flops), float(loss[3])),
        "law_by_floor": {
            str(floor): float(floor_law(compute, loss[:3], floor, float(target.flops)))
            for floor in REPORTED_FLOORS
            if floor < loss[:3].min()
        },
    }


def draw_panel(
    axis: plt.Axes,
    result: dict,
    ladders: dict[str, dict[float, float]],
    *,
    title: str,
    legend: bool,
) -> None:
    for arm, curve in ladders.items():
        fit = fit_baseline(title, arm, curve)
        inside = np.linspace(fit.log_compute_min, fit.log_compute_max, 200)
        axis.plot(10**inside, [fit.loss(x) for x in inside], color=COLORS[arm], linewidth=1.3, zorder=2)
        axis.plot(
            list(curve),
            list(curve.values()),
            linestyle="none",
            marker="o",
            markersize=3.2,
            color=COLORS[arm],
            markeredgecolor="white",
            zorder=4,
        )
    compute, loss = np.array(result["anchors_compute"]), np.array(list(result["anchors"].values()))
    span = np.geomspace(compute.min(), result["compute"], 300)
    low, high = band_at(compute, loss, span)
    square = {"marker": "s", "markersize": 3.6, "markeredgecolor": INK, "markeredgewidth": 0.7, "linestyle": "none"}
    star = {"marker": "*", "markersize": 7.5, "markeredgecolor": INK, "markeredgewidth": 0.7, "linestyle": "none"}
    axis.fill_between(span, low, high, color=MIXTURE_COLOR, alpha=0.2, linewidth=0, zorder=1)
    axis.plot(compute, loss, color=MIXTURE_COLOR, zorder=4, **square)
    axis.plot([result["compute"]], [result["measured"]], color=MIXTURE_COLOR, zorder=6, **star)
    if legend:
        circle = {"marker": "o", "markersize": 3.2, "markeredgecolor": "white", "linewidth": 1.3}
        band = f"{result['zero_floor_law']:.3f}\N{EN DASH}{result['three_point_law']:.3f}"
        handles = [
            Line2D([], [], color=PROPORTIONAL_COLOR, label="Proportional, matched-compute ladder", **circle),
            Line2D([], [], color=MIXTURE_COLOR, label="Curated mixture, matched-compute ladder", **circle),
            Line2D([], [], color=MIXTURE_COLOR, label="Curated mixture, anchors in the 67B run's recipe", **square),
            Patch(facecolor=MIXTURE_COLOR, alpha=0.2, label=f"Anchors' laws at the 67B run's compute: {band}"),
            Line2D([], [], color=MIXTURE_COLOR, label=f"67B run, measured: {result['measured']:.3f}", **star),
        ]
        axis.legend(
            handles=handles,
            loc="upper right",
            frameon=False,
            fontsize=LABEL_FONTSIZE,
            handlelength=1.6,
            labelcolor=INK,
            borderaxespad=0.2,
        )
    drawn = [
        *loss,
        result["measured"],
        low.min(),
        high.min(),
        *(v for curve in ladders.values() for v in curve.values()),
    ]
    y_ticks = [tick for tick in Y_TICKS if min(drawn) * 0.93 <= tick <= max(drawn) * 1.4]
    style_axis(axis, y_ticks, X_TICKS)
    axis.set_xlim(min(min(curve) for curve in ladders.values()) / 2.6, result["compute"] * 2.6)
    axis.set_ylim(min(drawn) * 0.9, max(drawn) * (1.45 if legend else 1.08))
    axis.set_title(title, loc="left", fontsize=8, fontweight="bold", color=INK)


def main() -> None:
    plt.rcParams.update(PLOT_STYLE)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    scores = pd.read_csv(OUTPUT / "target_scores.csv")
    rows = pd.read_csv(OUTPUT / "target_rows.csv")
    ladder_values = pd.read_csv(OUTPUT / "ladder_task_values.csv")
    ladder_values = ladder_values[ladder_values.metric == "bpb"]

    summary = {"target": forecast(scores, problem_values(rows, TARGET_TASKS), rng), "tasks": {}}
    figure, axis = plt.subplots(figsize=FIGSIZE)
    draw_panel(
        axis,
        summary["target"],
        task_curves(ladder_values, list(TARGET_TASKS)),
        title="Optimized target (code and math): anchors in the 67B run's recipe",
        legend=True,
    )
    axis.set_ylabel("Mean BPB", color=INK, fontsize=8)
    axis.set_xlabel("Training compute (FLOPs; log scale)", color=INK, fontsize=8)
    figure.subplots_adjust(left=0.09, right=0.985, bottom=0.165, top=0.9)
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT / f"target_anchors.{suffix}", dpi=DPI)

    figure, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    for panel, task in zip(axes, TARGET_TASKS, strict=True):
        summary["tasks"][task] = forecast(scores, problem_values(rows, (task,)), rng)
        draw_panel(
            panel, summary["tasks"][task], task_curves(ladder_values, [task]), title=TASK_TITLES[task], legend=False
        )
        panel.set_ylabel("BPB", color=INK, fontsize=8)
    figure.supxlabel("Training compute (FLOPs; log scale)", fontsize=8, color=INK, y=0.0)
    figure.subplots_adjust(left=0.085, right=0.99, bottom=0.17, top=0.9, wspace=0.3)
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT / f"target_anchors_tasks.{suffix}", dpi=DPI)

    (OUTPUT / "target_anchors_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
