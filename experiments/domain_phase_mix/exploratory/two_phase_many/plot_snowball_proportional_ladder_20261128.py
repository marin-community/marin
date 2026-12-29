# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Draft figure: the Snowball mixture against proportional mixing in the 67B run's own recipe, out to the 67B run.

The three forecast anchors of issue #6044 (d512, d768, d1024; about 5,000 tokens per active parameter) were trained on
the optimized two-phase mixture in June 2026 and again on proportional mixing in November 2026, with only the mixture
weights changed. Left: the target metric, the mean BPB of HumanEval 10-shot and GSM8K 5-shot reference solutions (the
code and math terms of the mixture's objective), scored with the same request files and scorer as the 67B run. Right:
Uncheatable Eval macro BPB from the runs' final in-training evaluations. Three points do not fix the floor of
``L = E + A C^-alpha``, so each arm's extrapolation is a band from the zero-floor law to the law through all three
anchors (solid over the anchors, dotted beyond). The star is the 67B run's final checkpoint, which also had a 65k-context
cooldown that the anchors did not. Labels give the compute proportional mixing needs to match each mixture anchor
(piecewise log-linear between proportional's anchors, as in the paper's compute-equivalence table).

Target-metric intervals resample problems within each task, jointly for every checkpoint (evaluation noise only; one
training run per arm).

Run from the repository root:
    uv run --offline --no-sync python -m \
        experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_proportional_ladder_20261128
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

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
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_regimes_20261114 import (
    exact_floor,
    floor_law,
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
    task_rows,
)

TASKS = ("logprob_humaneval_10shot", "logprob_gsm8k_5shot")
ARMS = {"mixture": ("", MIXTURE_COLOR), "proportional": ("prop_", PROPORTIONAL_COLOR)}
WIDTHS = ("d512", "d768", "d1024")
FIGSIZE = (5.5, 2.45)
X_TICKS = [1e20, 1e21, 1e22, 1e23]
BOOTSTRAP_DRAWS = 2_000
BOOTSTRAP_SEED = 20261128


def problem_bpb(label: str) -> dict[str, np.ndarray]:
    return {task: task_rows(task, OUTPUT / "requests", OUTPUT / "scores" / label).bpb.to_numpy() for task in TASKS}


def target_mean(values: dict[str, np.ndarray], picks: dict[str, np.ndarray] | None = None) -> float:
    return float(np.mean([values[t].mean() if picks is None else values[t][picks[t]].mean() for t in TASKS]))


def band(compute: np.ndarray, loss: np.ndarray, at: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Zero-floor law and the law through all three anchors (zero floor when the anchors do not flatten)."""
    slopes = np.diff(np.log(loss)) / np.diff(np.log(compute))
    floor = exact_floor(compute, loss) if slopes[1] > slopes[0] else 0.0
    return floor_law(compute, loss, 0.0, at), floor_law(compute, loss, floor, at)


def draw_panel(
    axis: plt.Axes,
    curves: dict[str, dict[float, float]],
    snowball: tuple[float, float],
    *,
    title: str,
    y_ticks: list[float],
) -> dict:
    snow_compute, snow_value = snowball
    summary = {"anchors": {arm: {f"{c:.3g}": v for c, v in curve.items()} for arm, curve in curves.items()}}
    for arm, curve in curves.items():
        color = ARMS[arm][1]
        compute, loss = np.array(list(curve)), np.array(list(curve.values()))
        inside = np.geomspace(compute.min(), compute.max(), 100)
        beyond = np.geomspace(compute.max(), snow_compute, 100)
        _, high_in = band(compute, loss, inside)
        low, high = band(compute, loss, beyond)
        axis.plot(inside, high_in, color=color, linewidth=1.3, zorder=3)
        axis.plot(beyond, high, color=color, linewidth=1.1, linestyle=EXTRAPOLATION_STYLE, zorder=3)
        axis.plot(beyond, low, color=color, linewidth=0.8, linestyle=EXTRAPOLATION_STYLE, alpha=0.7, zorder=3)
        axis.fill_between(beyond, low, high, color=color, alpha=0.11, linewidth=0, zorder=1)
        axis.plot(
            compute, loss, linestyle="none", marker="o", markersize=3.4, color=color, markeredgecolor="white", zorder=5
        )
        at_snow = band(compute, loss, snow_compute)
        summary[f"{arm}_at_67b"] = {"zero_floor": float(at_snow[0]), "three_point": float(at_snow[1])}
    multiples = equivalences(fit_baseline(title, "proportional", curves["proportional"]), curves["mixture"])
    for row in multiples:
        style = {"color": PROPORTIONAL_COLOR, "fontsize": LABEL_FONTSIZE, "fontweight": "bold", "zorder": 6}
        axis.plot(
            [row.mariner_compute, row.baseline_compute_to_match],
            [row.mariner_loss] * 2,
            linewidth=0.9,
            color=PROPORTIONAL_COLOR,
            zorder=4,
            solid_capstyle="butt",
            linestyle=EXTRAPOLATION_STYLE if row.extrapolated else "-",
        )
        axis.annotate(
            f"{row.multiplier:.1f}\N{MULTIPLICATION SIGN}" + ("*" if row.extrapolated else ""),
            (row.baseline_compute_to_match, row.mariner_loss),
            xytext=(2, 1.5),
            textcoords="offset points",
            ha="left",
            va="bottom",
            bbox=LABEL_BACKGROUND,
            **style,
        )
    axis.plot(
        [snow_compute],
        [snow_value],
        linestyle="none",
        marker="*",
        markersize=7.5,
        color=MIXTURE_COLOR,
        markeredgecolor=INK,
        markeredgewidth=0.7,
        zorder=7,
    )
    style_axis(axis, y_ticks, X_TICKS)
    axis.set_xlim(1.2e19, snow_compute * 2.2)
    axis.set_ylim(y_ticks[0] * 0.92, y_ticks[-1] * 1.06)
    axis.set_title(title, loc="left", fontsize=8, fontweight="bold", color=INK)
    summary["multiples"] = [
        {
            "compute": r.mariner_compute,
            "mixture": r.mariner_loss,
            "multiplier": r.multiplier,
            "extrapolated": r.extrapolated,
        }
        for r in multiples
    ]
    summary["measured_67b"] = snow_value
    return summary


def main() -> None:
    plt.rcParams.update(PLOT_STYLE)
    finals = {c.model: c for c in checkpoints() if c.stage == FINAL}
    compute = {w: finals[w].flops for w in WIDTHS}
    values = {(arm, w): problem_bpb(f"{prefix}{finals[w].label}") for arm, (prefix, _) in ARMS.items() for w in WIDTHS}
    snow_values = problem_bpb(finals["d2560"].label)
    target = {arm: {compute[w]: target_mean(values[(arm, w)]) for w in WIDTHS} for arm in ARMS}

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sizes = {t: len(snow_values[t]) for t in TASKS}
    draws = {arm: [] for arm in ARMS}
    for _ in range(BOOTSTRAP_DRAWS):
        picks = {t: rng.integers(0, n, n) for t, n in sizes.items()}
        for arm in ARMS:
            loss = np.array([target_mean(values[(arm, w)], picks) for w in WIDTHS])
            draws[arm].append([*loss, *band(np.array(list(compute.values())), loss, finals["d2560"].flops)])
    draws = {arm: np.array(rows) for arm, rows in draws.items()}
    gap = draws["mixture"] / draws["proportional"] - 1
    interval = {
        name: [float(x) for x in np.percentile(gap[:, i], [2.5, 97.5])]
        for i, name in enumerate([*WIDTHS, "67b_zero_floor", "67b_three_point"])
    }

    evals = pd.read_csv(OUTPUT / "ladder_67b_recipe_evals.csv")
    uncheatable = {
        arm: {compute[f"d{w}"]: v for w, v in zip(rows.width, rows.uncheatable_macro_bpb, strict=True)}
        for arm, rows in evals[evals.arm != "snowball"].replace({"arm": {"curated": "mixture"}}).groupby("arm")
    }
    snow_unc = float(evals[evals.arm == "snowball"].uncheatable_macro_bpb.iloc[0])

    figure, (left, right) = plt.subplots(1, 2, figsize=FIGSIZE)
    summary = {
        "target": draw_panel(
            left,
            target,
            (finals["d2560"].flops, target_mean(snow_values)),
            title="Target metric (HumanEval, GSM8K)",
            y_ticks=[0.2, 0.25, 0.3, 0.4, 0.5, 0.6],
        ),
        "uncheatable": draw_panel(
            right,
            uncheatable,
            (finals["d2560"].flops, snow_unc),
            title="Uncheatable Eval",
            y_ticks=[0.45, 0.5, 0.6, 0.7, 0.8, 0.9],
        ),
    }
    summary["target"]["gap_interval_over_problems"] = interval
    left.set_ylabel("Bits per byte", color=INK, fontsize=8)
    figure.supxlabel("Training compute (FLOPs; log scale)", fontsize=8, color=INK, y=0.0)
    circle = {"marker": "o", "markersize": 3.4, "markeredgecolor": "white", "linewidth": 1.3}
    handles = [
        Line2D([], [], color=PROPORTIONAL_COLOR, label="Proportional", **circle),
        Line2D([], [], color=MIXTURE_COLOR, label="Optimized mixture", **circle),
        Patch(facecolor=INK, alpha=0.11, label="Zero-floor to three-point law"),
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
    figure.subplots_adjust(left=0.085, right=0.99, bottom=0.17, top=0.84, wspace=0.25)
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT / f"ladders_67b_recipe.{suffix}", dpi=DPI)
    (OUTPUT / "ladders_67b_recipe_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
