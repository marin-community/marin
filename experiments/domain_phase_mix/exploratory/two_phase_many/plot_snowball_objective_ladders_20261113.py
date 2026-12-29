# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Draft figure: the Snowball mixture's and proportional mixing's ladders on the objective the mixture was optimized for.

The objective recorded in issue #5362 (2026-06-22) sums the losses of the code and math tasks, adds a hinge on every
task's loss against proportional mixing, and penalizes distance from the proportional weights. The swarm's only code
and math tasks with a BPB are HumanEval (10-shot) and GSM8K (5-shot), so the left panel plots their mean. The right
panel plots Uncheatable Eval, which the objective did not include.

Run from the repository root:
    uv run --offline --no-sync python -m \
        experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_objective_ladders_20261113
"""

import json

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from experiments.domain_phase_mix.exploratory.two_phase_many.plot_scaling_curves_placeholder_20260905 import (
    DPI,
    INK,
    PLOT_STYLE,
    PROPORTIONAL_COLOR,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_scaling_20261113 import (
    FIGSIZE,
    MIXTURE_COLOR,
    OUTPUT,
    draw_ladder_panel,
    draw_ladders,
)

TARGET_TASKS = ("logprob_humaneval_10shot", "logprob_gsm8k_5shot")
TRACKER_ARMS = {"curated": "mixture", "proportional": "proportional"}


def task_curves(values: pd.DataFrame, tasks: list[str]) -> dict[str, dict[float, float]]:
    """Mean BPB over ``tasks`` at each compute scale, for the mixture and for proportional mixing."""
    chosen = values[values.task.isin(tasks) & values.arm.isin(TRACKER_ARMS)]
    assert chosen.groupby(["arm", "flops"]).task.nunique().eq(len(tasks)).all()
    means = chosen.groupby(["arm", "flops"]).value.mean()
    return {TRACKER_ARMS[arm]: means[arm].to_dict() for arm in TRACKER_ARMS}


def main() -> None:
    plt.rcParams.update(PLOT_STYLE)
    values = pd.read_csv(OUTPUT / "ladder_task_values.csv")
    values = values[values.metric == "bpb"]
    ladder = pd.read_csv(OUTPUT / "ladder_uncheatable_bpb.csv")
    other_tasks = sorted(set(values.task) - set(TARGET_TASKS))
    target, others = task_curves(values, list(TARGET_TASKS)), task_curves(values, other_tasks)

    figure, (left, right) = plt.subplots(1, 2, figsize=FIGSIZE)
    summary = {
        "target": draw_ladder_panel(
            left,
            target,
            title="Optimized target: code and math",
            y_label="Mean BPB",
            y_ticks=[0.45, 0.5, 0.6, 0.7, 0.8, 0.9],
            y_limits=(0.38, 0.93),
        ),
        "uncheatable": draw_ladders(right, ladder),
    }
    right.set_title("Uncheatable Eval (not optimized)", loc="left", fontsize=8, fontweight="bold", color=INK)
    summary["target"]["tasks"] = list(TARGET_TASKS)
    summary["other_tasks"] = {
        "count": len(other_tasks),
        "mean_bpb": {arm: {f"{c:.3g}": v for c, v in curve.items()} for arm, curve in others.items()},
    }
    figure.supxlabel("Training compute (FLOPs; log scale)", fontsize=8, color=INK, y=0.0)
    handles = [
        Line2D([], [], label=label, color=color, marker="o", markersize=3.2, markeredgecolor="white", linewidth=1.3)
        for label, color in (("Proportional", PROPORTIONAL_COLOR), ("Optimized mixture", MIXTURE_COLOR))
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=6.3,
        handlelength=1.6,
        columnspacing=1.2,
        bbox_to_anchor=(0.5, 1.0),
        labelcolor=INK,
    )
    figure.subplots_adjust(left=0.085, right=0.99, bottom=0.17, top=0.83, wspace=0.3)
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT / f"objective_ladders.{suffix}", dpi=DPI)
    (OUTPUT / "objective_ladders_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
