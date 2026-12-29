# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Preview: the Snowball mixture's two ladders are trained for different lengths and follow different curves.

The matched-compute ladder of issue #6757 (mixture against proportional) sizes each run with the compute-optimal
heuristic, about 60-80 tokens per active parameter. The three anchors of the preregistered forecast (issue #6044)
and the 67B run train for about 5,000 tokens per active parameter, about 4,000 of them by the 80% mark plotted here.
At equal compute the anchors therefore sit above the matched-compute ladder's law, and only the anchors' law is a
forecast of the 67B run. The band spans the fixed-floor laws from a zero floor to the law that passes through all
three anchors; no floor was registered for Uncheatable BPB.

Run from the repository root:
    uv run --offline --no-sync python -m \
        experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_regimes_20261114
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
)
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_scaling_20261113 import (
    EXTRAPOLATION_STYLE,
    LABEL_FONTSIZE,
    MIXTURE_COLOR,
    OUTPUT,
    fixed_floor_law,
    style_axis,
)

FIGSIZE = (5.5, 2.6)
X_TICKS = [1e18, 1e19, 1e20, 1e21, 1e22, 1e23]
Y_TICKS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def exact_floor(compute: np.ndarray, loss: np.ndarray) -> float:
    """The floor of the law ``L = E + A C^-alpha`` that passes through three points."""

    def slope_gap(floor: float) -> float:
        slopes = np.diff(np.log(loss - floor)) / np.diff(np.log(compute))
        return float(slopes[0] - slopes[1])

    return float(brentq(slope_gap, 0.0, loss.min() - 1e-6))


def floor_law(compute: np.ndarray, loss: np.ndarray, floor: float, at: np.ndarray | float) -> np.ndarray:
    amplitude, exponent = fixed_floor_law(compute, loss, floor)
    return floor + amplitude * np.asarray(at, dtype=float) ** (-exponent)


def main() -> None:
    plt.rcParams.update(PLOT_STYLE)
    ladder = pd.read_csv(OUTPUT / "ladder_uncheatable_bpb.csv")
    ladder = ladder[ladder.arm == "mixture"]
    points = pd.read_csv(OUTPUT / "forecast_points.csv")
    anchors, target = points[points.role == "anchor"], points[points.role == "target"].iloc[0]
    ladder_curve = dict(zip(ladder.flops, ladder.uncheatable_macro_bpb, strict=True))
    ladder_fit = fit_baseline("uncheatable", "mixture", ladder_curve)
    compute, loss = anchors.flops.to_numpy(float), anchors.uncheatable_macro_bpb.to_numpy(float)
    floor_high = exact_floor(compute, loss)

    figure, axis = plt.subplots(figsize=FIGSIZE)
    inside = np.linspace(ladder_fit.log_compute_min, ladder_fit.log_compute_max, 200)
    beyond = np.linspace(ladder_fit.log_compute_max, np.log10(target.flops), 300)
    axis.plot(10**inside, [ladder_fit.loss(x) for x in inside], color=MIXTURE_COLOR, linewidth=1.3, zorder=2)
    axis.plot(
        10**beyond,
        [ladder_fit.loss(x) for x in beyond],
        color=MIXTURE_COLOR,
        linewidth=1.1,
        linestyle=EXTRAPOLATION_STYLE,
        zorder=2,
    )
    circle = {"marker": "o", "markersize": 3.2, "markeredgecolor": "white", "linestyle": "none"}
    square = {"marker": "s", "markersize": 3.6, "markeredgecolor": INK, "markeredgewidth": 0.7, "linestyle": "none"}
    star = {"marker": "*", "markersize": 7.5, "markeredgecolor": INK, "markeredgewidth": 0.7, "linestyle": "none"}
    axis.plot(list(ladder_curve), list(ladder_curve.values()), color=MIXTURE_COLOR, zorder=4, **circle)

    span = np.geomspace(compute.min(), target.flops, 300)
    low, high = floor_law(compute, loss, 0.0, span), floor_law(compute, loss, floor_high, span)
    axis.fill_between(span, low, high, color=MIXTURE_COLOR, alpha=0.2, linewidth=0, zorder=1)
    axis.plot(compute, loss, color=MIXTURE_COLOR, zorder=4, **square)
    axis.plot([target.flops], [target.uncheatable_macro_bpb], color=MIXTURE_COLOR, zorder=6, **star)

    ladder_at_target = float(ladder_fit.loss(np.log10(target.flops)))
    band_at_target = [float(low[-1]), float(high[-1])]
    handles = [
        Line2D([], [], color=MIXTURE_COLOR, label="Matched-compute ladder and its law", **circle | {"linestyle": "-"}),
        Line2D([], [], color=MIXTURE_COLOR, label="Forecast anchors (80% of training)", **square),
        Patch(
            facecolor=MIXTURE_COLOR,
            alpha=0.2,
            label=f"Anchors' laws, zero floor to exact fit: {band_at_target[0]:.3f}\N{EN DASH}{band_at_target[1]:.3f}",
        ),
        Line2D([], [], color=MIXTURE_COLOR, label=f"67B run, measured: {target.uncheatable_macro_bpb:.3f}", **star),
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
    style_axis(axis, Y_TICKS, X_TICKS)
    axis.set_xlim(min(ladder_curve) / 2.6, target.flops * 2.6)
    axis.set_ylim(0.47, 1.04)
    axis.set_ylabel("Uncheatable BPB", color=INK, fontsize=8)
    axis.set_xlabel("Training compute (FLOPs; log scale)", color=INK, fontsize=8)
    axis.set_title(
        "One mixture, two training lengths: the anchors forecast the 67B run",
        loc="left",
        fontsize=8,
        fontweight="bold",
        color=INK,
    )
    figure.subplots_adjust(left=0.09, right=0.985, bottom=0.165, top=0.9)
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT / f"regimes.{suffix}", dpi=DPI)

    tokens_per_active_parameter = (points.tokens / points.active_params).to_numpy(float)
    ladder_law_at_anchors = np.array([ladder_fit.loss(x) for x in np.log10(compute)])
    summary = {
        "metric": "uncheatable_macro_bpb at 80% of training",
        "tokens_per_active_parameter_at_80pct": dict(
            zip(points.model, tokens_per_active_parameter.tolist(), strict=True)
        ),
        "anchors_above_ladder_law": dict(zip(anchors.model, (loss - ladder_law_at_anchors).tolist(), strict=True)),
        "measured": float(target.uncheatable_macro_bpb),
        "ladder_law_at_target": ladder_at_target,
        "anchor_laws_at_target": {
            f"{floor:.3f}": float(floor_law(compute, loss, floor, target.flops))
            for floor in (0.0, 0.1, 0.2, 0.3, 0.4, floor_high)
        },
        "anchor_exact_floor": floor_high,
    }
    (OUTPUT / "regimes_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
