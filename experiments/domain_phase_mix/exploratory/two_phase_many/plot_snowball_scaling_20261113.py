# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Draft figure for the paper's large-scale validation: the Snowball mixture's ladders and the 67B run's forecast.

Left: Uncheatable BPB of the optimized two-phase mixture and of proportional mixing at four matched-compute scales
(issue #6757; values from the public tracker page). Right: the three forecast anchors trained with the same mixture,
the scaling law fitted to them before the run (issue #6044, fixed floor of 1.4 nats per token), and the 67B run's
measured Paloma loss at the forecast point.

Run from the repository root:
    uv run --offline --no-sync python -m \
        experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_scaling_20261113
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

from experiments.domain_phase_mix.exploratory.two_phase_many.compute_equivalence_20260915 import (
    equivalences,
    fit_baseline,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_scaling_curves_placeholder_20260905 import (
    DPI,
    GRID,
    INK,
    MARINER_COLOR,
    PAPER,
    PLOT_STYLE,
    PROPORTIONAL_COLOR,
)

OUTPUT = Path(__file__).resolve().parent / "reference_outputs" / "snowball_scaling_20261113"
MIXTURE_COLOR = MARINER_COLOR
FORECAST_FLOOR = 1.4  # nats per token, fixed in the preregistered fit of 2026-06-27
FORECAST_FLOORS_REPORTED = (1.3, 1.4, 1.5, 1.6)
FIGSIZE = (5.5, 2.15)
LABEL_FONTSIZE = 6.3
LABEL_BACKGROUND = {"boxstyle": "square,pad=0.1", "facecolor": PAPER, "edgecolor": "none"}
EXTRAPOLATION_STYLE = (0, (1.2, 1.6))
LADDER_TAIL_DECADES = 0.45


def compute_label(value: float) -> str:
    exponent = int(np.floor(np.log10(value)))
    return f"{value / 10**exponent:.0f}e{exponent}"


def size_label(parameters: float) -> str:
    return f"{parameters / 1e9:.1f}B" if parameters < 1e10 else f"{parameters / 1e9:.0f}B"


def fixed_floor_law(compute: np.ndarray, loss: np.ndarray, floor: float) -> tuple[float, float]:
    """Amplitude and exponent of ``L = floor + A C^-alpha`` by least squares in log space."""
    slope, intercept = np.polyfit(np.log(compute), np.log(loss - floor), 1)
    return float(np.exp(intercept)), float(-slope)


def style_axis(axis: plt.Axes, y_ticks: list[float], x_ticks: list[float]) -> None:
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.xaxis.set_major_locator(FixedLocator(x_ticks))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_xticklabels([compute_label(tick) for tick in x_ticks])
    axis.yaxis.set_major_locator(FixedLocator(y_ticks))
    axis.yaxis.set_minor_locator(NullLocator())
    decimals = max(len(f"{tick:g}".partition(".")[2]) for tick in y_ticks)
    axis.set_yticklabels([f"{tick:.{decimals}f}" for tick in y_ticks])
    for tick in y_ticks:
        axis.axhline(tick, color=GRID, alpha=0.72, linewidth=0.7, linestyle=(0, (3.2, 2.4)), zorder=0)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(INK)
        axis.spines[side].set_linewidth(1.0)
    axis.tick_params(colors=INK, width=1.0, labelsize=8)


def draw_ladders(axis: plt.Axes, ladder: pd.DataFrame) -> dict:
    curves = {
        arm: dict(zip(rows.flops, rows.uncheatable_macro_bpb, strict=True))
        for arm, rows in ladder.groupby("arm")
        if arm in ("mixture", "proportional")
    }
    return draw_ladder_panel(
        axis,
        curves,
        title="Matched-compute ladders",
        y_label="Uncheatable BPB",
        y_ticks=[0.75, 0.8, 0.9, 1.0],
        y_limits=(0.705, 1.03),
    )


def draw_ladder_panel(
    axis: plt.Axes,
    curves: dict[str, dict[float, float]],
    *,
    title: str,
    y_label: str,
    y_ticks: list[float],
    y_limits: tuple[float, float],
) -> dict:
    """Mixture and proportional ladders with fitted laws and the mixture's compute multiples."""
    fits = {arm: fit_baseline(title, arm, curve) for arm, curve in curves.items()}
    multiples = equivalences(fits["proportional"], curves["mixture"])
    assert len(multiples) == 4 and all(fit.form == "power" for fit in fits.values())
    colors = {"proportional": PROPORTIONAL_COLOR, "mixture": MIXTURE_COLOR}
    for arm in ("proportional", "mixture"):
        fit, color = fits[arm], colors[arm]
        inside = np.linspace(fit.log_compute_min, fit.log_compute_max, 200)
        tail = np.linspace(fit.log_compute_max, fit.log_compute_max + LADDER_TAIL_DECADES, 60)
        axis.plot(10**inside, [fit.loss(x) for x in inside], color=color, linewidth=1.3, zorder=2)
        axis.plot(
            10**tail, [fit.loss(x) for x in tail], color=color, linewidth=1.1, linestyle=EXTRAPOLATION_STYLE, zorder=2
        )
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
    for row in multiples:
        axis.plot(
            [row.mariner_compute, row.baseline_compute_to_match],
            [row.mariner_loss, row.mariner_loss],
            color=PROPORTIONAL_COLOR,
            linewidth=0.9,
            zorder=3,
            solid_capstyle="butt",
        )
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
    x_ticks = sorted(curves["mixture"])
    style_axis(axis, y_ticks, x_ticks)
    axis.set_xlim(x_ticks[0] / 2.6, 10 ** (fits["mixture"].log_compute_max + LADDER_TAIL_DECADES))
    axis.set_ylim(*y_limits)
    axis.set_ylabel(y_label, color=INK, fontsize=8)
    axis.set_title(title, loc="left", fontsize=8, fontweight="bold", color=INK)
    return {
        "fits": {arm: fit.parameters | {"rmse": fit.rmse} for arm, fit in fits.items()},
        "multiples": [
            {
                "compute": row.mariner_compute,
                "mixture_bpb": row.mariner_loss,
                "multiplier": row.multiplier,
                "extrapolated": row.extrapolated,
            }
            for row in multiples
        ],
        "bpb_gap": {compute_label(c): curves["proportional"][c] - curves["mixture"][c] for c in x_ticks},
    }


def draw_forecast(axis: plt.Axes, points: pd.DataFrame) -> dict:
    anchors, target = points[points.role == "anchor"], points[points.role == "target"].iloc[0]
    compute, loss = anchors.flops.to_numpy(float), anchors.paloma_macro_loss.to_numpy(float)
    amplitude, exponent = fixed_floor_law(compute, loss, FORECAST_FLOOR)

    def law(c: np.ndarray | float) -> np.ndarray | float:
        return FORECAST_FLOOR + amplitude * np.asarray(c, dtype=float) ** (-exponent)

    predicted = float(law(target.flops))
    inside = np.geomspace(compute.min(), compute.max(), 200)
    beyond = np.geomspace(compute.max(), target.flops, 200)
    axis.plot(inside, law(inside), color=MIXTURE_COLOR, linewidth=1.3, zorder=2)
    axis.plot(beyond, law(beyond), color=MIXTURE_COLOR, linewidth=1.1, linestyle=EXTRAPOLATION_STYLE, zorder=2)
    axis.plot(
        compute,
        loss,
        linestyle="none",
        marker="o",
        markersize=3.2,
        color=MIXTURE_COLOR,
        markeredgecolor="white",
        zorder=4,
    )
    axis.plot(
        [target.flops],
        [target.paloma_macro_loss],
        linestyle="none",
        marker="*",
        markersize=7.5,
        color=MIXTURE_COLOR,
        markeredgecolor=INK,
        markeredgewidth=0.7,
        zorder=5,
    )
    for row in anchors.itertuples():
        axis.annotate(
            size_label(row.total_params + row.embedding_params),
            (row.flops, row.paloma_macro_loss),
            xytext=(4, 3),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=LABEL_FONTSIZE,
            color=INK,
        )
    axis.text(
        0.985,
        0.955,
        f"{size_label(target.total_params + target.embedding_params)} model at {target.tokens / 1e12:.0f}T tokens\n"
        f"forecast {predicted:.3f}\nmeasured {target.paloma_macro_loss:.3f}",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=LABEL_FONTSIZE,
        color=INK,
        linespacing=1.3,
        bbox=LABEL_BACKGROUND,
        zorder=6,
    )
    x_ticks = [*compute.tolist(), float(target.flops)]
    style_axis(axis, [2.25, 2.5, 2.75, 3.0, 3.25], x_ticks)
    axis.set_xlim(compute.min() / 2.6, target.flops * 2.6)
    axis.set_ylim(2.17, 3.36)
    axis.set_ylabel("Paloma loss (nats per token)", color=INK, fontsize=8)
    axis.set_title("Forecast of the 67B run", loc="left", fontsize=8, fontweight="bold", color=INK)
    sensitivity = {}
    for floor in FORECAST_FLOORS_REPORTED:
        a, alpha = fixed_floor_law(compute, loss, floor)
        sensitivity[str(floor)] = float(floor + a * target.flops ** (-alpha))
    return {
        "floor": FORECAST_FLOOR,
        "amplitude": amplitude,
        "exponent": exponent,
        "predicted": predicted,
        "measured": float(target.paloma_macro_loss),
        "error": float(target.paloma_macro_loss) - predicted,
        "relative_error": float(target.paloma_macro_loss) / predicted - 1,
        "compute_beyond_largest_anchor": float(target.flops / compute.max()),
        "predicted_by_floor": sensitivity,
    }


def main() -> None:
    plt.rcParams.update(PLOT_STYLE)
    ladder = pd.read_csv(OUTPUT / "ladder_uncheatable_bpb.csv")
    points = pd.read_csv(OUTPUT / "forecast_points.csv")
    figure, (left, right) = plt.subplots(1, 2, figsize=FIGSIZE)
    summary = {"ladders": draw_ladders(left, ladder), "forecast": draw_forecast(right, points)}
    figure.supxlabel("Training compute (FLOPs; log scale)", fontsize=8, color=INK, y=0.0)
    handles = [
        Line2D(
            [],
            [],
            label="Proportional",
            color=PROPORTIONAL_COLOR,
            marker="o",
            markersize=3.2,
            markeredgecolor="white",
            linewidth=1.3,
        ),
        Line2D(
            [],
            [],
            label="Optimized mixture",
            color=MIXTURE_COLOR,
            marker="o",
            markersize=3.2,
            markeredgecolor="white",
            linewidth=1.3,
        ),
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
        fontsize=6.3,
        handlelength=1.6,
        columnspacing=1.2,
        bbox_to_anchor=(0.5, 1.0),
        labelcolor=INK,
    )
    figure.subplots_adjust(left=0.085, right=0.99, bottom=0.17, top=0.83, wspace=0.3)
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT / f"figure.{suffix}", dpi=DPI)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
