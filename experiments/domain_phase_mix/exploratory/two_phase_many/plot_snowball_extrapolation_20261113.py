# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Preview: both Snowball ladders extrapolated to the 67B run's compute, with the counterfactual for proportional.

Two estimates of proportional mixing at the 67B run's compute are drawn, because the four ladder scales do not
determine the law's form: the proportional ladder's own fitted law (the paper's form, one floor per arm), and one
shared law in which the mixture is a constant multiple of compute.

Run from the repository root:
    uv run --offline --no-sync python -m \
        experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_extrapolation_20261113
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.optimize import least_squares
from scipy.stats import t as student_t

from experiments.domain_phase_mix.exploratory.two_phase_many.compute_equivalence_20260915 import (
    COMPUTE_UNIT,
    BaselineFit,
    fit_baseline,
)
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
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_scaling_20261113 import (
    EXTRAPOLATION_STYLE,
    LABEL_FONTSIZE,
    MIXTURE_COLOR,
    OUTPUT,
    style_axis,
)

ARMS = ("proportional", "mixture")
COLORS = {"proportional": PROPORTIONAL_COLOR, "mixture": MIXTURE_COLOR}
ARM_LABELS = {"proportional": "Proportional", "mixture": "Optimized mixture"}
SHARED_LAW_KEYS = ("floor", "amplitude", "exponent")
# task, panel title, y ticks, y limits
TASK_PANELS: tuple[tuple[str, str, list[float], tuple[float, float]], ...] = (
    ("logprob_humaneval_10shot", "HumanEval, 10-shot", [0.15, 0.2, 0.3, 0.4, 0.5, 0.7], (0.13, 0.76)),
    ("logprob_gsm8k_5shot", "GSM8K, 5-shot", [0.15, 0.2, 0.3, 0.5, 0.7, 1.0], (0.13, 1.17)),
)
COMPUTE_AT_8T = 1.19e23  # issue #6044: compute at step 127,500, the forecast point
TOKENS_AT_8T, TOKENS_FINAL = 8.02e12, 9.97e12
MAIN_RUN, FINAL_RUN = "resume15k_v2", "cooldown_step141k"
FORECAST_STEP = 127_500
FIXED_FLOORS = (0.0, 0.2, 0.3, 0.4)
FIGSIZE = (5.5, 2.5)


def shared_law(compute: np.ndarray | float, floor: float, amplitude: float, exponent: float) -> np.ndarray:
    return floor + amplitude * (np.asarray(compute, dtype=float) / COMPUTE_UNIT) ** (-exponent)


def constant_multiple_fit(curves: dict[str, dict[float, float]]) -> dict:
    """Fit ``L = E + A (m_arm C)^-alpha`` to both arms, with m = 1 for proportional."""

    def residuals(theta: np.ndarray) -> np.ndarray:
        floor, amplitude, exponent, log_multiple = theta
        parts = []
        for arm, shift in (("proportional", 0.0), ("mixture", log_multiple)):
            compute = np.array(sorted(curves[arm]))
            loss = np.array([curves[arm][c] for c in compute])
            parts.append(shared_law(np.exp(shift) * compute, floor, amplitude, exponent) - loss)
        return np.concatenate(parts)

    solution = least_squares(residuals, [0.34, 0.6, 0.11, 0.2], bounds=([0, 0, 0.01, -3], [2, 5, 2, 3]))
    dof = solution.fun.size - solution.x.size
    covariance = float(solution.fun @ solution.fun) / dof * np.linalg.inv(solution.jac.T @ solution.jac)
    half_width = float(student_t.ppf(0.975, dof) * np.sqrt(covariance[3, 3]))
    floor, amplitude, exponent, log_multiple = (float(v) for v in solution.x)
    return {
        "floor": floor,
        "amplitude": amplitude,
        "exponent": exponent,
        "multiple": float(np.exp(log_multiple)),
        "multiple_ci95": [float(np.exp(log_multiple - half_width)), float(np.exp(log_multiple + half_width))],
        "rmse": float(np.sqrt(np.mean(solution.fun**2))),
        "dof": int(dof),
    }


def sensitivity(curves: dict[str, dict[float, float]], compute: float) -> dict:
    """Mixture minus proportional at ``compute`` when a scale is dropped or a common floor is fixed."""
    scales = sorted(curves["mixture"])
    by_arm = {arm: drop_one_scale(curves[arm], compute) for arm in ARMS}
    dropped = {scale: by_arm["mixture"][scale] - by_arm["proportional"][scale] for scale in by_arm["mixture"]}
    fixed = {}
    for floor in FIXED_FLOORS:
        values = {}
        for arm in ARMS:
            c = np.array(scales)
            loss = np.array([curves[arm][x] for x in scales])
            slope, intercept = np.polyfit(np.log(c / COMPUTE_UNIT), np.log(loss - floor), 1)
            values[arm] = floor + np.exp(intercept) * (compute / COMPUTE_UNIT) ** slope
        fixed[str(floor)] = float(values["mixture"] - values["proportional"])
    return {"drop_one_scale": dropped, "common_fixed_floor": fixed}


def fit_three_points(curve: dict[float, float]) -> tuple[float, float, float]:
    """The free-floor law through three points, which it interpolates exactly."""
    compute = np.array(sorted(curve))
    loss = np.array([curve[c] for c in compute])

    def residuals(theta: np.ndarray) -> np.ndarray:
        return shared_law(compute, *theta) - loss

    solution = least_squares(residuals, [0.4, 0.5, 0.12], bounds=([0, 0, 0.01], [2, 5, 2]))
    floor, amplitude, exponent = (float(v) for v in solution.x)
    return floor, amplitude, exponent


def crossing_compute(fits: dict[str, BaselineFit]) -> float | None:
    grid = np.linspace(fits["mixture"].log_compute_max, 25.0, 5000)
    above = np.array([fits["mixture"].loss(x) - fits["proportional"].loss(x) for x in grid]) > 0
    return float(10 ** grid[np.argmax(above)]) if above.any() else None


def drop_one_scale(curve: dict[float, float], compute: float) -> dict[str, float]:
    """The free-floor law's value at ``compute`` when each ladder scale in turn is left out of the fit."""
    return {
        f"{scale:.3g}": float(shared_law(compute, *fit_three_points({c: v for c, v in curve.items() if c != scale})))
        for scale in sorted(curve)
    }


def draw_measured_panel(
    axis: plt.Axes,
    curves: dict[str, dict[float, float]],
    compute_final: float,
    measured: float,
    *,
    title: str,
    y_ticks: list[float],
    y_limits: tuple[float, float],
    x_ticks: list[float],
    legend_loc: str,
) -> dict:
    """Both ladders with their own laws extended to the 67B run's compute, and the run's measured value."""
    fits = {arm: fit_baseline(title, arm, curves[arm]) for arm in ARMS}
    own_law = {arm: float(fits[arm].loss(np.log10(compute_final))) for arm in ARMS}
    handles = []
    for arm in ARMS:
        fit, color = fits[arm], COLORS[arm]
        inside = np.linspace(fit.log_compute_min, fit.log_compute_max, 200)
        beyond = np.linspace(fit.log_compute_max, np.log10(compute_final), 300)
        axis.plot(10**inside, [fit.loss(x) for x in inside], color=color, linewidth=1.3, zorder=2)
        axis.plot(10**beyond, [fit.loss(x) for x in beyond], color=color, linewidth=1.1, linestyle=EXTRAPOLATION_STYLE)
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
        axis.plot(
            [compute_final],
            [own_law[arm]],
            linestyle="none",
            marker="o",
            markersize=4.2,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.0,
            zorder=5,
        )
        handles.append(
            Line2D(
                [],
                [],
                label=f"{ARM_LABELS[arm]}, own law: {own_law[arm]:.3f}",
                color=color,
                marker="o",
                markersize=3.2,
                markeredgecolor="white",
                linewidth=1.3,
            )
        )
    star = {"marker": "*", "markersize": 7.5, "markeredgecolor": INK, "markeredgewidth": 0.7, "linestyle": "none"}
    axis.plot([compute_final], [measured], color=MIXTURE_COLOR, zorder=6, **star)
    handles.append(Line2D([], [], label=f"67B run, measured: {measured:.3f}", color=MIXTURE_COLOR, **star))
    axis.legend(
        handles=handles,
        loc=legend_loc,
        frameon=False,
        fontsize=LABEL_FONTSIZE,
        handlelength=1.6,
        labelcolor=INK,
        borderaxespad=0.2,
    )
    style_axis(axis, y_ticks, x_ticks)
    axis.set_xlim(min(curves["mixture"]) / 2.6, compute_final * 2.6)
    axis.set_ylim(*y_limits)
    axis.set_title(title, loc="left", fontsize=8, fontweight="bold", color=INK)
    return {
        "measured": measured,
        "own_law": {
            arm: (
                fits[arm].parameters
                | {
                    "rmse": fits[arm].rmse,
                    "final": own_law[arm],
                    "drop_one_scale_final": drop_one_scale(curves[arm], compute_final),
                }
            )
            for arm in ARMS
        },
        "mixture_own_law_minus_measured": own_law["mixture"] - measured,
        "own_laws_cross_at": crossing_compute(fits),
    }


def write_target_extrapolations(compute_final: float) -> dict:
    """The optimized target's ladders extended to the 67B run's compute, with the run's measured values."""
    measured = json.loads((OUTPUT / "snowball_target_summary.json").read_text())
    values = pd.read_csv(OUTPUT / "ladder_task_values.csv")
    values = values[values.metric == "bpb"]
    curves = task_curves(values, list(TARGET_TASKS))
    scales = sorted(curves["mixture"])

    figure, axis = plt.subplots(figsize=FIGSIZE)
    summary = draw_measured_panel(
        axis,
        curves,
        compute_final,
        measured["target_mean_bpb"],
        title="Optimized target (code and math), extrapolated",
        y_ticks=[0.15, 0.2, 0.3, 0.4, 0.6, 0.9],
        y_limits=(0.125, 0.97),
        x_ticks=[*scales, compute_final],
        legend_loc="upper right",
    )
    axis.set_ylabel("Mean BPB", color=INK, fontsize=8)
    axis.set_xlabel("Training compute (FLOPs; log scale)", color=INK, fontsize=8)
    figure.subplots_adjust(left=0.09, right=0.985, bottom=0.17, top=0.9)
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT / f"extrapolation_target.{suffix}", dpi=DPI)

    figure, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    tasks = {}
    for axis, (task, title, y_ticks, y_limits) in zip(axes, TASK_PANELS, strict=True):
        tasks[task] = draw_measured_panel(
            axis,
            task_curves(values, [task]),
            compute_final,
            measured["tasks"][task]["bpb"],
            title=title,
            y_ticks=y_ticks,
            y_limits=y_limits,
            x_ticks=[scales[0], scales[-1], compute_final],
            legend_loc="lower left",
        ) | {"measured_ci95": measured["tasks"][task]["bpb_ci95"]}
        axis.set_ylabel("BPB", color=INK, fontsize=8)
    figure.supxlabel("Training compute (FLOPs; log scale)", fontsize=8, color=INK, y=0.0)
    figure.subplots_adjust(left=0.085, right=0.99, bottom=0.17, top=0.9, wspace=0.3)
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT / f"extrapolation_target_tasks.{suffix}", dpi=DPI)

    shared = constant_multiple_fit(curves)
    shared_final = float(shared_law(shared["multiple"] * compute_final, *(shared[k] for k in SHARED_LAW_KEYS)))
    return summary | {
        "measured_ci95": measured["target_mean_bpb_ci95"],
        "constant_multiple": shared | {"mixture_final": shared_final},
        "tasks": tasks,
    }


def main() -> None:
    plt.rcParams.update(PLOT_STYLE)
    ladder = pd.read_csv(OUTPUT / "ladder_uncheatable_bpb.csv")
    history = pd.read_csv(OUTPUT / "eval_history.csv")
    curves = {
        arm: dict(zip(rows.flops, rows.uncheatable_macro_bpb, strict=True))
        for arm, rows in ladder.groupby("arm")
        if arm in ARMS
    }
    fits = {arm: fit_baseline("uncheatable", arm, curves[arm]) for arm in ARMS}
    shared = constant_multiple_fit(curves)
    compute_final = COMPUTE_AT_8T * TOKENS_FINAL / TOKENS_AT_8T
    main_run = history[history.run.str.contains(MAIN_RUN)]
    final_run = history[history.run.str.contains(FINAL_RUN)]
    measured_8t = float(main_run.loc[main_run.step == FORECAST_STEP, "uncheatable_macro_bpb"].iloc[0])
    measured_final = float(final_run.loc[final_run.step == final_run.step.max(), "uncheatable_macro_bpb"].iloc[0])
    own_law = {arm: float(fits[arm].loss(np.log10(compute_final))) for arm in ARMS}
    multiple_shift = shared["multiple"] ** shared["exponent"]
    constant_multiple_estimate = shared["floor"] + (measured_final - shared["floor"]) * multiple_shift

    figure, axis = plt.subplots(figsize=FIGSIZE)
    for arm in ARMS:
        fit, color = fits[arm], COLORS[arm]
        inside = np.linspace(fit.log_compute_min, fit.log_compute_max, 200)
        beyond = np.linspace(fit.log_compute_max, np.log10(compute_final), 300)
        axis.plot(10**inside, [fit.loss(x) for x in inside], color=color, linewidth=1.3, zorder=2)
        axis.plot(10**beyond, [fit.loss(x) for x in beyond], color=color, linewidth=1.1, linestyle=EXTRAPOLATION_STYLE)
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
    axis.plot(
        [compute_final],
        [own_law["proportional"]],
        linestyle="none",
        marker="o",
        markersize=4.2,
        markerfacecolor="white",
        markeredgecolor=PROPORTIONAL_COLOR,
        markeredgewidth=1.0,
        zorder=5,
    )
    axis.plot(
        [compute_final],
        [constant_multiple_estimate],
        linestyle="none",
        marker="D",
        markersize=3.8,
        markerfacecolor="white",
        markeredgecolor=PROPORTIONAL_COLOR,
        markeredgewidth=1.0,
        zorder=5,
    )
    axis.plot(
        [compute_final],
        [measured_final],
        linestyle="none",
        marker="*",
        markersize=7.5,
        color=MIXTURE_COLOR,
        markeredgecolor=INK,
        markeredgewidth=0.7,
        zorder=6,
    )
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
            label=f"67B run, measured: {measured_final:.3f}",
            color=MIXTURE_COLOR,
            marker="*",
            markersize=7.5,
            markeredgecolor=INK,
            markeredgewidth=0.7,
            linestyle="none",
        ),
        Line2D(
            [],
            [],
            label=f"Proportional, shared law ({shared['multiple']:.2f}\N{MULTIPLICATION SIGN} compute): "
            f"{constant_multiple_estimate:.3f}",
            marker="D",
            markersize=3.8,
            markerfacecolor="white",
            markeredgecolor=PROPORTIONAL_COLOR,
            markeredgewidth=1.0,
            linestyle="none",
        ),
        Line2D(
            [],
            [],
            label=f"Proportional, own law: {own_law['proportional']:.3f}",
            marker="o",
            markersize=4.2,
            markerfacecolor="white",
            markeredgecolor=PROPORTIONAL_COLOR,
            markeredgewidth=1.0,
            linestyle="none",
        ),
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
    x_ticks = [*sorted(curves["mixture"]), compute_final]
    style_axis(axis, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], x_ticks)
    axis.set_xlim(x_ticks[0] / 2.6, compute_final * 2.6)
    axis.set_ylim(0.47, 1.04)
    axis.set_ylabel("Uncheatable BPB", color=INK, fontsize=8)
    axis.set_xlabel("Training compute (FLOPs; log scale)", color=INK, fontsize=8)
    axis.set_title("Ladders extrapolated to the 67B run", loc="left", fontsize=8, fontweight="bold", color=INK)
    figure.subplots_adjust(left=0.09, right=0.985, bottom=0.17, top=0.9)
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT / f"extrapolation.{suffix}", dpi=DPI)

    summary = {
        "compute": {"at_8T_tokens": COMPUTE_AT_8T, "final": compute_final},
        "measured_uncheatable_bpb": {"at_8T_tokens": measured_8t, "final": measured_final},
        "own_law": {
            arm: (
                fits[arm].parameters
                | {
                    "at_8T_tokens": float(fits[arm].loss(np.log10(COMPUTE_AT_8T))),
                    "final": own_law[arm],
                    "drop_one_scale_final": drop_one_scale(curves[arm], compute_final),
                }
            )
            for arm in ARMS
        },
        "own_law_gap_final": own_law["mixture"] - own_law["proportional"],
        "own_laws_cross_at": crossing_compute(fits),
        "sensitivity_of_gap_at_8T_tokens": sensitivity(curves, COMPUTE_AT_8T),
        "constant_multiple": shared | {"proportional_estimate_final": float(constant_multiple_estimate)},
    }
    summary["target"] = write_target_extrapolations(compute_final)
    (OUTPUT / "extrapolation_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
