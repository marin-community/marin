# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Draft figure: Uncheatable BPB of both ladders with one curve shape, extended to the 67B run.

The law is fitted to the curated mixture's ladder, the arm the 67B run belongs to and can test. Proportional mixing
is drawn as the same law at a constant compute multiple, fitted to its four ladder points, which is the paper's
compute-multiple convention. Four points per arm do not fix a separate floor for each arm: fitting one gives
proportional a lower floor and makes the two curves cross near 3e20 FLOPs, so the summary also records the 67B-scale
values under the other fits.

Run from the repository root:
    uv run --offline --no-sync python -m \
        experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_uncheatable_multiple_20261114
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.optimize import least_squares
from scipy.stats import t as student_t

from experiments.domain_phase_mix.exploratory.two_phase_many.compute_equivalence_20260915 import fit_baseline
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
    constant_multiple_fit,
    shared_law,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_scaling_20261113 import (
    EXTRAPOLATION_STYLE,
    LABEL_BACKGROUND,
    LABEL_FONTSIZE,
    MIXTURE_COLOR,
    OUTPUT,
    style_axis,
)

FIGSIZE = (5.5, 2.6)
MEASURED_AT_4K_CONTEXT = 0.5395  # W&B moe_67b_a2b_d2560_step156k_eval_seq4096_full, 2026-10-15


def main() -> None:
    plt.rcParams.update(PLOT_STYLE)
    compute_final = COMPUTE_AT_8T * TOKENS_FINAL / TOKENS_AT_8T
    ladder = pd.read_csv(OUTPUT / "ladder_uncheatable_bpb.csv")
    curves = {
        arm: dict(zip(rows.flops, rows.uncheatable_macro_bpb, strict=True))
        for arm, rows in ladder.groupby("arm")
        if arm in ("mixture", "proportional")
    }
    history = pd.read_csv(OUTPUT / "eval_history.csv")
    final_run = history[history.run.str.contains(FINAL_RUN)]
    measured = float(final_run.loc[final_run.step == final_run.step.max(), "uncheatable_macro_bpb"].iloc[0])

    scales = np.array(sorted(curves["mixture"]))
    proportional = np.array([curves["proportional"][c] for c in scales])
    curated_fit = fit_baseline("uncheatable", "mixture", curves["mixture"])
    shape = (curated_fit.parameters["E"], curated_fit.parameters["A"], curated_fit.parameters["alpha"])

    def residuals(theta: np.ndarray) -> np.ndarray:
        return shared_law(scales / np.exp(theta[0]), *shape) - proportional

    solution = least_squares(residuals, [0.2])
    dof = len(scales) - 1
    spread = float(np.sqrt(solution.fun @ solution.fun / dof / (solution.jac.T @ solution.jac)[0, 0]))
    half_width = float(student_t.ppf(0.975, dof)) * spread
    multiple = float(np.exp(solution.x[0]))
    multiple_ci = [float(np.exp(solution.x[0] - half_width)), float(np.exp(solution.x[0] + half_width))]

    def curated(compute: np.ndarray | float) -> np.ndarray:
        return shared_law(compute, *shape)

    def proportional_law(compute: np.ndarray | float) -> np.ndarray:
        return shared_law(np.asarray(compute, dtype=float) / multiple, *shape)

    figure, axis = plt.subplots(figsize=FIGSIZE)
    inset = axis.inset_axes((0.63, 0.36, 0.34, 0.4))
    inside = np.geomspace(scales.min(), scales.max(), 200)
    beyond = np.geomspace(scales.max(), compute_final, 300)
    near = np.geomspace(compute_final / 4, compute_final * 1.6, 100)
    star = {"marker": "*", "markersize": 7.5, "markeredgecolor": INK, "markeredgewidth": 0.7, "linestyle": "none"}
    for law, color, arm in ((proportional_law, PROPORTIONAL_COLOR, "proportional"), (curated, MIXTURE_COLOR, "mixture")):
        axis.plot(inside, law(inside), color=color, linewidth=1.3, zorder=2)
        axis.plot(beyond, law(beyond), color=color, linewidth=1.1, linestyle=EXTRAPOLATION_STYLE, zorder=2)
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
        inset.plot(near, law(near), color=color, linewidth=1.1, linestyle=EXTRAPOLATION_STYLE)
    for panel in (axis, inset):
        panel.plot([compute_final], [measured], color=MIXTURE_COLOR, zorder=6, **star)

    predicted, counterfactual = float(curated(compute_final)), float(proportional_law(compute_final))
    inset.set_xscale("log")
    inset.set_xlim(near.min(), near.max())
    inset.set_ylim(0.524, 0.556)
    inset.set_xticks([])
    inset.minorticks_off()
    inset.set_yticks([0.53, 0.54, 0.55])
    inset.tick_params(colors=INK, width=0.8, labelsize=LABEL_FONTSIZE, length=2)
    for side in inset.spines.values():
        side.set_color(INK)
        side.set_linewidth(0.8)
    inset.set_title("At the 67B run's compute", fontsize=LABEL_FONTSIZE, color=INK, pad=2)
    axis.text(
        0.985,
        0.955,
        f"proportional {counterfactual:.3f}\ncurated law {predicted:.3f}\nmeasured {measured:.3f}",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=LABEL_FONTSIZE,
        color=INK,
        linespacing=1.3,
        bbox=LABEL_BACKGROUND,
        zorder=6,
    )
    axis.text(
        0.05,
        0.08,
        f"Proportional needs {multiple:.2f}\N{MULTIPLICATION SIGN} the compute",
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=LABEL_FONTSIZE,
        fontweight="bold",
        color=PROPORTIONAL_COLOR,
    )
    line = {"marker": "o", "markersize": 3.2, "markeredgecolor": "white", "linewidth": 1.3}
    handles = [
        Line2D([], [], label="Proportional", color=PROPORTIONAL_COLOR, **line),
        Line2D([], [], label="Curated mixture", color=MIXTURE_COLOR, **line),
        Line2D([], [], label="Measured 67B run", color=MIXTURE_COLOR, **star),
    ]
    axis.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.38, 1.0),
        frameon=False,
        fontsize=LABEL_FONTSIZE,
        handlelength=1.6,
        labelcolor=INK,
        borderaxespad=0.2,
    )
    style_axis(axis, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], [*scales.tolist(), compute_final])
    axis.set_xlim(scales.min() / 2.6, compute_final * 2.6)
    axis.set_ylim(0.48, 1.04)
    axis.set_ylabel("Uncheatable BPB", color=INK, fontsize=8)
    axis.set_xlabel("Training compute (FLOPs; log scale)", color=INK, fontsize=8)
    figure.subplots_adjust(left=0.09, right=0.985, bottom=0.165, top=0.96)
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT / f"uncheatable_multiple.{suffix}", dpi=DPI)

    own = fit_baseline("uncheatable", "proportional", curves["proportional"])
    pooled = constant_multiple_fit(curves)
    pooled_shape = (pooled["floor"], pooled["amplitude"], pooled["exponent"])
    summary = {
        "compute": compute_final,
        "measured": measured,
        "measured_at_4k_context": MEASURED_AT_4K_CONTEXT,
        "curated_shape": {
            "multiple": multiple,
            "multiple_ci95": multiple_ci,
            "proportional_rmse": float(np.sqrt(np.mean(solution.fun**2))),
            "curated": predicted,
            "proportional": counterfactual,
        },
        "other_fits": {
            "separate_floors": {"curated": predicted, "proportional": float(own.loss(np.log10(compute_final)))},
            "pooled_shape": {
                "multiple": pooled["multiple"],
                "curated": float(shared_law(pooled["multiple"] * compute_final, *pooled_shape)),
                "proportional": float(shared_law(compute_final, *pooled_shape)),
            },
        },
        "curated_below_proportional_at_ladder_scales": [
            float(1 - curves["mixture"][c] / curves["proportional"][c]) for c in scales
        ],
    }
    (OUTPUT / "uncheatable_multiple_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
