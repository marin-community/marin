# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Power-law forecasts of the large models' AgenticBPB from their small-model ladders (scratch).

Two families (Mix25 rungs -> Mochi, Snowflake rungs -> Snowball), two stages each (context-extended base, SFT), and
two x axes (total parameters from the export weights in param_counts.jsonl, cumulative training FLOPs from
exact_flops.csv). Each target is forecast from every rung of its stage by least squares of log BPB on log x. The
session bootstrap is paired: one set of resampled sessions gives the rung values, the fit, the forecast and the
observed target, so the relative-error interval accounts for the shared sessions.

Usage: python -m scratch_bpb.final_forecasts <tables dir> <plots dir>
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scratch_bpb import analyze

METRIC = "bpb_tool_args"
AXES = {"parameters": "total parameters", "flops": "cumulative training FLOPs"}
# label -> (model in param_counts.jsonl, (model, phase) in exact_flops.csv)
POINTS = {
    **{f"mix25_lce_{r}": (f"lce_{r}", (f"mix25-{r}", "lce65k")) for r in analyze.RUNGS},
    **{f"mix25_sft_{r}": (f"sft_{r}", (f"mix25-{r}", "sft")) for r in analyze.RUNGS},
    "mochi_base": ("mochi_base", ("mochi-base", "LCE 65K")),
    "mochi_sft": ("mochi_sft", ("mochi-sft", "SFT")),
    **{f"snowflake_base_{r}": (f"sf_base_{r}", (f"snowflake-{r}", "LCE 262K")) for r in ("d512", "d768", "d1024")},
    **{f"snowflake_sft_{r}": (f"sf_sft_{r}", (f"snowflake-{r}", "SFT")) for r in ("d512", "d768")},
    "snowball_base": ("snowball_base", ("snowball-base", "LCE 262K (qk1.75 skew8)")),
    "snowball_sft": ("snowball_sft", ("snowball-sft-10.05", "SFT")),
}


@dataclass(frozen=True)
class Stage:
    name: str
    rungs: tuple[str, ...]
    target: str
    target_name: str
    color: str


FAMILIES = {
    "Mix25 → Mochi": (
        Stage("LCE 65K", tuple(f"mix25_lce_{r}" for r in analyze.RUNGS), "mochi_base", "Mochi base", analyze.GREEN),
        Stage("SFT", tuple(f"mix25_sft_{r}" for r in analyze.RUNGS), "mochi_sft", "Mochi-SFT", analyze.BLUE),
    ),
    "Snowflake → Snowball": (
        Stage(
            "LCE 262K",
            tuple(f"snowflake_base_{r}" for r in ("d512", "d768", "d1024")),
            "snowball_base",
            "Snowball base",
            analyze.GREEN,
        ),
        Stage(
            "SFT", tuple(f"snowflake_sft_{r}" for r in ("d512", "d768")), "snowball_sft", "Snowball SFT", analyze.BLUE
        ),
    ),
}
# Checks that leave the largest rung out; reported in the table, not drawn.
HELD_OUT = (
    Stage("LCE 65K", tuple(f"mix25_lce_{r}" for r in analyze.RUNGS[:3]), "mix25_lce_d1536", "Mix25 LCE d1536", ""),
    Stage("SFT", tuple(f"mix25_sft_{r}" for r in analyze.RUNGS[:3]), "mix25_sft_d1536", "Mix25 SFT d1536", ""),
    Stage(
        "LCE 262K",
        ("snowflake_base_d512", "snowflake_base_d768"),
        "snowflake_base_d1024",
        "Snowflake base d1024",
        "",
    ),
)


def coordinates(params_path: Path) -> dict[str, dict[str, float]]:
    params = {row["model"]: row["total"] for row in map(json.loads, params_path.read_text().splitlines())}
    flops = analyze.exact_flops().set_index(["model", "phase"]).cumulative_flops
    return {
        "parameters": {label: float(params[p]) for label, (p, _) in POINTS.items()},
        "flops": {label: float(flops[f]) for label, (_, f) in POINTS.items()},
    }


def power_fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Coefficients [2, draws] of log y = a + b log10 x; ``y`` is [draws, rungs]."""
    design = np.stack([np.ones_like(x), np.log10(x)], 1)
    return np.linalg.lstsq(design, np.log(y).T, rcond=None)[0]


def forecast(stage: Stage, samples: dict[str, np.ndarray], xs: dict[str, float]) -> dict:
    coef = power_fit(np.array([xs[r] for r in stage.rungs]), np.stack([samples[r] for r in stage.rungs], 1))
    predicted = np.exp(coef[0] + coef[1] * np.log10(xs[stage.target]))
    observed = samples[stage.target]
    error = predicted / observed - 1
    return {"coef": coef, "predicted": predicted, "observed": observed, "error": error}


def cell(samples: np.ndarray, pattern: str = "{:.4f}") -> str:
    point, lo, hi = analyze.interval(samples)
    return f"{pattern.format(point)} [{pattern.format(lo)}, {pattern.format(hi)}]"


def table(samples: dict[str, np.ndarray], coords: dict) -> pd.DataFrame:
    rows = []
    stages = [(family, s) for family, pair in FAMILIES.items() for s in pair]
    stages += [("held-out check", s) for s in HELD_OUT]
    for family, stage in stages:
        for axis in AXES:
            result = forecast(stage, samples, coords[axis])
            rows.append(
                {
                    "family": family,
                    "target": stage.target_name,
                    "axis": axis,
                    "fitted_rungs": " ".join(r.rsplit("_", 1)[-1] for r in stage.rungs),
                    "exponent": float(result["coef"][1][0] / np.log(10)),
                    "forecast": cell(result["predicted"]),
                    "observed": cell(result["observed"]),
                    "relative_error": cell(100 * result["error"], "{:+.1f}%"),
                }
            )
    return pd.DataFrame(rows)


def plot(samples: dict[str, np.ndarray], coords: dict, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))
    for row, (axis, axis_name) in enumerate(AXES.items()):
        xs = coords[axis]
        for column, (family, stages) in enumerate(FAMILIES.items()):
            ax = axes[row, column]
            for stage in stages:
                result = forecast(stage, samples, xs)
                rung_x = np.array([xs[r] for r in stage.rungs])
                target_x = xs[stage.target]
                for span, style in (((rung_x.min(), rung_x.max()), "-"), ((rung_x.max(), target_x), ":")):
                    grid = np.geomspace(*span, 60)
                    curves = np.exp(result["coef"][0][:, None] + result["coef"][1][:, None] * np.log10(grid)[None, :])
                    ax.plot(grid, curves[0], style, color=stage.color, lw=1.6)
                    ax.fill_between(
                        grid,
                        np.percentile(curves[1:], 2.5, axis=0),
                        np.percentile(curves[1:], 97.5, axis=0),
                        color=stage.color,
                        alpha=0.15,
                        lw=0,
                    )
                for rung in stage.rungs:
                    point, lo, hi = analyze.interval(samples[rung])
                    ax.errorbar(
                        xs[rung],
                        point,
                        yerr=[[point - lo], [hi - point]],
                        color=stage.color,
                        marker="o",
                        ms=7,
                        capsize=2,
                    )
                    ax.annotate(
                        rung.rsplit("_", 1)[-1],
                        (xs[rung], point),
                        textcoords="offset points",
                        xytext=(6, 5),
                        fontsize=8,
                        color=analyze.INK,
                    )
                point, lo, hi = analyze.interval(result["observed"])
                ax.errorbar(
                    target_x,
                    point,
                    yerr=[[point - lo], [hi - point]],
                    color=stage.color,
                    marker="*",
                    ms=15,
                    mec="white",
                    mew=0.8,
                    capsize=2,
                )
                ax.annotate(
                    stage.target_name,
                    (target_x, point),
                    textcoords="offset points",
                    xytext=(-8, 6),
                    ha="right",
                    fontsize=8,
                    color=analyze.INK,
                )
                ax.plot(target_x, result["predicted"][0], "D", color=stage.color, ms=8, mfc="none", mew=1.6)
                ax.plot([], [], "o", color=stage.color, ms=7, label=f"{stage.name} rungs")
            ax.plot([], [], "-", color=analyze.MUTED, lw=1.6, label="power-law fit over the rungs")
            ax.plot([], [], ":", color=analyze.MUTED, lw=1.6, label="fit extended to the target")
            ax.fill_between([], [], [], color=analyze.MUTED, alpha=0.3, lw=0, label="95% session-bootstrap band")
            ax.plot([], [], "D", color=analyze.MUTED, ms=8, mfc="none", mew=1.6, label="forecast")
            ax.plot([], [], "*", color=analyze.MUTED, ms=13, label="observed target (95% bars)")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_yticks([0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3])
            ax.get_yaxis().set_major_formatter(analyze.mpl.ticker.FormatStrFormatter("%.3g"))
            ax.yaxis.set_minor_locator(analyze.mpl.ticker.NullLocator())
            ax.set_xlabel(axis_name, color=analyze.INK)
            ax.set_ylabel("dev AgenticBPB (bits per byte)", color=analyze.INK)
            ax.set_title(family, fontsize=11, loc="left", color=analyze.INK)
            analyze.style(ax)
            if row == 0 and column == 0:
                ax.legend(frameon=False, fontsize=8, loc="lower left")
            else:
                handles, names = ax.get_legend_handles_labels()
                ax.legend(handles[:2], names[:2], frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tables", type=Path)
    parser.add_argument("plots", type=Path)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    pd.set_option("display.width", 320, "display.max_columns", 30, "display.max_colwidth", 60)

    models = analyze.load(args.tables, wanted=POINTS)
    missing = sorted(set(POINTS) - set(models))
    if missing:
        raise ValueError(f"no scored table for {missing}")
    count = len(next(iter(models.values())))
    draws = np.random.default_rng(0).integers(0, count, (args.resamples, count))
    samples = analyze.values(models, METRIC, draws)
    coords = coordinates(Path(__file__).with_name("param_counts.jsonl"))

    print("== Points")
    points = pd.DataFrame(
        [
            {
                "model": label,
                "total_parameters": int(coords["parameters"][label]),
                "cumulative_flops": f"{coords['flops'][label]:.4e}",
                METRIC: cell(samples[label]),
            }
            for label in POINTS
        ]
    )
    print(points.to_string(index=False))
    print("\n== Forecasts (relative error = forecast / observed - 1, paired session bootstrap)")
    result = table(samples, coords)
    print(result.to_string(index=False))
    result.to_csv(args.tables / "table_final_forecasts.csv", index=False)
    args.plots.mkdir(parents=True, exist_ok=True)
    plot(samples, coords, args.plots / "agentic_bpb_final_forecasts.png")


if __name__ == "__main__":
    main()
