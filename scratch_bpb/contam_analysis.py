# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""AgenticBPB of the contamination SFT arms: number corruption and train-on-test leakage (scratch).

Arms change the SFT data recipe of a rung: ``numN`` replaces every number in the SFT stores with probability N%,
``totKx`` leaks 655 OlympiadBench solutions K times. Per ladder and size this prints arm minus clean on seed-pooled
bits with a paired session bootstrap, absolute and relative, for all, novel and copied argument bytes, next to the
spread of the clean seeds. It then forecasts each arm's relative effect at the largest Mix25 rung from the smaller
rungs (a line in log10 total parameters, and carrying the previous rung's relative effect over) and draws the
dose-response per ladder.

Usage: python -m scratch_bpb.contam_analysis <tables dir> <plots dir>
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scratch_bpb import analyze

ARMS = ("num25", "num50", "num75", "num100", "tot1x", "tot4x", "tot16x")
DOSE = {"num25": 25, "num50": 50, "num75": 75, "num100": 100}
SPLITS = ("bpb_tool_args", "args_novel", "args_copy", "args_digit", "args_nondigit")
METRICS = {
    **analyze.METRICS,
    "args_digit": ("bits_args_digit", "bytes_args_digit"),  # digit_split.py
    "args_nondigit": ("bits_args_nondigit", "bytes_args_nondigit"),
}
TOTAL_PARAMETERS = {512: 597608192, 768: 1591848448, 1024: 3980116480, 1536: 11534398464}  # param_counts.py
LADDERS = {
    "m25": ("Mix25 ladder (full SFT budget)", (512, 768, 1024, 1536)),
    "sf": ("Snowflake ladder (10% SFT budget)", (512, 768, 1024)),
}
SIZE_COLORS = {512: "#2a78d6", 768: "#1baf7a", 1024: "#eb6834", 1536: "#8a5cd6"}


def clean_labels(ladder: str, width: int) -> list[str]:
    if ladder == "sf":
        return [f"contam_sf_d{width}_clean_s0"]
    return [f"mix25_sft_d{width}", f"contam_m25_d{width}_clean_s1", f"contam_m25_d{width}_clean_s2"]


def arm_labels(ladder: str, width: int, arm: str) -> list[str]:
    return [f"contam_{ladder}_d{width}_{arm}_s{seed}" for seed in (0, 1)]


def pooled(models: dict[str, pd.DataFrame], labels: list[str]) -> pd.DataFrame:
    return sum(models[name] for name in labels)


def ratio(frame: pd.DataFrame, metric: str, draws: np.ndarray) -> np.ndarray:
    bits_column, bytes_column = METRICS[metric]
    bits, size = frame[bits_column].to_numpy(), frame[bytes_column].to_numpy()
    return np.concatenate([[bits.sum() / size.sum()], bits[draws].sum(1) / size[draws].sum(1)])


def effects(models: dict[str, pd.DataFrame], draws: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Table of arm minus clean, and the bootstrap samples of each relative effect."""
    rows, relative = [], {}
    for ladder, (_, widths) in LADDERS.items():
        for width in widths:
            clean = [name for name in clean_labels(ladder, width) if name in models]
            if not clean:
                continue
            for metric in SPLITS:
                clean_seeds = [float(ratio(models[n], metric, draws)[0]) for n in clean]
                base = ratio(pooled(models, clean), metric, draws)
                for arm in ARMS:
                    present = [name for name in arm_labels(ladder, width, arm) if name in models]
                    if not present:
                        continue
                    value = ratio(pooled(models, present), metric, draws)
                    arm_seeds = [float(ratio(models[n], metric, draws)[0]) for n in present]
                    diff, rel = value - base, value / base - 1
                    relative[ladder, width, arm, metric] = rel
                    rows.append(
                        {
                            "ladder": ladder,
                            "width": width,
                            "metric": metric,
                            "arm": arm,
                            "arm_seeds": " ".join(f"{v:.4f}" for v in arm_seeds),
                            "clean_seeds": " ".join(f"{v:.4f}" for v in clean_seeds),
                            "diff": diff[0],
                            "diff_lo": np.percentile(diff[1:], 2.5),
                            "diff_hi": np.percentile(diff[1:], 97.5),
                            "relative": rel[0],
                            "relative_lo": np.percentile(rel[1:], 2.5),
                            "relative_hi": np.percentile(rel[1:], 97.5),
                            "clean_seed_sd_relative": (
                                np.std(clean_seeds, ddof=1) / np.mean(clean_seeds) if len(clean_seeds) > 1 else np.nan
                            ),
                            "arm_seed_gap_relative": (
                                abs(arm_seeds[0] - arm_seeds[1]) / np.mean(arm_seeds) if len(arm_seeds) > 1 else np.nan
                            ),
                        }
                    )
    return pd.DataFrame(rows), relative


def forecast_table(relative: dict) -> pd.DataFrame:
    """Each arm's relative effect at Mix25 d1536, forecast from d512-d1024."""
    fit_widths, target = (512, 768, 1024), 1536
    x = np.log10([TOTAL_PARAMETERS[w] for w in fit_widths])
    design = np.stack([np.ones_like(x), x], 1)
    rows = []
    for metric in SPLITS:
        for arm in ARMS:
            keys = [("m25", w, arm, metric) for w in (*fit_widths, target)]
            if any(key not in relative for key in keys):
                continue
            y = np.stack([relative[key] for key in keys[:3]], 1)
            coef = np.linalg.lstsq(design, y.T, rcond=None)[0]
            line = coef[0] + coef[1] * np.log10(TOTAL_PARAMETERS[target])
            carried = relative[keys[2]]
            observed = relative[keys[3]]
            row = {"metric": metric, "arm": arm}
            row |= {f"rel_d{w}": relative[key][0] for w, key in zip((*fit_widths, target), keys, strict=True)}
            for name, predicted in (("line", line), ("carry_d1024", carried)):
                error = predicted - observed
                row[f"{name}_forecast"] = predicted[0]
                row[f"{name}_error"] = error[0]
                row[f"{name}_error_lo"] = np.percentile(error[1:], 2.5)
                row[f"{name}_error_hi"] = np.percentile(error[1:], 97.5)
            rows.append(row)
    return pd.DataFrame(rows)


def plot_dose(relative: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    tot_x = {"tot1x": 125, "tot4x": 140, "tot16x": 155}
    for ax, (ladder, (title, widths)) in zip(axes, LADDERS.items(), strict=True):
        for width in widths:
            color = SIZE_COLORS[width]
            points = [(0, 0.0, 0.0, 0.0)]
            for arm, dose in DOSE.items():
                key = (ladder, width, arm, "bpb_tool_args")
                if key in relative:
                    rel = 100 * relative[key]
                    points.append((dose, rel[0], np.percentile(rel[1:], 2.5), np.percentile(rel[1:], 97.5)))
            xs, ys, lo, hi = map(np.array, zip(*points, strict=True))
            ax.errorbar(
                xs, ys, yerr=[ys - lo, hi - ys], color=color, marker="o", ms=5, lw=1.6, capsize=2, label=f"d{width}"
            )
            for arm, x in tot_x.items():
                key = (ladder, width, arm, "bpb_tool_args")
                if key not in relative:
                    continue
                rel = 100 * relative[key]
                y = rel[0]
                shift = (list(widths).index(width) - 1.5) * 2.2
                ax.errorbar(
                    x + shift,
                    y,
                    yerr=[[y - np.percentile(rel[1:], 2.5)], [np.percentile(rel[1:], 97.5) - y]],
                    color=color,
                    marker="D",
                    ms=5,
                    capsize=2,
                )
        ax.axhline(0, color=analyze.MUTED, lw=0.8)
        ax.axvline(112, color=analyze.GRID, lw=1)
        ax.set_xticks([0, 25, 50, 75, 100, *tot_x.values()], ["clean", "25%", "50%", "75%", "100%", "1x", "4x", "16x"])
        ax.set_xlabel("number corruption rate                                   train-on-test leak", color=analyze.INK)
        ax.set_title(title, fontsize=10, loc="left", color=analyze.INK)
        analyze.style(ax)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("AgenticBPB change vs clean SFT (%)", color=analyze.INK)
    fig.suptitle(
        "Contamination SFT arms: relative change in dev AgenticBPB (95% session-bootstrap bars)",
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tables", type=Path)
    parser.add_argument("plots", type=Path)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    pd.set_option("display.width", 320, "display.max_columns", 40, "display.float_format", "{:.4f}".format)

    models = {}
    for name, frame in analyze.load(args.tables, wanted=None).items():
        digits = args.tables / "digits" / f"{name}.csv"
        if digits.exists():
            models[name] = frame.join(pd.read_csv(digits).set_index("session"))
    count = len(next(iter(models.values())))
    draws = np.random.default_rng(0).integers(0, count, (args.resamples, count))
    table, relative = effects(models, draws)
    print(f"== Arm minus clean ({count} sessions; seed-pooled; 95% session bootstrap)")
    print(table.to_string(index=False))
    table.to_csv(args.tables / "table_contam.csv", index=False)

    print("\n== Forecast of the relative effect at Mix25 d1536 from d512-d1024 (error = forecast - observed)")
    forecast = forecast_table(relative)
    print(forecast.to_string(index=False))
    forecast.to_csv(args.tables / "table_contam_forecast.csv", index=False)

    args.plots.mkdir(parents=True, exist_ok=True)
    plot_dose(relative, args.plots / "agentic_bpb_contamination.png")


if __name__ == "__main__":
    main()
