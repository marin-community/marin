# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""AgenticBPB tables, rung separation, compute forecasts and plots from the per-session tables (scratch).

Every number is a ratio of sums over sessions (the harness's aggregate); intervals are 95% percentile bootstraps
that resample the 495 dev sessions, with the same draw applied to every model so differences are paired.

Capability is log10 training FLOPs, as in scratch_nap/fit_nap.py: Mix25 rungs are the logged pretraining FLOPs times
1.34 (LCE) or 1.3577 (LCE + SFT); Mochi's logged 2.79981e24 already includes its LCE phases; Snowflake/Snowball are
the lce-262k FLOPs plus the SFT tokens at the pretraining FLOPs per token.

Forecast forms, fitted to the rung values by least squares:
  line   bpb = a + b * log10(FLOPs)
  power  log(bpb) = a + b * log10(FLOPs)            (decays toward zero)
  floor  bpb = c + exp(a + b * log10(FLOPs)), c >= 0 (saturating; needs >= 3 rungs, exact through 3)

Usage: python -m scratch_bpb.analyze <tables dir> <plots dir> [--resamples 2000]
"""

import argparse
import itertools
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
MIX25_BASE = {"d512": 1.00161e19, "d768": 5.48053e19, "d1024": 2.73590e20, "d1536": 1.83131e21}
LCE, SFT = 1.34, 1.3577
MOCHI_LOGGED = 2.79981e24
FLOPS = {
    **{f"mix25_sft_{r}": f * SFT for r, f in MIX25_BASE.items()},
    **{f"mix25_lce_{r}": f * LCE for r, f in MIX25_BASE.items()},
    "mochi_sft": MOCHI_LOGGED * SFT / LCE,
    "mochi_base": MOCHI_LOGGED,
    "snowflake_sft_d512": 1.5639e20 * (1 + 7.55e9 / 105_825_435_648),
    "snowflake_sft_d768": 8.7136e20 * (1 + 7.55e9 / 308_518_322_176),
    "snowball_sft": 1.650e23 * (1 + 10.51e9 / 9.93e12),
}
# Harness README, "Released Model Ladders": non-embedding parameters -> dev AgenticBPB. One epoch of the 64.65B-token
# mix; the FLOPs axis position is the 6 * parameters * tokens approximation.
REFERENCE_TOKENS = 64.65e9
REFERENCE = {
    "swe-pretrain baseline (Qwen3)": {22.8e6: 0.17298, 102.7e6: 0.12733, 339.8e6: 0.10264, 906.1e6: 0.09321},
    "swe-pretrain swarm recipe": {22.8e6: 0.13159, 102.6e6: 0.10609, 341.1e6: 0.08638, 905.4e6: 0.07955},
}
METRICS = {  # name -> (bits column expression, bytes column expression)
    "bpb_tool_args": ("bits_args", "bytes_args"),
    "dev_bpb": ("bits_output", "bytes_output"),
    "bpb_tool_call": ("bits_tool_call", "bytes_tool_call"),
    "bpb_reply": ("bits_reply", "bytes_reply"),
    "args_copy": ("bits_args_copy", "bytes_args_copy"),
    "args_novel": ("bits_args_novel", "bytes_args_novel"),
}


@dataclass(frozen=True)
class Ladder:
    name: str
    rungs: list[str]
    target: str
    target_name: str
    color: str
    marker: str


LADDERS = [
    Ladder("Mix25 SFT", [f"mix25_sft_{r}" for r in MIX25_BASE], "mochi_sft", "Mochi-SFT", BLUE, "o"),
    Ladder("Snowflake SFT", ["snowflake_sft_d512", "snowflake_sft_d768"], "snowball_sft", "Snowball SFT", ORANGE, "s"),
    Ladder("Mix25 LCE", [f"mix25_lce_{r}" for r in MIX25_BASE], "mochi_base", "Mochi base", GREEN, "^"),
]


def load(tables: Path) -> dict[str, pd.DataFrame]:
    models = {}
    for path in sorted((tables / "sessions").glob("*.csv")):
        if path.stem not in FLOPS:
            continue
        frame = pd.read_csv(path).set_index("session").sort_index()
        frame["bits_reply"] = frame.bits_output - frame.bits_tool_call
        frame["bytes_reply"] = frame.bytes_output - frame.bytes_tool_call
        frame["bits_args_novel"] = frame.bits_args - frame.bits_args_copy
        frame["bytes_args_novel"] = frame.bytes_args - frame.bytes_args_copy
        models[path.stem] = frame
    return models


def values(models: dict[str, pd.DataFrame], metric: str, draws: np.ndarray) -> dict[str, np.ndarray]:
    """Per model: [point estimate, then one value per bootstrap draw] of a ratio-of-sums metric."""
    bits_column, bytes_column = METRICS[metric]
    out = {}
    for label, frame in models.items():
        bits, size = frame[bits_column].to_numpy(), frame[bytes_column].to_numpy()
        out[label] = np.concatenate([[bits.sum() / size.sum()], bits[draws].sum(1) / size[draws].sum(1)])
    return out


def interval(samples: np.ndarray) -> tuple[float, float, float]:
    return float(samples[0]), float(np.percentile(samples[1:], 2.5)), float(np.percentile(samples[1:], 97.5))


def fit_predict(form: str, x: np.ndarray, y: np.ndarray, target: float) -> np.ndarray:
    """Least-squares forecast at ``target``; ``y`` is [draws, rungs]."""
    design = np.stack([np.ones_like(x), x], 1)
    if form == "line":
        coef = np.linalg.lstsq(design, y.T, rcond=None)[0]
        return coef[0] + coef[1] * target
    if form == "power":
        coef = np.linalg.lstsq(design, np.log(y).T, rcond=None)[0]
        return np.exp(coef[0] + coef[1] * target)
    if form == "floor":
        best_error = np.full(len(y), np.inf)
        best = np.zeros(len(y))
        for fraction in np.linspace(0.0, 0.99, 100):  # floor c as a fraction of the smallest rung value
            c = fraction * y.min(1, keepdims=True)
            coef = np.linalg.lstsq(design, np.log(y - c).T, rcond=None)[0]
            fitted = c + np.exp(design @ coef).T
            error = ((fitted - y) ** 2).sum(1)
            better = error < best_error - 1e-18
            best_error = np.where(better, error, best_error)
            best = np.where(better, c[:, 0] + np.exp(coef[0] + coef[1] * target), best)
        return best
    raise ValueError(form)


def forecasts(samples: dict[str, np.ndarray], rungs: list[str], target: str) -> list[dict]:
    x = np.log10([FLOPS[r] for r in rungs])
    y = np.stack([samples[r] for r in rungs], 1)
    observed = samples[target]
    rows = []
    for form in ("line", "power", "floor"):
        if form == "floor" and len(rungs) < 3:
            continue
        predicted = fit_predict(form, x, y, float(np.log10(FLOPS[target])))
        error = predicted - observed
        rows.append(
            {
                "form": form,
                "fit_rungs": len(rungs),
                "target": target,
                "observed": observed[0],
                "forecast": predicted[0],
                "forecast_lo": np.percentile(predicted[1:], 2.5),
                "forecast_hi": np.percentile(predicted[1:], 97.5),
                "error": error[0],
                "error_lo": np.percentile(error[1:], 2.5),
                "error_hi": np.percentile(error[1:], 97.5),
                "relative_error": error[0] / observed[0],
            }
        )
    return rows


def style(ax) -> None:
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_flops(samples: dict[str, np.ndarray], forecast_rows: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6.2))
    for (name, points), ls in zip(REFERENCE.items(), ("--", ":"), strict=True):
        xs = [6 * n * REFERENCE_TOKENS for n in points]
        ax.plot(
            xs, list(points.values()), ls, color=MUTED, lw=1, marker=".", ms=5, alpha=0.6, label=f"{name} (6ND FLOPs)"
        )
    for ladder in LADDERS:
        present = [r for r in ladder.rungs if r in samples]
        if not present:
            continue
        held_out = ladder.rungs[-1] if ladder.name == "Mix25 SFT" else None
        xs = [FLOPS[r] for r in present]
        ys = [samples[r][0] for r in present]
        ax.plot(xs, ys, "-", color=ladder.color, lw=1.5, alpha=0.5)
        for r, x, y in zip(present, xs, ys, strict=True):
            _, lo, hi = interval(samples[r])
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], color=ladder.color, lw=1, capsize=2)
            ax.plot(
                x,
                y,
                ladder.marker,
                color=ladder.color,
                ms=8,
                mfc="white" if r == held_out else ladder.color,
                mew=1.6,
                label=ladder.name if r == present[0] else None,
            )
            ax.annotate(r.rsplit("_", 1)[-1], (x, y), textcoords="offset points", xytext=(6, 5), fontsize=8, color=INK)
        if ladder.target in samples:
            y = samples[ladder.target][0]
            ax.plot(FLOPS[ladder.target], y, "*", color=ladder.color, ms=15, mec="white", mew=0.8)
            ax.annotate(
                ladder.target_name,
                (FLOPS[ladder.target], y),
                textcoords="offset points",
                xytext=(8, 4),
                fontsize=8,
                color=INK,
            )
    chosen = forecast_rows[(forecast_rows.metric == "bpb_tool_args") & (forecast_rows.form == "power")]
    for _, row in chosen.iterrows():
        color = next(ladder.color for ladder in LADDERS if ladder.name == row.ladder)
        ax.plot(FLOPS[row.target], row.forecast, "D", color=color, ms=8, mfc="none", mew=1.6)
        ax.vlines(FLOPS[row.target], row.forecast_lo, row.forecast_hi, color=color, lw=1)
    ax.plot([], [], "D", color=MUTED, mfc="none", mew=1.6, label="power-law forecast from smaller rungs")
    ax.plot([], [], "o", color=MUTED, mfc="white", mew=1.6, label="held-out rung")
    ax.plot([], [], "*", color=MUTED, ms=12, label="target model")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([0.05, 0.075, 0.1, 0.15, 0.2, 0.25])
    ax.get_yaxis().set_major_formatter(mpl.ticker.FormatStrFormatter("%.3g"))
    ax.minorticks_off()
    ax.set_xlabel("training FLOPs", color=INK)
    ax.set_ylabel("dev AgenticBPB (bits per byte of tool-call arguments, lower is better)", color=INK)
    ax.set_title(
        "AgenticBPB against training compute; 95% session-bootstrap intervals", fontsize=11, loc="left", color=INK
    )
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_copy(models: dict[str, pd.DataFrame], draws: np.ndarray, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    for ax, metric, title in zip(
        axes,
        ("args_copy", "args_novel"),
        ("Copied argument bytes (inside a 32-byte repeat of earlier session text)", "Novel argument bytes"),
        strict=True,
    ):
        samples = values(models, metric, draws)
        ax.set_xscale("log")
        ax.set_yscale("log")
        for ladder in LADDERS:
            present = [r for r in ladder.rungs if r in samples]
            if not present:
                continue
            xs = [FLOPS[r] for r in present]
            ys = np.array([interval(samples[r]) for r in present])
            ax.errorbar(
                xs,
                ys[:, 0],
                yerr=[ys[:, 0] - ys[:, 1], ys[:, 2] - ys[:, 0]],
                color=ladder.color,
                lw=1.5,
                marker=ladder.marker,
                ms=7,
                capsize=2,
                label=ladder.name,
            )
            for r, x, y in zip(present, xs, ys[:, 0], strict=True):
                ax.annotate(
                    r.rsplit("_", 1)[-1], (x, y), textcoords="offset points", xytext=(6, 5), fontsize=8, color=INK
                )
            if ladder.target in samples:
                y = samples[ladder.target][0]
                ax.plot(FLOPS[ladder.target], y, "*", color=ladder.color, ms=15, mec="white", mew=0.8)
                ax.annotate(
                    ladder.target_name,
                    (FLOPS[ladder.target], y),
                    textcoords="offset points",
                    xytext=(8, 4),
                    fontsize=8,
                    color=INK,
                )
        plotted = [FLOPS[m] for m in samples if m in FLOPS]
        ax.set_xlim(min(plotted) / 3, max(plotted) * 6)
        ax.get_yaxis().set_major_formatter(mpl.ticker.FormatStrFormatter("%.3g"))
        ax.get_yaxis().set_minor_formatter(mpl.ticker.FormatStrFormatter("%.3g"))
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_xlabel("training FLOPs", color=INK)
        style(ax)
    axes[0].set_ylabel("bits per byte (lower is better)", color=INK)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle(
        "AgenticBPB split by copy vs novel bytes; stars are the target models", fontsize=11, x=0.01, ha="left", color=INK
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
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format)

    models = load(args.tables)
    sessions = next(iter(models.values())).index
    if any(not frame.index.equals(sessions) for frame in models.values()):
        raise ValueError("models cover different sessions")
    draws = np.random.default_rng(0).integers(0, len(sessions), (args.resamples, len(sessions)))
    samples = {metric: values(models, metric, draws) for metric in METRICS}
    order = sorted(
        models,
        key=lambda label: (
            label.split("_")[0] not in ("mix25", "mochi"),
            "lce" in label or "base" in label,
            FLOPS[label],
        ),
    )

    print(f"== 1. BPB per model ({len(sessions)} sessions; [95% bootstrap interval])")
    rows = []
    for label in order:
        row = {
            "model": label,
            "flops": f"{FLOPS[label]:.3g}",
            "sessions": len(models[label]),
            "args_bytes": int(models[label].bytes_args.sum()),
        }
        for metric in ("bpb_tool_args", "dev_bpb", "bpb_reply", "bpb_tool_call"):
            point, lo, hi = interval(samples[metric][label])
            row[metric] = f"{point:.4f} [{lo:.4f}, {hi:.4f}]"
        rows.append(row)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(args.tables / "table_bpb.csv", index=False)

    print("\n== 2. Paired differences between adjacent rungs (smaller minus larger model)")
    rows = []
    for ladder in LADDERS:
        chain = [r for r in [*ladder.rungs, ladder.target] if r in models]
        for small, large in itertools.pairwise(chain):
            for metric in ("bpb_tool_args", "args_novel", "args_copy", "dev_bpb"):
                diff = samples[metric][small] - samples[metric][large]
                point, lo, hi = interval(diff)
                per_session = (
                    models[small][METRICS[metric][0]] / models[small][METRICS[metric][1]]
                    - models[large][METRICS[metric][0]] / models[large][METRICS[metric][1]]
                ).dropna()
                rows.append(
                    {
                        "pair": f"{small} - {large}",
                        "metric": metric,
                        "diff": point,
                        "lo": lo,
                        "hi": hi,
                        "z": point / diff[1:].std(),
                        "sessions_larger_wins": float((per_session > 0).mean()),
                    }
                )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(args.tables / "table_pairs.csv", index=False)

    print("\n== 3. Forecasts (error = forecast - observed)")
    rows = []
    for ladder in LADDERS:
        present = [r for r in ladder.rungs if r in models]
        for metric in ("bpb_tool_args", "args_novel", "args_copy", "dev_bpb"):
            if ladder.name == "Mix25 SFT" and len(present) == 4:
                rows += [
                    {"ladder": ladder.name, "metric": metric, **row}
                    for row in forecasts(samples[metric], present[:3], present[3])
                ]
            if ladder.target in models and len(present) >= 2:
                rows += [
                    {"ladder": ladder.name, "metric": metric, **row}
                    for row in forecasts(samples[metric], present, ladder.target)
                ]
    forecast_table = pd.DataFrame(rows)
    if len(forecast_table):
        print(forecast_table.to_string(index=False))
        forecast_table.to_csv(args.tables / "table_forecasts.csv", index=False)
    else:
        forecast_table = pd.DataFrame(
            columns=["ladder", "metric", "form", "target", "forecast", "forecast_lo", "forecast_hi"]
        )

    print("\n== 4. Copy split of argument bytes")
    rows = []
    for label in order:
        frame = models[label]
        row = {
            "model": label,
            "copy_byte_share": frame.bytes_args_copy.sum() / frame.bytes_args.sum(),
            "copy_bit_share": frame.bits_args_copy.sum() / frame.bits_args.sum(),
        }
        for metric in ("args_copy", "args_novel"):
            point, lo, hi = interval(samples[metric][label])
            row[metric] = f"{point:.4f} [{lo:.4f}, {hi:.4f}]"
        rows.append(row)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(args.tables / "table_copy.csv", index=False)

    args.plots.mkdir(parents=True, exist_ok=True)
    plot_flops(samples["bpb_tool_args"], forecast_table, args.plots / "agentic_bpb_vs_flops.png")
    plot_copy(models, draws, args.plots / "agentic_bpb_copy_vs_novel.png")
    print(f"\nplots in {args.plots}")


if __name__ == "__main__":
    main()
