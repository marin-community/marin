# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""AgenticBPB of the marin#12857 pivot-data SFT ablation and the training-phase FLOPs figure (scratch).

The ablation has two arms per model size, three seeds each, on two ladders: control (the 10.05 SFT mix) and pivot50
(half the sequences replaced by pivot teacher trajectories). Per size this prints each seed's BPB, the across-seed
standard deviation (the noise floor of a single training run), and pivot50 minus control on seed-pooled bits with a
paired session bootstrap, for all argument bytes and for the copy and novel halves. ``--exclude`` names a JSON list of
dev sessions to drop (tasks that overlap the pivot training data) and repeats the arm differences without them.

Usage: python -m scratch_bpb.ablation_analysis <tables dir> <plots dir> [--exclude sessions.json]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scratch_bpb import analyze

SEEDS = (0, 1, 2)
ARMS = {"control": analyze.MUTED, "pivot50": analyze.ORANGE}
LADDERS = {
    "sf": ("Snowflake ladder (262K context, 228 SFT updates)", (512, 768, 1024)),
    "m25": ("Mix25 ladder (65K context, 56 SFT updates)", (512, 768, 1024, 1536)),
}
SPLITS = ("bpb_tool_args", "args_novel", "args_copy")
# Earlier checkpoints of the same lineages, drawn for reference: label pattern and legend name per ladder.
REFERENCES = {
    "sf": [("snowflake_sft_d{w}", "full-budget SFT release", "s", analyze.BLUE)],
    "m25": [
        ("mix25_lce_d{w}", "LCE 65K starting rung", "^", analyze.GREEN),
        ("mix25_sft_d{w}", "full-budget SFT rung", "s", analyze.BLUE),
    ],
}
PHASE_COLORS = {"pretraining": analyze.MUTED, "context extension": analyze.GREEN, "SFT": analyze.ORANGE}


def label(ladder: str, width: int, arm: str, seed: int) -> str:
    return f"abl_{ladder}_d{width}_{arm}_s{seed}"


def pooled(models: dict[str, pd.DataFrame], labels: list[str]) -> pd.DataFrame:
    """Bits and bytes summed over the given models: the seed-averaged model as one frame."""
    return sum(models[name] for name in labels)


def ratio(frame: pd.DataFrame, metric: str, draws: np.ndarray | None = None) -> np.ndarray:
    bits_column, bytes_column = analyze.METRICS[metric]
    bits, size = frame[bits_column].to_numpy(), frame[bytes_column].to_numpy()
    if draws is None:
        return np.array(bits.sum() / size.sum())
    return bits[draws].sum(1) / size[draws].sum(1)


def arm_table(models: dict[str, pd.DataFrame], draws: np.ndarray, title: str) -> pd.DataFrame:
    rows = []
    for ladder, (_, widths) in LADDERS.items():
        for width in widths:
            names = {arm: [label(ladder, width, arm, s) for s in SEEDS] for arm in ARMS}
            if any(name not in models for arm in ARMS for name in names[arm]):
                continue
            for metric in SPLITS:
                seeds = {arm: np.array([float(ratio(models[n], metric)) for n in names[arm]]) for arm in ARMS}
                frames = {arm: pooled(models, names[arm]) for arm in ARMS}
                point = float(ratio(frames["pivot50"], metric) - ratio(frames["control"], metric))
                boot = ratio(frames["pivot50"], metric, draws) - ratio(frames["control"], metric, draws)
                seed_se = float(np.sqrt(sum(seeds[arm].var(ddof=1) / len(SEEDS) for arm in ARMS)))
                rows.append(
                    {
                        "ladder": ladder,
                        "width": width,
                        "metric": metric,
                        "control_seeds": " ".join(f"{v:.4f}" for v in seeds["control"]),
                        "pivot50_seeds": " ".join(f"{v:.4f}" for v in seeds["pivot50"]),
                        "control_mean": seeds["control"].mean(),
                        "pivot50_mean": seeds["pivot50"].mean(),
                        "seed_sd_control": seeds["control"].std(ddof=1),
                        "seed_sd_pivot50": seeds["pivot50"].std(ddof=1),
                        "diff": point,
                        "session_lo": np.percentile(boot, 2.5),
                        "session_hi": np.percentile(boot, 97.5),
                        "seed_se_of_diff": seed_se,
                        "diff_over_seed_se": point / seed_se,
                        "relative_diff": point / float(ratio(frames["control"], metric)),
                    }
                )
    table = pd.DataFrame(rows)
    print(f"\n== {title}")
    print(table.to_string(index=False))
    return table


def plot_arms(models: dict[str, pd.DataFrame], reference: dict[str, pd.DataFrame], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (ladder, (title, widths)) in zip(axes, LADDERS.items(), strict=True):
        for pattern, name, marker, color in REFERENCES[ladder]:
            present = [w for w in widths if pattern.format(w=w) in reference]
            points = [(w, float(ratio(reference[pattern.format(w=w)], "bpb_tool_args"))) for w in present]
            ax.plot(*zip(*points, strict=True), marker=marker, color=color, lw=1, ls=":", ms=6, alpha=0.8, label=name)
        for arm, color in ARMS.items():
            means = []
            for width in widths:
                names = [label(ladder, width, arm, s) for s in SEEDS]
                if any(n not in models for n in names):
                    continue
                seeds = [float(ratio(models[n], "bpb_tool_args")) for n in names]
                shift = 0.985 if arm == "control" else 1.015
                ax.plot([width * shift] * len(seeds), seeds, "o", color=color, ms=4, alpha=0.7, mec="white", mew=0.4)
                means.append((width, float(np.mean(seeds))))
            ax.plot(*zip(*means, strict=True), "-", color=color, lw=1.8, label=f"{arm} (line: seed mean; dots: seeds)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(list(widths), [f"d{w}" for w in widths])
        ax.set_yticks([0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3], minor=False)
        ax.minorticks_off()
        ax.get_yaxis().set_major_formatter(analyze.mpl.ticker.FormatStrFormatter("%.3g"))
        ax.set_title(title, fontsize=10, loc="left", color=analyze.INK)
        ax.set_xlabel("model width", color=analyze.INK)
        analyze.style(ax)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("dev AgenticBPB (bits per byte of tool-call arguments)", color=analyze.INK)
    fig.suptitle("Pivot-data SFT ablation: control vs pivot50, three seeds per arm", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def phase_kind(phase: str) -> str:
    if phase.lower().startswith("sft"):
        return "SFT"
    if phase.lower().startswith(("base", "pretrain")):
        return "pretraining"
    return "context extension"


def plot_phase_flops(out: Path) -> pd.DataFrame:
    """Training FLOPs by phase for the two large SFT models, as stacked shares with the absolute values written in."""
    table = analyze.exact_flops()
    lineages = {
        "Mochi-SFT": ["mochi-base", "mochi-sft"],
        "Snowball SFT 10.05": ["snowball-base", "snowball-sft-10.05"],
    }
    rows = []
    for name, parts in lineages.items():
        phases = table[table.model.isin(parts)]
        grouped = phases.groupby(phases.phase.map(phase_kind)).phase_flops.sum()
        for kind in PHASE_COLORS:
            rows.append({"model": name, "phase": kind, "flops": grouped[kind], "share": grouped[kind] / grouped.sum()})
    summary = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9, 2.8))
    for i, name in enumerate(lineages):
        left = 0.0
        for kind, color in PHASE_COLORS.items():
            row = summary[(summary.model == name) & (summary.phase == kind)].iloc[0]
            ax.barh(i, row.share, left=left, color=color, edgecolor="white", lw=2, label=kind if i == 0 else None)
            text = f"{row.flops:.3g}\n{row.share:.1%}"
            if row.share > 0.08:
                ax.text(left + row.share / 2, i, text, ha="center", va="center", fontsize=8, color="white")
            else:
                ax.text(1.01, i, f"{kind}\n{row.flops:.3g}\n{row.share:.1%}", va="center", fontsize=8, color=color)
            left += row.share
    ax.set_yticks(range(len(lineages)), list(lineages))
    ax.set_ylim(-0.6, len(lineages) - 0.1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of total training FLOPs (absolute FLOPs written in each segment)", color=analyze.INK)
    ax.xaxis.set_major_formatter(analyze.mpl.ticker.PercentFormatter(1.0))
    analyze.style(ax)
    ax.grid(False)
    ax.legend(frameon=False, fontsize=8, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tables", type=Path)
    parser.add_argument("plots", type=Path)
    parser.add_argument("--exclude", type=Path, help="JSON with an 'overlapping_sessions' list of session ids")
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    pd.set_option("display.width", 320, "display.max_columns", 30, "display.float_format", "{:.4f}".format)
    args.plots.mkdir(parents=True, exist_ok=True)

    everything = analyze.load(args.tables, wanted=None)
    models = {name: frame for name, frame in everything.items() if name.startswith("abl_")}
    sessions = next(iter(models.values())).index
    draws = np.random.default_rng(0).integers(0, len(sessions), (args.resamples, len(sessions)))
    arm_table(models, draws, f"pivot50 minus control, all {len(sessions)} dev sessions").to_csv(
        args.tables / "table_ablation.csv", index=False
    )
    if args.exclude:
        dropped = set(json.loads(args.exclude.read_text())["overlapping_sessions"])
        kept = {name: frame[~frame.index.isin(dropped)] for name, frame in models.items()}
        count = len(next(iter(kept.values())))
        draws = np.random.default_rng(0).integers(0, count, (args.resamples, count))
        arm_table(kept, draws, f"pivot50 minus control, {count} dev sessions with no task overlap").to_csv(
            args.tables / "table_ablation_no_overlap.csv", index=False
        )
    plot_arms(models, everything, args.plots / "agentic_bpb_pivot_ablation.png")

    print("\n== Training FLOPs by phase")
    print(plot_phase_flops(args.plots / "training_flops_by_phase.png").to_string(index=False))


if __name__ == "__main__":
    main()
