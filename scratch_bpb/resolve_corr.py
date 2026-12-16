# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Across-model relation between AgenticBPB and SWE-bench Pro 200 resolve rate (scratch).

Reads the per-session tables written by score_vllm (ext_<key>.csv for the catalog models, plus Mochi-SFT and the
ladder rungs), prints AgenticBPB with a 95% session-bootstrap interval per model and its Pearson and Spearman
correlation with resolve rate (bootstrap over models), and draws the scatter. Resolve rates are those of
scratch_nap/corr_models.py on dml/next-action-probe: mean reward over 200 tasks of each model's marin-2026-11-30
mini-swe-agent run.

Usage: python -m scratch_bpb.resolve_corr <sessions table dir> <out dir>
"""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# table name -> (display name, resolve rate, in correlation). DeepSeek V4.1 Flash is the successor of the model that
# wrote the dev sessions (DeepSeek-V4-Flash), so it is drawn but left out of the correlations.
MODELS = {
    "ext_glm": ("GLM 5.3 Flash", 0.980, True),
    "ext_deepseek": ("DeepSeek V4.1 Flash (teacher's successor)", 0.970, False),
    "ext_beam": ("Beam 1.0", 0.955, True),
    "ext_mistral": ("Mistral Large 4", 0.950, True),
    "ext_inkling": ("Inkling 2 Small", 0.945, True),
    "ext_k2": ("K2 Horizon", 0.915, True),
    "ext_muse": ("Muse Glimmer 30B", 0.860, True),
    "ext_nemotron": ("Nemotron 3.5 Super", 0.786, True),
    "ext_qwen": ("Qwen 3.8 27B", 0.732, True),
    "ext_gemma": ("Gemma 4 31B", 0.602, True),
    "mochi_sft": ("Mochi-SFT", 0.519, True),
    "ext_trinity": ("Trinity Large Thinking", 0.510, True),
    "ext_granite": ("Granite 4.2 30B", 0.373, True),
    "ext_command": ("Command A Plus", 0.335, True),
    "ext_snowball01": ("Snowball v0.1", 0.205, True),
}
OURS = {"mochi_sft"}
LADDER = {
    "mix25_sft_d512": "Mix25 d512",
    "mix25_sft_d768": "Mix25 d768",
    "mix25_sft_d1024": "Mix25 d1024",
    "mix25_sft_d1536": "Mix25 d1536",
    "snowflake_sft_d512": "Snowflake d512",
    "snowflake_sft_d768": "Snowflake d768",
    "snowball_sft": "Snowball SFT 10.05",
}
# Label positions for the crowded upper-right of the scatter, in points from each marker.
LABEL_OFFSETS = {
    "ext_k2": (-8, 6),
    "ext_inkling": (-8, -12),
    "ext_deepseek": (8, 8),
    "ext_mistral": (-2, 22),
    "ext_beam": (-8, -14),
    "ext_glm": (8, -12),
    "ext_qwen": (-8, 6),
    "ext_nemotron": (-8, -13),
    "ext_granite": (-8, 4),
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
RESAMPLES = 4000
Y_TICKS = (0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3)


def session_ci(table: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float, float]:
    bits, size = table["bits_args"].to_numpy(), table["bytes_args"].to_numpy()
    picks = rng.integers(0, len(bits), (2000, len(bits)))
    boots = bits[picks].sum(axis=1) / size[picks].sum(axis=1)
    return bits.sum() / size.sum(), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def correlations(score: np.ndarray, resolve: np.ndarray, rng: np.random.Generator) -> dict:
    def both(x, y):
        if np.std(x) == 0 or np.std(y) == 0:
            return np.nan, np.nan
        return float(np.corrcoef(x, y)[0, 1]), float(spearmanr(x, y)[0])

    pearson, spearman = both(score, resolve)
    draws = np.array([both(score[i], resolve[i]) for i in rng.integers(0, len(score), (RESAMPLES, len(score)))])
    lo, hi = np.nanquantile(draws, 0.025, axis=0), np.nanquantile(draws, 0.975, axis=0)
    return {"models": len(score), "pearson": pearson, "pearson_lo": lo[0], "pearson_hi": hi[0],
            "spearman": spearman, "spearman_lo": lo[1], "spearman_hi": hi[1]}  # fmt: skip


def main() -> None:
    tables, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for model in [*MODELS, *LADDER]:
        path = tables / f"{model}.csv"
        if not path.exists():
            print(f"{model}: no table")
            continue
        table = pd.read_csv(path)
        bpb, lo, hi = session_ci(table, rng)
        name, resolve, used = MODELS.get(model, (LADDER.get(model), np.nan, False))
        rows.append({"model": model, "name": name, "resolve": resolve, "in_correlation": used,
                     "sessions": len(table), "bpb_tool_args": bpb, "lo": lo, "hi": hi})  # fmt: skip
    cells = pd.DataFrame(rows).set_index("model")
    cells.to_csv(out / "resolve_model_cells.csv")
    print(cells.to_string(float_format="{:.4f}".format))

    used = cells[cells["in_correlation"]]
    corr_rows = []
    for label, frame in (
        ("all scored", used),
        ("without Mochi-SFT", used.drop(index=list(OURS), errors="ignore")),
        ("without our models", used.drop(index=[*OURS, "ext_snowball01"], errors="ignore")),
        ("without Gemma 4 31B", used.drop(index=["ext_gemma"], errors="ignore")),
    ):
        for scale, y in (
            ("bpb", frame["bpb_tool_args"].to_numpy()),
            ("log bpb", np.log(frame["bpb_tool_args"]).to_numpy()),
        ):
            corr_rows.append({"set": label, "scale": scale, **correlations(y, frame["resolve"].to_numpy(), rng)})
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(out / "resolve_model_corr.csv", index=False)
    print(corr.to_string(index=False, float_format="{:.3f}".format))

    fig, (ax, side) = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True, gridspec_kw={"width_ratios": [5, 1.4]})
    for model, (name, resolve, in_corr) in MODELS.items():
        if model not in cells.index:
            continue
        row = cells.loc[model]
        color = "#eb6834" if model in OURS else ("#2a78d6" if in_corr else "white")
        bpb, err = row["bpb_tool_args"], [[row["bpb_tool_args"] - row["lo"]], [row["hi"] - row["bpb_tool_args"]]]
        edge = color if in_corr else INK
        ax.errorbar(resolve, bpb, yerr=err, fmt="o", ms=7, color=color, mec=edge, ecolor=MUTED, lw=1, zorder=3)
        offset = LABEL_OFFSETS.get(model, (6, 5))
        ax.annotate(name, (resolve, row["bpb_tool_args"]), textcoords="offset points", xytext=offset, fontsize=8,
                    color=INK, ha="right" if offset[0] < 0 else "left")  # fmt: skip
    for model, name in LADDER.items():
        if model not in cells.index:
            continue
        row = cells.loc[model]
        bpb, err = row["bpb_tool_args"], [[row["bpb_tool_args"] - row["lo"]], [row["hi"] - row["bpb_tool_args"]]]
        side.errorbar(0, bpb, yerr=err, fmt="s", ms=5, color=MUTED, ecolor=MUTED, lw=1)
        side.annotate(
            name, (0, row["bpb_tool_args"]), textcoords="offset points", xytext=(7, -3), fontsize=7.5, color=INK
        )
    side.set_xlim(-0.3, 2.2)
    side.set_xticks([0])
    side.set_xticklabels(["resolve rate\nnot measured"], fontsize=8)
    side.set_title("Our rungs", fontsize=10, loc="left")
    if len(used) >= 3:
        stats = corr.iloc[0]
        fig.suptitle(
            f"AgenticBPB vs SWE-bench Pro 200 resolve rate: Pearson {stats['pearson']:.2f}, Spearman "
            f"{stats['spearman']:.2f} ({len(used)} models; hollow points excluded)",
            fontsize=10.5, x=0.01, ha="left",
        )  # fmt: skip
    ax.set_yscale("log")
    ax.set_yticks(Y_TICKS)
    ax.set_yticklabels([f"{t:g}" for t in Y_TICKS])
    ax.minorticks_off()
    ax.invert_yaxis()
    ax.set_xlabel("SWE-bench Pro 200 resolve rate (mini-swe-agent, marin-2026-11-30)")
    ax.set_ylabel(
        "AgenticBPB, bits per tool-argument byte\n(495 sessions, 95% CI over sessions; lower is better, axis inverted)"
    )
    for a in (ax, side):
        a.grid(color=GRID, lw=0.6)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "agentic_bpb_vs_swebench.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
