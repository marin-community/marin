"""Across-model relation between next-action F1 and SWE-bench Pro 200 resolve rate (scratch).

Reads the chat-endpoint sweeps (api_<key>*.csv, any number of resume tags per model), the Mochi-SFT and ladder CSVs,
and the resolve rates of the marin-2026-11-30 mini-swe-agent runs. Prints a per-model table by hint cell, the Pearson
and Spearman correlation of F1 with resolve rate at every hint cell (bootstrap over models, and separately over
episodes), and draws the H=0 scatter and a hint-curve figure coloured by resolve rate.

Usage: python -m scratch_nap.corr_models <api csv dir> <ladder csv dir> <subset.json> <out dir>
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# model key -> (display name, resolve rate, in correlation). Resolve = mean reward over 200 tasks of the latest
# 200-task mini-swe-agent run of the marin-2026-11-30 policy (Nemotron: mean of its two runs, 0.802 and 0.770;
# Mistral: its 199-task run, marked failed). DeepSeek is the trace source and Command A Plus returned empty replies
# to 70% of requests in our setup, so both are drawn but left out of the correlations.
MODELS = {
    "api_glm": ("GLM 5.3 Flash", 0.980, True),
    "api_deepseek": ("DeepSeek V4.1 Flash (trace source)", 0.970, False),
    "api_beam": ("Beam 1.0", 0.955, True),
    "api_mistral": ("Mistral Large 4", 0.950, True),
    "api_inkling": ("Inkling 2 Small", 0.945, True),
    "api_k2": ("K2 Horizon", 0.915, True),
    "api_muse": ("Muse Glimmer 30B", 0.860, True),
    "api_nemotron": ("Nemotron 3.5 Super", 0.786, True),
    "api_qwen": ("Qwen 3.8 27B", 0.732, True),
    "api_gemma": ("Gemma 4 31B", 0.602, True),
    "mochi_sft": ("Mochi-SFT", 0.519, True),
    "api_trinity": ("Trinity Large Thinking", 0.510, True),
    "api_granite": ("Granite 4.2 30B", 0.373, True),
    "api_command": ("Command A Plus (replies mostly empty; invalid)", 0.335, False),
    "api_snowball01": ("Snowball v0.1", 0.205, True),
}
OURS = {"mochi_sft"}
# Label positions for the crowded upper-right of the scatter, in points from each marker.
LABEL_OFFSETS = {"api_nemotron": (-6, -13), "api_qwen": (-6, 7), "api_muse": (-6, -13), "api_k2": (-6, -15),
                 "api_inkling": (-8, 12), "api_mistral": (8, 12), "api_glm": (8, -12), "api_trinity": (6, -13)}
LADDER = {"sft_d512": "Mix25 d512", "sft_d768": "Mix25 d768", "sft_d1024": "Mix25 d1024", "sft_d1536": "Mix25 d1536",
          "snowflake_sft_d512": "Snowflake d512", "snowflake_sft_d768": "Snowflake d768", "snowball_sft": "Snowball SFT 10.05"}
CELLS = [("none", 0.0)] + [(m, h) for m in ("truncation", "masking") for h in (0.25, 0.5, 0.75, 1.0)]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
RESAMPLES = 4000


def load(directory: Path, keep: set[str]) -> pd.DataFrame:
    table = pd.concat([pd.read_csv(p, dtype={"passed": str}) for p in sorted(directory.glob("*.csv"))])
    table = table.dropna(subset=["passed"])
    table = table[table["item_id"].isin(keep)]
    table["hint"] = table["hint"].astype(float).round(2)
    table["exact"] = table["passed"].str.strip().map(lambda bits: bits.count("1") / len(bits))
    return table.drop_duplicates(["model", "method", "hint", "item_id"], keep="last")


def episode_ci(frame: pd.DataFrame, column: str, rng: np.random.Generator) -> tuple[float, float, float]:
    per = frame.groupby("episode")[column].agg(["sum", "count"])
    sums, counts = per["sum"].to_numpy(), per["count"].to_numpy()
    picks = rng.integers(0, len(sums), (2000, len(sums)))
    boots = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return float(frame[column].mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def correlations(f1: np.ndarray, resolve: np.ndarray, rng: np.random.Generator) -> dict:
    def both(x, y):
        if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
            return np.nan, np.nan
        return float(np.corrcoef(x, y)[0, 1]), float(spearmanr(x, y)[0])

    pearson, spearman = both(f1, resolve)
    draws = np.array([both(f1[i], resolve[i]) for i in rng.integers(0, len(f1), (RESAMPLES, len(f1)))])
    return {"models": len(f1), "pearson": pearson, "pearson_lo": np.nanquantile(draws[:, 0], 0.025),
            "pearson_hi": np.nanquantile(draws[:, 0], 0.975), "spearman": spearman,
            "spearman_lo": np.nanquantile(draws[:, 1], 0.025), "spearman_hi": np.nanquantile(draws[:, 1], 0.975)}


def main() -> None:
    api_dir, ladder_dir, subset, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    keep = set(json.load(open(subset))["keep"])
    table = pd.concat([load(api_dir, keep), load(ladder_dir, keep)])
    rng = np.random.default_rng(0)
    rows = []
    for model in [*MODELS, *LADDER]:
        for method, hint in CELLS:
            frame = table[(table["model"] == model) & (table["method"] == method) & (table["hint"] == hint)]
            if frame.empty:
                continue
            row = {"model": model, "method": method, "H": hint, "items": len(frame)}
            for column in ("f1", "exact", "parsed"):
                if frame[column].notna().all():
                    row[column], row[f"{column}_lo"], row[f"{column}_hi"] = episode_ci(frame, column, rng)
            row["cap_hit"] = frame["truncated"].sum() / (8 * len(frame))
            rows.append(row)
    cells = pd.DataFrame(rows)
    cells.to_csv(out / "model_cells.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 400,
                           "display.float_format", "{:.3f}".format):
        print(cells.to_string(index=False))

        corr_rows = []
        for method, hint in CELLS:
            cell = cells[(cells["method"] == method) & (cells["H"] == hint) & (cells["items"] == len(keep))]
            f1 = cell.set_index("model")["f1"]
            for label, exclude in (("all scored", set()), ("without Mochi-SFT", OURS)):
                names = [m for m, (_, _, used) in MODELS.items() if used and m in f1.index and m not in exclude]
                if len(names) < 3:
                    continue
                stats = correlations(f1[names].to_numpy(), np.array([MODELS[m][1] for m in names]), rng)
                corr_rows.append({"method": method, "H": hint, "set": label, **stats})
        corr = pd.DataFrame(corr_rows)
        corr.to_csv(out / "model_corr.csv", index=False)
        print(corr.to_string(index=False))

    h0 = cells[(cells["method"] == "none") & (cells["items"] == len(keep))].set_index("model")
    fig, (ax, side) = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True, gridspec_kw={"width_ratios": [5, 1.4]})
    for model, (name, resolve, used) in MODELS.items():
        if model not in h0.index:
            continue
        row = h0.loc[model]
        color = "#eb6834" if model in OURS else ("#2a78d6" if used else "white")
        ax.errorbar(resolve, row["f1"], yerr=[[row["f1"] - row["f1_lo"]], [row["f1_hi"] - row["f1"]]], fmt="o", ms=7,
                    color=color, mec=INK if not used else color, ecolor=MUTED, lw=1, zorder=3)
        ax.annotate(name, (resolve, row["f1"]), textcoords="offset points", xytext=LABEL_OFFSETS.get(model, (6, 5)),
                    fontsize=8, color=INK, ha="right" if LABEL_OFFSETS.get(model, (6, 5))[0] < 0 else "left")
    for i, (model, name) in enumerate(m for m in LADDER.items() if m[0] in h0.index):
        row = h0.loc[model]
        side.errorbar(0, row["f1"], yerr=[[row["f1"] - row["f1_lo"]], [row["f1_hi"] - row["f1"]]], fmt="s", ms=5,
                      color=MUTED, ecolor=MUTED, lw=1)
        side.annotate(name, (0, row["f1"]), textcoords="offset points", xytext=(7, -3), fontsize=7.5, color=INK)
    side.set_xlim(-0.3, 2.2)
    side.set_xticks([0])
    side.set_xticklabels(["resolve rate\nnot measured"], fontsize=8)
    side.set_title("Our rungs", fontsize=10, loc="left")
    used_rows = [(MODELS[m][1], h0.loc[m, "f1"]) for m in MODELS if MODELS[m][2] and m in h0.index]
    if len(used_rows) >= 3:
        x, y = np.array(used_rows).T
        fig.suptitle(f"H=0 next-action F1 vs SWE-bench Pro 200 resolve rate: Pearson {np.corrcoef(x, y)[0, 1]:.2f}, "
                     f"Spearman {spearmanr(x, y)[0]:.2f} ({len(x)} models; hollow points excluded)", fontsize=10.5, x=0.01,
                     ha="left")
    ax.set_xlabel("SWE-bench Pro 200 resolve rate (mini-swe-agent, marin-2026-11-30)")
    ax.set_ylabel("Next-action token F1 at H=0 (387 items, 95% CI over episodes)")
    for a in (ax, side):
        a.grid(color=GRID, lw=0.6)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "f1_vs_swebench.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    cmap, norm = plt.cm.viridis, plt.Normalize(0.2, 1.0)
    for ax, method in zip(axes, ("truncation", "masking"), strict=True):
        for model, name in LADDER.items():
            rows_ = cells[(cells["model"] == model) & cells["method"].isin(["none", method])].sort_values("H")
            if len(rows_) > 1:
                ax.plot(rows_["H"], rows_["f1"], "-", color="#b9b8b2", lw=1.2, zorder=1,
                        label="Our ladder rungs" if model == "sft_d512" else None)
            if model == "snowball_sft" and len(rows_) > 1:
                ax.plot(rows_["H"], rows_["f1"], "--s", color=INK, lw=1.8, ms=4, zorder=4, label="Snowball SFT 10.05")
        for model, (name, resolve, _) in MODELS.items():
            rows_ = cells[(cells["model"] == model) & cells["method"].isin(["none", method])].sort_values("H")
            if rows_.empty:
                continue
            style = dict(color="#eb6834", lw=2.4, ls="--", marker="*", ms=9, zorder=5) if model in OURS else dict(
                color=cmap(norm(resolve)), lw=1.8, marker="o", ms=4, zorder=3)
            ax.plot(rows_["H"], rows_["f1"], label=f"{name} ({resolve:.2f})", **style)
        ax.set_title(method.capitalize(), fontsize=10, loc="left")
        ax.set_xlabel("Hint level H (share of the target command revealed)")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Next-action token F1 (387 items)")
    axes[0].set_ylim(bottom=0)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), title="Model (resolve rate)")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, label="SWE-bench Pro 200 resolve rate", pad=0.27,
                 fraction=0.025)
    fig.suptitle("Next-action F1 by hint level; line colour = SWE-bench Pro 200 resolve rate", fontsize=11, x=0.01, ha="left")
    fig.savefig(out / "hint_curves_by_resolve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
