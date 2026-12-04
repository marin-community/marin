"""Fit hinted scaling laws to next-action token F1 and forecast the target models at H=0 (scratch).

The score per item is its mean token F1 over 8 rollouts, in place of accuracy. Two ladders on the 387-item subset:
Mix25 SFT d512-d1536 -> Mochi-SFT (with d1536 held out from d512-d1024 first) and Snowflake SFT -> Snowball SFT.
Intervals resample episodes (items of one episode are correlated), refitting every law on each draw.

Capability is log10 training FLOPs. Mix25: the logged pretraining FLOPs times 1.3577 (LCE +34% tokens, SFT +1.77%, at
the pretraining FLOPs per token, as in plot_stage_vs_flops.py); Mochi's logged value already includes its LCE phases,
so only the SFT share is added. Snowflake/Snowball: the lce-262k FLOPs of fit_snowflake.py plus the SFT tokens
(7.55B for the Snowflakes, 10.51B for Snowball) at the pretraining FLOPs per token. Long-context cost is ignored.

Usage: python -m scratch_nap.fit_nap <csv dir> <subset.json> <out dir> [--resamples N]
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from marin.scaling_laws.hinted_fit import ForecastKind, HintMethod, LadderFit, LadderScores, ScoreCells, fit_ladder

METHODS = {HintMethod.TRUNCATION: "truncation", HintMethod.MASKING: "masking"}
KINDS = [ForecastKind.MASKING, ForecastKind.TRUNCATION, ForecastKind.HINTED_ENSEMBLE, ForecastKind.SIGMOID_BASELINE]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
SERIES = {ForecastKind.MASKING: "#2a78d6", ForecastKind.TRUNCATION: "#eb6834",
          ForecastKind.HINTED_ENSEMBLE: "#1baf7a", ForecastKind.SIGMOID_BASELINE: "#6b6a64"}
LABEL = {ForecastKind.MASKING: "Masking law, H=0", ForecastKind.TRUNCATION: "Truncation law, H=0",
         ForecastKind.HINTED_ENSEMBLE: "Hinted ensemble", ForecastKind.SIGMOID_BASELINE: "Sigmoid baseline"}
MIX25_STAGES = 1 + 0.34 + 0.0177
SNOWFLAKE_SFT_TOKENS, SNOWBALL_SFT_TOKENS = 7.55e9, 10.51e9


@dataclass(frozen=True)
class Ladder:
    name: str
    title: str
    rungs: dict[str, float]  # model label in the CSVs -> training FLOPs
    rung_names: dict[str, str]
    target: str
    target_name: str
    target_flops: float


LADDERS = [
    Ladder(
        name="mix25", title="Mix25 SFT ladder → Mochi-SFT",
        rungs={"sft_d512": 1.00161e19 * MIX25_STAGES, "sft_d768": 5.48053e19 * MIX25_STAGES,
               "sft_d1024": 2.73590e20 * MIX25_STAGES, "sft_d1536": 1.83131e21 * MIX25_STAGES},
        rung_names={"sft_d512": "d512", "sft_d768": "d768", "sft_d1024": "d1024", "sft_d1536": "d1536"},
        target="mochi_sft", target_name="Mochi-SFT", target_flops=2.79981e24 * MIX25_STAGES / 1.34,
    ),
    Ladder(
        name="snowflake", title="Snowflake SFT ladder → Snowball SFT",
        rungs={"snowflake_sft_d512": 1.5639e20 * (1 + SNOWFLAKE_SFT_TOKENS / 105_825_435_648),
               "snowflake_sft_d768": 8.7136e20 * (1 + SNOWFLAKE_SFT_TOKENS / 308_518_322_176),
               "snowflake_sft_d1024": 1.2120e21 * (1 + SNOWFLAKE_SFT_TOKENS / 250_758_561_792)},
        rung_names={"snowflake_sft_d512": "d512", "snowflake_sft_d768": "d768", "snowflake_sft_d1024": "d1024"},
        target="snowball_sft", target_name="Snowball SFT", target_flops=1.650e23 * (1 + SNOWBALL_SFT_TOKENS / 9.93e12),
    ),
    # The contamination study's clean arms: the same lce-262k bases with 10% of the Snowflake SFT token budget. Kept
    # apart from the full-budget rungs; Snowball SFT (full budget) is an out-of-recipe target for this ladder.
    Ladder(
        name="snowflake_clean10", title="Snowflake clean arms (10% SFT budget) → Snowball SFT (full budget)",
        rungs={"snowflake_clean10_d512": 1.5639e20 * (1 + 0.1 * SNOWFLAKE_SFT_TOKENS / 105_825_435_648),
               "snowflake_clean10_d768": 8.7136e20 * (1 + 0.1 * SNOWFLAKE_SFT_TOKENS / 308_518_322_176),
               "snowflake_clean10_d1024": 1.2120e21 * (1 + 0.1 * SNOWFLAKE_SFT_TOKENS / 250_758_561_792)},
        rung_names={"snowflake_clean10_d512": "d512", "snowflake_clean10_d768": "d768",
                    "snowflake_clean10_d1024": "d1024"},
        target="snowball_sft", target_name="Snowball SFT", target_flops=1.650e23 * (1 + SNOWBALL_SFT_TOKENS / 9.93e12),
    ),
]


def load(directory: Path, keep: set[str]) -> pd.DataFrame:
    table = pd.concat([pd.read_csv(p, dtype={"passed": str}) for p in sorted(directory.glob("*.csv"))])
    table = table.dropna(subset=["passed"])
    table = table[table["item_id"].isin(keep)]
    table["hint"] = table["hint"].astype(float).round(2)
    table["exact"] = table["passed"].str.strip().map(lambda bits: bits.count("1") / len(bits))
    return table.drop_duplicates(["model", "method", "hint", "item_id"], keep="last")


def ladder_scores(table: pd.DataFrame, rungs: dict[str, float], items: list[str]) -> LadderScores:
    def cells(frame: pd.DataFrame) -> ScoreCells:
        wide = frame.pivot_table(index=["model", "hint"], columns="item_id", values="f1").reindex(columns=items)
        if wide.isna().any().any():
            raise ValueError("missing items in a cell")
        caps = np.array([np.log10(rungs[model]) for model, _ in wide.index])
        return ScoreCells(caps, np.array([hint for _, hint in wide.index]), wide.to_numpy())

    subset = table[table["model"].isin(rungs)]
    return LadderScores(
        unhinted=cells(subset[subset["method"] == "none"]),
        hinted={method: cells(subset[subset["method"] == name]) for method, name in METHODS.items()},
        bits_per_byte=None,
    )


def episode_draws(episodes: np.ndarray, n_resamples: int, seed: int) -> list[np.ndarray]:
    """Item-index resamples that draw whole episodes with replacement."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(episodes == e) for e in np.unique(episodes)]
    return [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(n_resamples)]


def forecast(scores: LadderScores, target_cap: float, observed: np.ndarray, draws: list[np.ndarray]) -> pd.DataFrame:
    """Point forecast, forecast interval and error (with an interval that also resamples the observation)."""
    point = fit_ladder(scores).forecasts(target_cap)
    samples = [(fit_ladder(scores.take_problems(d)).forecasts(target_cap), observed[d].mean()) for d in draws]
    rows = []
    for kind in KINDS:
        values = np.array([s[kind] for s, _ in samples])
        errors = values - np.array([o for _, o in samples])
        rows.append({"forecaster": kind.value, "forecast": point[kind], "lo": np.quantile(values, 0.025),
                     "hi": np.quantile(values, 0.975), "observed": observed.mean(), "error": point[kind] - observed.mean(),
                     "error_lo": np.quantile(errors, 0.025), "error_hi": np.quantile(errors, 0.975)})
    return pd.DataFrame(rows)


def cell_ci(frame: pd.DataFrame, column: str, draws_by_item: list[pd.Index]) -> tuple[float, float, float]:
    values = frame.set_index("item_id")[column]
    boots = [values.reindex(d).mean() for d in draws_by_item]
    return float(values.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def cell_table(table: pd.DataFrame, models: list[str], draws_by_item: list[pd.Index]) -> pd.DataFrame:
    rows = []
    for model in models:
        for (method, hint), frame in table[table["model"] == model].groupby(["method", "hint"]):
            row = {"model": model, "method": method, "H": hint}
            for column in ("f1", "exact", "parsed"):
                row[column], row[f"{column}_lo"], row[f"{column}_hi"] = cell_ci(frame, column, draws_by_item)
            rows.append(row)
    return pd.DataFrame(rows)


def plot_hint_curves(ladder: Ladder, cells: pd.DataFrame, out: Path) -> None:
    present = [m for m in ladder.rungs if m in set(cells["model"])]
    colors = plt.cm.viridis(np.linspace(0.08, 0.82, len(present)))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    target = cells[(cells["model"] == ladder.target) & (cells["method"] == "none")].iloc[0]
    for ax, name in zip(axes, ("truncation", "masking"), strict=True):
        for color, model in zip(colors, present, strict=True):
            rows = cells[(cells["model"] == model) & cells["method"].isin(["none", name])].sort_values("H")
            ax.plot(rows["H"], rows["f1"], "-o", color=color, ms=4, lw=1.8,
                    label=f"{ladder.rung_names[model]} ({ladder.rungs[model]:.1e})".replace("e+", "e"))
            ax.fill_between(rows["H"], rows["f1_lo"], rows["f1_hi"], color=color, alpha=0.18, lw=0)
        curve = cells[(cells["model"] == ladder.target) & cells["method"].isin(["none", name])].sort_values("H")
        if len(curve) > 1:
            ax.plot(curve["H"], curve["f1"], "--o", color=INK, ms=4, lw=1.8,
                    label=f"{ladder.target_name} ({ladder.target_flops:.1e})".replace("e+", "e"))
            ax.fill_between(curve["H"], curve["f1_lo"], curve["f1_hi"], color=INK, alpha=0.10, lw=0)
        ax.axhline(target["f1"], color=INK, ls=":", lw=1.2,
                   label=f"{ladder.target_name} at H=0" if len(curve) > 1 else
                   f"{ladder.target_name} at H=0 ({ladder.target_flops:.1e})".replace("e+", "e"))
        ax.axhspan(target["f1_lo"], target["f1_hi"], color=INK, alpha=0.07, lw=0)
        ax.set_title(name.capitalize(), fontsize=10, loc="left")
        ax.set_xlabel("Hint level H (share of the target command revealed)")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Next-action token F1 (387 items, 95% CI over episodes)")
    axes[0].set_ylim(bottom=0)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle(f"{ladder.title}: next-action F1 by hint level (training FLOPs in brackets)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def law_curves(fit: LadderFit, grid: np.ndarray) -> dict[ForecastKind, np.ndarray]:
    curves = {ForecastKind.MASKING: fit.joint[HintMethod.MASKING].predict(grid, 0.0),
              ForecastKind.TRUNCATION: fit.joint[HintMethod.TRUNCATION].predict(grid, 0.0),
              ForecastKind.SIGMOID_BASELINE: fit.sigmoid_baseline.predict(grid)}
    curves[ForecastKind.HINTED_ENSEMBLE] = (curves[ForecastKind.MASKING] + curves[ForecastKind.TRUNCATION]) / 2
    return curves


def plot_panel(ax, scores: LadderScores, all_caps: np.ndarray, all_f1: np.ndarray, names: list[str], target_cap: float,
               result: pd.DataFrame, target_name: str, star: bool) -> None:
    fit = fit_ladder(scores)
    fitted = len(scores.unhinted.capability)
    grid = np.linspace(all_caps[0] - 0.2, target_cap + 0.25, 300)
    for kind, y in law_curves(fit, grid).items():
        ax.plot(grid, y, color=SERIES[kind], lw=2, ls="--" if kind is ForecastKind.SIGMOID_BASELINE else "-", label=LABEL[kind])
    by_kind = result.set_index("forecaster")
    for offset, kind in zip((-0.06, -0.02, 0.02, 0.06), KINDS, strict=True):
        row = by_kind.loc[kind.value]
        ax.errorbar(target_cap + offset, row["forecast"], yerr=[[row["forecast"] - row["lo"]], [row["hi"] - row["forecast"]]],
                    fmt="D", color="white", mec=SERIES[kind], ecolor=SERIES[kind], mew=1.6, ms=6, lw=1.2, zorder=6)
    ax.plot(all_caps[:fitted], all_f1[:fitted], "o", color=INK, ms=6, mec="white", mew=1, label="Unhinted, fitted rungs", zorder=5)
    observed = by_kind["observed"].iloc[0]
    if star:
        ax.plot(target_cap, observed, "*", color="#f2c12e", mec=INK, mew=1.4, ms=15, zorder=8, label=f"{target_name} observed")
    else:
        ax.plot(target_cap, observed, "o", color="white", ms=8, mec=INK, mew=1.6, zorder=7, label="Unhinted, held out")
    ax.plot([], [], "D", color="white", mec=INK, mew=1.4, ms=6, label="Forecasts at target (95% over episodes)")
    ax.axvline(all_caps[fitted - 1] + 0.05, color=MUTED, lw=0.8, ls=":")
    text = "\n".join([f"{target_name} observed {observed:.3f}"]
                     + [f"{LABEL[k].split(',')[0].lower()}: {by_kind.loc[k.value, 'forecast']:.3f} "
                        f"({by_kind.loc[k.value, 'error']:+.3f})" for k in KINDS])
    ax.text(0.03, 0.97, text, transform=ax.transAxes, fontsize=8, color=INK, va="top")
    ticks = list(all_caps[:fitted]) + [target_cap]
    labels = names[:fitted] + [target_name]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{n}\n{10**t:.0e}".replace("e+", "e") for n, t in zip(labels, ticks, strict=True)], fontsize=7.5)
    ax.set_xlabel("Training compute (FLOPs)")
    ax.set_ylim(0, 0.7)
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_dir")
    ap.add_argument("subset")
    ap.add_argument("out")
    ap.add_argument("--resamples", type=int, default=200)
    ap.add_argument("--curves-only", action="store_true", help="redraw the hint-curve plots and cell tables; skip the fits")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = load(Path(args.csv_dir), set(json.load(open(args.subset))["keep"]))
    items = sorted(table["item_id"].unique())
    episodes = table.drop_duplicates("item_id").set_index("item_id")["episode"].reindex(items).to_numpy()
    draws = episode_draws(episodes, args.resamples, seed=0)
    draws_by_item = [pd.Index(np.array(items)[d]) for d in draws]
    results = []
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 300,
                           "display.float_format", "{:.3f}".format):
        for ladder in LADDERS:
            rungs = {m: f for m, f in ladder.rungs.items() if m in set(table["model"])}
            models = list(rungs)
            if len(models) < 2:
                print(f"\n===== {ladder.title}: skipped, {len(models)} rung(s) scored =====")
                continue
            cells = cell_table(table, [*models, ladder.target], draws_by_item)
            cells.to_csv(out / f"{ladder.name}_cells.csv", index=False)
            print(f"\n===== {ladder.title}: rungs {[ladder.rung_names[m] for m in models]} =====")
            print(cells.to_string(index=False))
            plot_hint_curves(ladder, cells, out / f"next_action_hint_curves_{ladder.name}.png")
            if args.curves_only:
                continue

            def h0(model: str) -> np.ndarray:
                rows = table[(table["model"] == model) & (table["method"] == "none")]
                return rows.set_index("item_id")["f1"].reindex(items).to_numpy()

            caps = np.array([np.log10(rungs[m]) for m in models])
            f1 = np.array([h0(m).mean() for m in models])
            names = [ladder.rung_names[m] for m in models]
            target_cap = float(np.log10(ladder.target_flops))
            panels = []
            if len(models) >= 3:
                held = models[-1]
                fit_rungs = {m: rungs[m] for m in models[:-1]}
                scores = ladder_scores(table, fit_rungs, items)
                result = forecast(scores, float(caps[-1]), h0(held), draws)
                result.insert(0, "target", f"{ladder.rung_names[held]} (held out; fit {names[0]}-{names[-2]})")
                panels.append((scores, float(caps[-1]), result, ladder.rung_names[held], False,
                               f"Held-out {ladder.rung_names[held]}, fit on {names[0]}–{names[-2]}"))
            scores = ladder_scores(table, rungs, items)
            result = forecast(scores, target_cap, h0(ladder.target), draws)
            result.insert(0, "target", f"{ladder.target_name} (fit {names[0]}-{names[-1]})")
            panels.append((scores, target_cap, result, ladder.target_name, True,
                           f"{ladder.target_name}, fit on {'all ' + str(len(models)) + ' rungs' if len(models) > 2 else 'two rungs (not a real fit)'}"))
            fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.8), squeeze=False)
            for ax, (panel_scores, cap, panel_result, name, star, title) in zip(axes[0], panels, strict=True):
                plot_panel(ax, panel_scores, caps, f1, names, cap, panel_result, name, star)
                ax.set_title(title, fontsize=10, loc="left")
                panel_result.insert(0, "ladder", ladder.name)
                results.append(panel_result)
                print(panel_result.to_string(index=False))
            axes[0][0].set_ylabel("Unhinted next-action token F1")
            axes[0][-1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
            fig.suptitle(f"{ladder.title}: H=0 F1 forecasts (hollow) vs observed", fontsize=11, x=0.02, ha="left")
            fig.tight_layout()
            fig.savefig(out / f"next_action_forecasts_{ladder.name}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
    if results:
        pd.concat(results).to_csv(out / "forecasts.csv", index=False)


if __name__ == "__main__":
    main()
