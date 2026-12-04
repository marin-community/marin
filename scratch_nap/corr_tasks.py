"""Per-task relation between H=0 next-action F1 and SWE-bench Pro 200 resolve outcomes (scratch).

For each (F1 model, resolve run) pair: Pearson (point-biserial when the outcome is binary) and Spearman between a
task's mean H=0 F1 over its probe items and the task's resolve outcome (mean reward over the run's graded trials),
with a 95% bootstrap over tasks; mean F1 on resolved vs unresolved tasks; and the same by step position.

Usage: python -m scratch_nap.corr_tasks <csv dir> <subset.json> <resolve_trials.csv> <out csv>
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RESOLVE_RUNS = {
    "Mochi-SFT": "pipeline-mochi-sft-step400407-swebench-pro-200-610b54574e6a51bbb83d7367926844d5-893498dcec77-a1",
    "Snowball v0.1": "pipeline-marin-snowball-67b-a2b-v0.1-swebench-pro-200-fe318efeea725594bc70d3935749bcf4-555230ea30e3-a1",
}
PAIRS = [("mochi_sft", "Mochi-SFT"), ("snowball_sft", "Snowball v0.1"), ("snowball_sft", "Mochi-SFT"),
         ("mochi_sft", "Snowball v0.1"), ("sft_d512", "Mochi-SFT"), ("sft_d768", "Mochi-SFT"),
         ("sft_d1024", "Mochi-SFT"), ("sft_d1536", "Mochi-SFT"), ("snowflake_sft_d512", "Mochi-SFT"),
         ("snowflake_sft_d768", "Mochi-SFT"), ("sft_d1536", "Snowball v0.1"), ("snowflake_sft_d768", "Snowball v0.1")]
POSITIONS = {"all": range(10), "early (bins 0-2)": range(0, 3), "mid (bins 3-6)": range(3, 7), "late (bins 7-9)": range(7, 10)}
RESAMPLES = 4000


def stats(f1: np.ndarray, outcome: np.ndarray, rng: np.random.Generator) -> dict:
    def both(x, y):
        if np.std(x) == 0 or np.std(y) == 0:
            return np.nan, np.nan
        return float(np.corrcoef(x, y)[0, 1]), float(spearmanr(x, y)[0])

    pearson, spearman = both(f1, outcome)
    draws = np.array([both(f1[i], outcome[i]) for i in rng.integers(0, len(f1), (RESAMPLES, len(f1)))])
    resolved = outcome >= 0.5
    gaps = []
    for i in rng.integers(0, len(f1), (RESAMPLES, len(f1))):
        r = resolved[i]
        if r.any() and not r.all():
            gaps.append(f1[i][r].mean() - f1[i][~r].mean())
    return {"tasks": len(f1), "resolved": int(resolved.sum()), "pearson": pearson,
            "pearson_lo": np.nanquantile(draws[:, 0], 0.025), "pearson_hi": np.nanquantile(draws[:, 0], 0.975),
            "spearman": spearman, "spearman_lo": np.nanquantile(draws[:, 1], 0.025),
            "spearman_hi": np.nanquantile(draws[:, 1], 0.975), "f1_resolved": f1[resolved].mean(),
            "f1_unresolved": f1[~resolved].mean(), "gap": f1[resolved].mean() - f1[~resolved].mean(),
            "gap_lo": np.quantile(gaps, 0.025), "gap_hi": np.quantile(gaps, 0.975)}


def main() -> None:
    csv_dir, subset, trials_path, out = sys.argv[1:5]
    keep = set(json.load(open(subset))["keep"])
    table = pd.concat([pd.read_csv(p, dtype={"passed": str}) for p in sorted(Path(csv_dir).glob("*.csv"))])
    table = table[(table["method"] == "none") & table["item_id"].isin(keep)]
    table = table.drop_duplicates(["model", "item_id"], keep="last")
    trials = pd.read_csv(trials_path).dropna(subset=["reward"])
    rng = np.random.default_rng(0)
    rows = []
    for f1_model, resolve_name in PAIRS:
        outcome = trials[trials["run"] == RESOLVE_RUNS[resolve_name]].groupby("task")["reward"].mean()
        for position, bins in POSITIONS.items():
            items = table[(table["model"] == f1_model) & table["position"].isin(list(bins))]
            f1 = items.groupby("episode")["f1"].mean()
            joined = pd.concat([f1.rename("f1"), outcome.rename("outcome")], axis=1, join="inner")
            row = {"f1_model": f1_model, "resolve_of": resolve_name, "position": position,
                   **stats(joined["f1"].to_numpy(), joined["outcome"].to_numpy(), rng)}
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(out, index=False)
    with pd.option_context("display.width", 260, "display.max_columns", 30, "display.max_rows", 200,
                           "display.float_format", "{:.3f}".format):
        print(result.to_string(index=False))
    for name, run in RESOLVE_RUNS.items():
        outcome = trials[trials["run"] == run].groupby("task")["reward"].agg(["mean", "count"])
        ours = outcome[outcome.index.isin(set(table["episode"]))]
        print(f"{name}: {len(ours)} of our tasks; outcome values {ours['mean'].value_counts().sort_index().to_dict()}; "
              f"trials per task {ours['count'].value_counts().sort_index().to_dict()}; "
              f"resolve on our tasks {ours['mean'].mean():.3f} vs all 200 {outcome['mean'].mean():.3f}")


if __name__ == "__main__":
    main()
