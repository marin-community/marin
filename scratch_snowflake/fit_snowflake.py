"""Fit hinted scaling laws to the Snowflake hinted OlympiadBench ladder; forecast held-out d1024 and Snowball at H=0.

Usage: python fit_snowflake.py <results dir> <snowball observed accuracy>

Capability is log10 pre-training FLOPs, C = 3 * fpt * D as in marin#10753: fpt from Levanter's lm_flops_per_token
(8K, every fourth layer global, LM head included), D the logged cumulative tokens at the end of lce-262k, scaled so
d1024 matches #10753's 1.212e21; Snowball is #10753's 1.650e23 (see flops2.py). Problems 2255, 2276 and 2341
(percent answers, graded load-dependently) are excluded; replies graded E count as incorrect.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from marin.scaling_laws.hinted_fit import HintMethod, LadderScores, ScoreCells, bootstrap_forecasts, fit_ladder

TRAINING_FLOPS = {"d512": 1.5639e20, "d768": 8.7136e20, "d1024": 1.2120e21}
TARGET_CAPABILITY = float(np.log10(1.650e23))
TARGET_NAME = "Snowball base"
RUNGS = ["d512", "d768", "d1024"]
EXCLUDED = {2255, 2276, 2341}
METHODS = {HintMethod.TRUNCATION: "truncation", HintMethod.MASKING: "masking"}
PREFIX = "snowflake_"


def capability(rung: str) -> float:
    return float(np.log10(TRAINING_FLOPS[rung]))


def load(results: Path) -> pd.DataFrame:
    frames = [
        pd.read_csv(p, dtype={"passed": str})
        for p in sorted(results.glob(f"{PREFIX}d*.csv"))
        if p.stat().st_size and "_chat" not in p.name
    ]
    table = pd.concat(frames)
    table = table[table["passed"].notna()]
    table["rate"] = table["passed"].str.strip().map(lambda bits: bits.count("1") / len(bits))
    table["rung"] = table["model"].str.removeprefix(PREFIX)
    table["hint"] = table["hint"].astype(float).round(1)
    table["problem_id"] = table["problem_id"].astype(int)
    table = table[~table["problem_id"].isin(EXCLUDED) & table["rung"].isin(RUNGS)]
    return table.drop_duplicates(["rung", "method", "hint", "problem_id"])


def ladder(table: pd.DataFrame, rungs: list[str]) -> LadderScores:
    problems = sorted(table["problem_id"].unique())

    def cells(frame: pd.DataFrame) -> ScoreCells:
        wide = frame.pivot_table(index=["rung", "hint"], columns="problem_id", values="rate").reindex(columns=problems)
        wide = wide.dropna()
        caps = np.array([capability(rung) for rung, _ in wide.index])
        hints = np.array([hint for _, hint in wide.index])
        return ScoreCells(caps, hints, wide.to_numpy())

    subset = table[table["rung"].isin(rungs)]
    return LadderScores(
        unhinted=cells(subset[subset["method"] == "none"]),
        hinted={method: cells(subset[subset["method"] == name]) for method, name in METHODS.items()},
        bits_per_byte=None,
    )


def main() -> None:
    results, observed_target = Path(sys.argv[1]), float(sys.argv[2])
    table = load(results)
    observed = table[table["method"] == "none"].groupby("rung")["rate"].mean()
    print("unhinted accuracy:", {r: round(observed[r], 4) for r in RUNGS})
    print("capability (log10 FLOPs):", {r: round(capability(r), 2) for r in RUNGS}, TARGET_NAME, round(TARGET_CAPABILITY, 2))
    held_out = fit_ladder(ladder(table, RUNGS[:2])).forecasts(capability(RUNGS[-1]))
    print(f"\nHeld-out {RUNGS[-1]} at H=0, fitting {RUNGS[0]}-{RUNGS[-2]}; observed {observed[RUNGS[-1]]:.4f}")
    for kind, value in held_out.items():
        print(f"  {kind:18s} {value:.4f}  error {value - observed[RUNGS[-1]]:+.4f}")
    boot = bootstrap_forecasts(ladder(table, RUNGS), TARGET_CAPABILITY, n_resamples=50, seed=0)
    print(f"\n{TARGET_NAME} at H=0, fitting all rungs (90% bootstrap over problems); observed {observed_target:.4f}")
    for kind in boot.point:
        lo, hi = boot.interval(kind, 0.9)
        print(f"  {kind:18s} {boot.point[kind]:.4f}  [{lo:.4f}, {hi:.4f}]  error {boot.point[kind] - observed_target:+.4f}")


if __name__ == "__main__":
    main()
