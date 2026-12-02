"""Pre-register forecasts of a target rung's hinted-OlympiadBench accuracy under each SFT contamination arm.

For each arm (clean SFT, number corruption 25/50/75/100%, train-on-test 16x), fit on the given source rungs and
forecast the target rung:

(a) hinted joint laws (truncation, masking; the ladder fit code, marin.scaling_laws.hinted_fit) at H=0, plus the
    masking law's prediction of the masking H=0.8 and H=1 cells and the truncation law's H=1 cell;
(b) the sigmoid baseline on unhinted accuracy only;
(c) delta transfer: the target's measured clean-SFT accuracy per cell plus the arm's effect (arm minus clean, per
    problem) extrapolated linearly in capability from the source rungs.

Capability is log10 of the run's logged cumulative training FLOPs (pretraining + LCE + SFT,
``throughput/total_gflops`` x 1e9 at the SFT's final step). Intervals are 90% bootstrap intervals over problems
(the same problem resample across rungs and arms). 655 problems (percent-answer problems excluded).

Usage: python preregister.py <results dir> <target> <source rung> ... > preregistered_<target>.md
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from marin.scaling_laws.hinted_fit import HintMethod, LadderScores, ScoreCells, fit_ladder

# Logged cumulative FLOPs at each clean SFT's final step (tracker_metrics.jsonl of hinted-sft25-<size>).
TRAINING_FLOPS = {"d512": 2.21969e19, "d768": 1.49149e20, "d1024": 7.71252e20}
# d1536 has no finished SFT yet: base pretraining 1.83131e21 x 2.85, the logged SFT/base ratio trend (d512 2.22,
# d768 2.72, d1024 2.82), until the clean d1536 SFT logs its own total.
TRAINING_FLOPS["d1536"] = 1.83131e21 * 2.85
EXCLUDED = {2255, 2276, 2341}
ARMS = [("sft", "clean SFT"), ("num25", "numbers 25%"), ("num50", "numbers 50%"), ("num75", "numbers 75%"),
        ("num100", "numbers 100%"), ("tot", "train-on-test 16x"), ("tot1x", "train-on-test 1x"), ("tot4x", "train-on-test 4x"), ("poison16x", "poisoned train-on-test 16x")]
METHODS = {HintMethod.TRUNCATION: "truncation", HintMethod.MASKING: "masking"}
CELLS = [("none", 0.0), ("truncation", 1.0), ("masking", 0.8), ("masking", 1.0)]
RESAMPLES = 40
# Set PREREG_ARMS=tot1x,... to forecast a subset of arms (e.g. an arm added after the main pre-registration).
ARM_FILTER = [a for a in os.environ.get("PREREG_ARMS", "").split(",") if a]
SEED = 0


def label(size: str, arm: str) -> str:
    return f"mix25_sft_{size}" if arm == "sft" else f"contam_{size}_{arm}"


def load(results: Path, name: str) -> pd.DataFrame:
    paths = sorted({*results.glob(f"{name}.csv"), *results.glob(f"{name}.*.csv")})
    frames = [pd.read_csv(p, dtype={"passed": str}) for p in paths if "_chat" not in p.name and p.stat().st_size]
    if not frames:
        raise FileNotFoundError(f"no results for {name} in {results}")
    t = pd.concat(frames).dropna(subset=["passed"])
    t["problem_id"] = t["problem_id"].astype(int)
    t = t[~t["problem_id"].isin(EXCLUDED)]
    t["hint"] = t["hint"].astype(float).round(1)
    t = t.drop_duplicates(["method", "hint", "problem_id"], keep="last")
    t["rate"] = t["passed"].str.strip().map(lambda b: b.count("1") / len(b))
    return t


def matrix(t: pd.DataFrame, method: str, problems: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hint levels and a (levels, problems) accuracy matrix for H=0 plus ``method``'s hinted cells."""
    rows = t[t["method"].isin(["none", method])]
    wide = rows.pivot_table(index="hint", columns="problem_id", values="rate").reindex(columns=problems)
    return wide.index.to_numpy(float), wide.to_numpy(float)


def cell_vector(t: pd.DataFrame, method: str, hint: float, problems: np.ndarray) -> np.ndarray:
    rows = t[t["method"] == "none"] if method == "none" else t[(t["method"] == method) & (t["hint"] == hint)]
    return rows.set_index("problem_id")["rate"].reindex(problems).to_numpy(float)


def ladder(tables: dict[str, pd.DataFrame], rungs: list[str], problems: np.ndarray, idx: np.ndarray) -> LadderScores:
    def cells(method: str) -> ScoreCells:
        caps, hints, accs = [], [], []
        for rung in rungs:
            levels, acc = matrix(tables[rung], method, problems)
            caps.append(np.full(len(levels), np.log10(TRAINING_FLOPS[rung])))
            hints.append(levels)
            accs.append(acc[:, idx])
        return ScoreCells(np.concatenate(caps), np.concatenate(hints), np.vstack(accs))

    unhinted = cells("truncation")
    keep = unhinted.hint == 0
    return LadderScores(
        unhinted=unhinted.take_cells(keep),
        hinted={m: cells(name) for m, name in METHODS.items()},
        bits_per_byte=None,
    )


def forecasts(tables: dict, rungs: list[str], target_clean: pd.DataFrame, clean: dict, problems, idx, target: str):
    """One set of forecasts for an arm, on the problem resample ``idx``."""
    target_cap = np.log10(TRAINING_FLOPS[target])
    fit = fit_ladder(ladder(tables, rungs, problems, idx))
    out = {}
    for kind, value in fit.forecasts(target_cap).items():
        out[f"law:{kind}"] = value
    out["law:masking@m0.8"] = float(fit.joint[HintMethod.MASKING].predict(target_cap, 0.8))
    out["law:masking@m1.0"] = float(fit.joint[HintMethod.MASKING].predict(target_cap, 1.0))
    out["law:truncation@t1.0"] = float(fit.joint[HintMethod.TRUNCATION].predict(target_cap, 1.0))
    caps = np.array([np.log10(TRAINING_FLOPS[r]) for r in rungs])
    for method, hint in CELLS:
        effects = np.array(
            [np.nanmean(cell_vector(tables[r], method, hint, problems)[idx] - cell_vector(clean[r], method, hint, problems)[idx]) for r in rungs]
        )
        slope = (effects[-1] - effects[-2]) / (caps[-1] - caps[-2])
        effect = effects[-1] + slope * (target_cap - caps[-1])
        if target_clean is None:
            out[f"delta-effect:{method}@{hint}"] = float(effect)
        else:
            base = np.nanmean(cell_vector(target_clean, method, hint, problems)[idx])
            out[f"delta:{method}@{hint}"] = float(np.clip(base + effect, 0.0, 1.0))
    return out


def main() -> None:
    results, target, rungs = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    clean = {r: load(results, label(r, "sft")) for r in rungs}
    try:
        target_clean = load(results, label(target, "sft"))
    except FileNotFoundError:
        target_clean = None  # delta transfer then records the forecast arm effect, to add to the measured clean value
    problems = np.array(sorted(set.intersection(*(set(t["problem_id"]) for t in clean.values()))))
    rng = np.random.default_rng(SEED)
    resamples = [np.arange(len(problems))] + [rng.integers(0, len(problems), len(problems)) for _ in range(RESAMPLES)]
    rows = []
    arms = [(a, n) for a, n in ARMS if a in ARM_FILTER] if ARM_FILTER else ARMS
    for arm, name in arms:
        tables = {r: load(results, label(r, arm)) for r in rungs}
        draws = [forecasts(tables, rungs, target_clean, clean, problems, idx, target) for idx in resamples]
        point = draws[0]
        lo = {k: np.quantile([d[k] for d in draws[1:]], 0.05) for k in point}
        hi = {k: np.quantile([d[k] for d in draws[1:]], 0.95) for k in point}
        rows.append((name, point, lo, hi))
        print(f"{name} done", file=sys.stderr)

    keys = list(rows[0][1])
    print(f"# Pre-registered forecasts: Mix25 {target} SFT under contamination (hinted OlympiadBench)\n")
    print(f"Fit on {', '.join(rungs)} (clean SFT and five contamination arms each); target {target}, whose contaminated")
    print("runs had not been evaluated when this file was written. Capability = log10 logged cumulative training FLOPs:")
    print(", ".join(f"{r} {TRAINING_FLOPS[r]:.3e}" for r in [*rungs, target]) + ".")
    print(f"Point forecast on all 655 problems, with a 90% bootstrap interval over problems ({RESAMPLES} resamples).")
    print(f"Delta transfer uses {target}'s measured clean-SFT cells as the base; `delta-effect` rows give the forecast")
    print("arm-minus-clean effect when the target's clean SFT was not yet measured.\n")
    print("Key: `law:<kind>` = H=0 forecast of the hinted joint laws / ensemble / sigmoid baseline;")
    print("`law:masking@m0.8` etc. = the joint law's prediction of that hinted cell; `delta:<method>@<H>` = delta transfer.\n")
    print("| forecast | " + " | ".join(name for name, *_ in rows) + " |")
    print("|---|" + "---|" * len(rows))
    for k in keys:
        print(f"| {k} | " + " | ".join(f"{p[k]:.4f} [{lo[k]:.4f}, {hi[k]:.4f}]" for _, p, lo, hi in rows) + " |")


if __name__ == "__main__":
    main()
