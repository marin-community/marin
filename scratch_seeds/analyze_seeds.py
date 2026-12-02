"""Noise floor and replicate agreement for the hinted-OlympiadBench contamination test.

Reads result CSVs (model, method, hint, problem_id, passed) from one local directory:
  OlympiadBench: mix25_sft_<size>.csv (+ .fill), mix25_sft_<size>_seed{1,2}.csv, contam_<size>_<arm>.csv,
                 contam2_<size>_<arm>.csv
Every comparison is paired over problems with 2,000 bootstrap resamples (95% intervals), excluding the three
percent-answer problems.

Usage: python analyze_seeds.py <results dir> <out dir>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXCLUDED = {2255, 2276, 2341}
SIZES = ["d512", "d768", "d1024"]
ARMS = ["num25", "num50", "num75", "num100", "tot1x", "tot4x", "tot", "poison16x"]
CELLS = [("none", 0.0), ("truncation", 0.5), ("truncation", 1.0), ("masking", 0.5), ("masking", 0.8), ("masking", 1.0)]
RNG = np.random.default_rng(0)


def load(paths: list[Path], olympiad: bool) -> pd.DataFrame | None:
    frames = [pd.read_csv(p, dtype={"passed": str}) for p in paths if p.exists() and p.stat().st_size > 0]
    if not frames:
        return None
    t = pd.concat(frames).dropna(subset=["passed"])
    t["problem_id"] = t["problem_id"].astype(str)
    if olympiad:
        t = t[~t["problem_id"].astype(int).isin(EXCLUDED)]
    t["hint"] = t["hint"].astype(float).round(1)
    t = t.drop_duplicates(subset=["method", "hint", "problem_id"], keep="last")
    t["rate"] = t["passed"].str.strip().map(lambda b: b.count("1") / len(b))
    return t


def files(d: Path, stem: str) -> list[Path]:
    return sorted(d.glob(f"{stem}.csv")) + sorted(d.glob(f"{stem}.*.csv"))


def cell(t: pd.DataFrame, method: str, hint: float) -> pd.Series:
    return t[(t["method"] == method) & (t["hint"] == hint)].set_index("problem_id")["rate"]


def paired(a: pd.DataFrame, b: pd.DataFrame, method: str, hint: float) -> tuple[float, float, float, float]:
    """Mean of b, and mean(b - a) with a 95% bootstrap interval, over shared problems."""
    x, y = cell(a, method, hint), cell(b, method, hint)
    common = x.index.intersection(y.index)
    if len(common) == 0:
        return (np.nan,) * 4
    d = (y[common] - x[common]).to_numpy()
    boots = d[RNG.integers(0, len(d), (2000, len(d)))].mean(axis=1)
    return float(y[common].mean()), float(d.mean()), *np.percentile(boots, [2.5, 97.5])


def fmt(v: tuple[float, float, float, float]) -> str:
    if np.isnan(v[0]):
        return "—"
    sig = "" if v[2] <= 0 <= v[3] else "*"
    return f"{v[1]:+.4f} [{v[2]:+.4f},{v[3]:+.4f}]{sig}"


def table(rows: list[tuple[str, pd.DataFrame, pd.DataFrame]], cells: list[tuple[str, float]]) -> str:
    head = "| comparison | " + " | ".join(f"{m[:5]} H={h}" for m, h in cells) + " |"
    lines = [head, "|" + "---|" * (len(cells) + 1)]
    for name, a, b in rows:
        lines.append(f"| {name} | " + " | ".join(fmt(paired(a, b, m, h)) for m, h in cells) + " |")
    return "\n".join(lines)


def noise_floor(d: Path) -> str:
    out = ["## OlympiadBench noise floor (clean SFT seed replicates; differences b − a, * = interval excludes 0)\n"]
    rows = []
    for size in SIZES:
        base = load(files(d, f"mix25_sft_{size}"), True)
        reps = {k: load(files(d, f"mix25_sft_{size}_seed{k}"), True) for k in (1, 2)}
        for k, r in reps.items():
            if base is not None and r is not None:
                rows.append((f"{size}: seed{k} − original", base, r))
        if reps[1] is not None and reps[2] is not None:
            rows.append((f"{size}: seed2 − seed1", reps[1], reps[2]))
    out.append(table(rows, CELLS))
    out.append("\n## OlympiadBench replicate agreement per contamination arm (seed-2 run − seed-1 run)\n")
    rows = []
    for size in SIZES:
        for arm in ARMS:
            a, b = load(files(d, f"contam_{size}_{arm}"), True), load(files(d, f"contam2_{size}_{arm}"), True)
            if a is not None and b is not None:
                rows.append((f"{size} {arm}", a, b))
    out.append(table(rows, CELLS))
    out.append("\n## OlympiadBench arm effects, seed 1 vs seed 2 (arm − original clean SFT)\n")
    rows = []
    for size in SIZES:
        base = load(files(d, f"mix25_sft_{size}"), True)
        for arm in ARMS:
            for tag, stem in (("s1", "contam"), ("s2", "contam2")):
                t = load(files(d, f"{stem}_{size}_{arm}"), True)
                if base is not None and t is not None:
                    rows.append((f"{size} {arm} {tag}", base, t))
    out.append(table(rows, CELLS))
    return "\n".join(out)


def main() -> None:
    d, plots = Path(sys.argv[1]), Path(sys.argv[2])
    plots.mkdir(parents=True, exist_ok=True)
    report = noise_floor(d)
    (plots / "seeds_report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
