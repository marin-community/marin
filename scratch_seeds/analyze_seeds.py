"""Noise floor and replicate agreement for the contamination test, plus the hinted-GSM8K dose-response.

Reads result CSVs (model, method, hint, problem_id, passed) from one local directory:
  OlympiadBench: mix25_sft_<size>.csv (+ .fill), mix25_sft_<size>_seed{1,2}.csv, contam_<size>_<arm>.csv,
                 contam2_<size>_<arm>.csv
  GSM8K:         gsm8k/sft_<size>.csv, gsm8k/contam_<size>_<arm>.csv, gsm8k/mix25_sft_<size>_seed<k>.csv,
                 gsm8k/contam2_<size>_<arm>.csv
Every comparison is paired over problems with 2,000 bootstrap resamples (95% intervals). OlympiadBench excludes
the three percent-answer problems.

Usage: python analyze_seeds.py <results dir> <plot dir>
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def gsm8k(d: Path, plots: Path) -> str:
    g = d / "gsm8k"
    cells = [("none", 0.0), ("truncation", 0.5), ("truncation", 1.0), ("masking", 0.5), ("masking", 0.8), ("masking", 1.0)]
    out = ["\n## Hinted GSM8K: accuracy of the clean SFT, and arm − clean (paired over 256 problems)\n"]
    for size in SIZES:
        base = load(files(g, f"sft_{size}"), False)
        if base is None:
            continue
        out.append(f"\n### {size}: clean SFT " + ", ".join(f"{m[:5]} H={h} {cell(base, m, h).mean():.3f}" for m, h in cells))
        rows = [(f"{size} {arm}", base, t) for arm in ARMS if (t := load(files(g, f"contam_{size}_{arm}"), False)) is not None]
        rows += [(f"{size} seed{k}", base, t) for k in (1, 2) if (t := load(files(g, f"mix25_sft_{size}_seed{k}"), False)) is not None]
        rows += [(f"{size} {arm} s2", base, t) for arm in ARMS if (t := load(files(g, f"contam2_{size}_{arm}"), False)) is not None]
        out.append(table(rows, cells))
        dose_plot(base, {p: load(files(g, f"contam_{size}_num{p}"), False) for p in (25, 50, 75, 100)}, size, plots)
        curve_plot(base, {arm: load(files(g, f"contam_{size}_{arm}"), False) for arm in ARMS}, size, plots)
    return "\n".join(out)


def dose_plot(base: pd.DataFrame, arms: dict[int, pd.DataFrame | None], size: str, plots: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for (m, h), color in zip(CELLS, plt.cm.tab10(np.arange(len(CELLS))), strict=True):
        xs, ys, lo, hi = [0.0], [cell(base, m, h).mean()], [np.nan], [np.nan]
        for p, t in sorted(arms.items()):
            if t is None:
                continue
            mean, _, a, b = paired(base, t, m, h)
            xs.append(p / 100)
            ys.append(mean)
        ax.plot(xs, ys, "-o", color=color, label="unhinted" if m == "none" else f"{m} H={h}")
    ax.set_xlabel("probability each SFT number is corrupted")
    ax.set_ylabel("GSM8K accuracy")
    ax.set_title(f"{size}: hinted GSM8K under number corruption", fontsize=10, loc="left")
    ax.grid(color="#e4e3de", lw=0.6)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(plots / f"gsm8k_{size}_dose_response.png", dpi=150)
    plt.close(fig)


def curve_plot(base: pd.DataFrame, arms: dict[str, pd.DataFrame | None], size: str, plots: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    series = [("clean SFT", base, "#1f1f1e", "-")]
    colors = plt.cm.viridis(np.linspace(0.15, 0.9, 4))
    for (arm, color) in zip(["num25", "num50", "num75", "num100"], colors, strict=True):
        if arms.get(arm) is not None:
            series.append((f"numbers {arm[3:]}%", arms[arm], color, "-"))
    for arm, color in (("tot1x", "#f4a582"), ("tot4x", "#e86e3a"), ("tot", "#b2182b"), ("poison16x", "#2166ac")):
        if arms.get(arm) is not None:
            series.append((arm, arms[arm], color, "--"))
    for ax, method in zip(axes, ("truncation", "masking"), strict=True):
        for label, t, color, ls in series:
            rows = t[t["method"].isin(["none", method])].groupby("hint")["rate"].mean()
            ax.plot(rows.index, rows.values, ls, marker="o", ms=3.5, color=color, label=label)
        ax.set_title(f"{size} — {method}", fontsize=10, loc="left")
        ax.set_xlabel("hint level H (0 = unhinted)")
        ax.grid(color="#e4e3de", lw=0.6)
    axes[0].set_ylabel("GSM8K accuracy (256 problems)")
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(plots / f"gsm8k_{size}_hint_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    d, plots = Path(sys.argv[1]), Path(sys.argv[2])
    plots.mkdir(parents=True, exist_ok=True)
    report = noise_floor(d) + "\n" + gsm8k(d, plots)
    (plots / "seeds_report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
