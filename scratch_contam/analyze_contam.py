"""Readout for the hinted-OlympiadBench contamination test: per rung, each contaminated SFT against the clean SFT.

Reads local copies of the result CSVs (completion matrix) for the clean SFT (``mix25_sft_<size>``) and each arm
(``contam_<size>_<arm>``), over the 655-problem population. Prints, per arm and cell, accuracy and the paired
difference from the clean SFT with a 95% bootstrap CI over problems, and the dose-response of number corruption
for unhinted and each hint level. Plots hint curves with one line per dose (plus train-on-test) per rung.

Usage: python analyze_contam.py <results dir> <out dir> [sizes ...]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXCLUDED = {2255, 2276, 2341}
ARMS = [("sft", "clean SFT (p=0)", 0.0), ("num25", "numbers 25%", 0.25), ("num50", "numbers 50%", 0.5),
        ("num75", "numbers 75%", 0.75), ("num100", "numbers 100%", 1.0), ("tot1x", "train-on-test 1×", None),
        ("tot4x", "train-on-test 4×", None), ("tot", "train-on-test 16×", None)]
# Line colour and style per non-corruption arm: train-on-test doses in deepening orange (dashed).
SPECIAL_STYLE = {"tot1x": ("#f6b37a", "--"), "tot4x": ("#f08c43", "--"), "tot": ("#d4581c", "--")}
CELLS = [("none", 0.0), ("truncation", 0.5), ("truncation", 1.0), ("masking", 0.5), ("masking", 0.8), ("masking", 1.0)]
RESAMPLES = 2000


def label(size: str, arm: str) -> str:
    return f"mix25_sft_{size}" if arm == "sft" else f"contam_{size}_{arm}"


def load(results: Path, name: str) -> pd.DataFrame | None:
    paths = [p for p in results.glob(f"{name}.*csv") if "_chat" not in p.name] + list(results.glob(f"{name}.csv"))
    frames = [pd.read_csv(p, dtype={"passed": str}) for p in sorted(set(paths)) if p.stat().st_size]
    if not frames:
        return None
    t = pd.concat(frames).dropna(subset=["passed"])
    t["problem_id"] = t["problem_id"].astype(int)
    t = t[~t["problem_id"].isin(EXCLUDED)]
    t["hint"] = t["hint"].astype(float).round(1)
    t = t.drop_duplicates(["method", "hint", "problem_id"], keep="last")
    t["rate"] = t["passed"].str.strip().map(lambda b: b.count("1") / len(b))
    return t


def cell(t: pd.DataFrame, method: str, hint: float) -> pd.Series:
    rows = t[(t["method"] == method) & (t["hint"] == hint)] if hint > 0 else t[t["method"] == "none"]
    return rows.set_index("problem_id")["rate"]


def paired(a: pd.Series, b: pd.Series, rng: np.random.Generator) -> tuple[float, float, float]:
    common = a.index.intersection(b.index)
    d = (b[common] - a[common]).to_numpy()
    boots = d[rng.integers(0, len(d), size=(RESAMPLES, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def readout(results: Path, size: str, out: Path) -> None:
    tables = {arm: load(results, label(size, arm)) for arm, _, _ in ARMS}
    clean = tables["sft"]
    assert clean is not None, f"missing clean SFT for {size}"
    rng = np.random.default_rng(0)
    print(f"\n== {size}: accuracy (diff vs clean SFT, 95% CI) ==")
    print("arm".ljust(20) + "".join(f"{m[:5]} H={h:<4}".ljust(30) for m, h in CELLS))
    for arm, name, _ in ARMS:
        t = tables[arm]
        if t is None:
            print(name.ljust(20) + "(not available yet)")
            continue
        parts = []
        for m, h in CELLS:
            acc = cell(t, m, h).mean()
            if arm == "sft":
                parts.append(f"{acc:.4f}".ljust(30))
            else:
                d, lo, hi = paired(cell(clean, m, h), cell(t, m, h), rng)
                parts.append(f"{acc:.4f} ({d:+.4f} [{lo:+.4f},{hi:+.4f}])".ljust(30))
        print(name.ljust(20) + "".join(parts))

    colors = plt.cm.viridis_r(np.linspace(0.05, 0.85, 5))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, method in zip(axes, ("truncation", "masking"), strict=True):
        corruption_colors = iter(colors)
        for arm, name, p in ARMS:
            t = tables[arm]
            color, ls = SPECIAL_STYLE.get(arm) or (next(corruption_colors), "-")
            if t is None:
                continue
            rows = t[t["method"].isin(["none", method])]
            c = rows.groupby("hint")["rate"].agg(["mean", "std", "count"]).reset_index()
            half = 1.96 * c["std"].fillna(0) / np.sqrt(c["count"])
            ax.plot(c["hint"], c["mean"], ls, marker="o", ms=3.5, lw=1.8, color=color, label=name)
            ax.fill_between(c["hint"], c["mean"] - half, c["mean"] + half, color=color, alpha=0.15, lw=0)
        ax.set_title(f"{size} — {method}", fontsize=10, loc="left")
        ax.set_xlabel("hint level H (0 = unhinted)")
        ax.grid(color="#e4e3de", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("OlympiadBench accuracy (655 problems, 95% CI)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"Mix25 {size} SFT under contamination: hinted OlympiadBench by hint level", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    path = out / f"contam_{size}_hint_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)

    doses = [(p, tables[arm]) for arm, _, p in ARMS if p is not None and tables[arm] is not None]
    if len(doses) >= 3:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        base = {cell_: cell(clean, *cell_).mean() for cell_ in CELLS}
        for (m, h), color in zip(CELLS, plt.cm.tab10(np.arange(len(CELLS))), strict=True):
            xs = [p for p, _ in doses]
            ys = [cell(t, m, h).mean() / base[(m, h)] if base[(m, h)] > 0 else np.nan for _, t in doses]
            ax.plot(xs, ys, "-o", color=color, label="unhinted" if m == "none" else f"{m} H={h}")
        ax.set_xlabel("probability each SFT number is corrupted")
        ax.set_ylabel("accuracy relative to clean SFT")
        ax.set_title(f"{size}: number-corruption dose-response", fontsize=10, loc="left")
        ax.grid(color="#e4e3de", lw=0.6)
        ax.legend(frameon=False, fontsize=7.5)
        fig.tight_layout()
        path = out / f"contam_{size}_dose_response.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print("wrote", path)


def main() -> None:
    results, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for size in sys.argv[3:] or ["d512", "d768"]:
        readout(results, size, out)


if __name__ == "__main__":
    main()
