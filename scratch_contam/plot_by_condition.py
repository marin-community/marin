"""Contamination effect by condition: one panel per contamination arm, one line per model size.

Rows = hint method (truncation, masking); columns = contamination condition. Each line is the paired change in
hinted OlympiadBench accuracy against that size's clean SFT, by hint level, with a 95% bootstrap band over the
655 problems. Reuses the loaders from analyze_contam.py.

Usage: python plot_by_condition.py <results dir> <out png>
"""

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

spec = importlib.util.spec_from_file_location("ac", Path(__file__).with_name("analyze_contam.py"))
ac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ac)

SIZES = ["d512", "d768", "d1024", "d1536"]
CONDITIONS = [("num25", "numbers 25%"), ("num50", "numbers 50%"), ("num75", "numbers 75%"), ("num100", "numbers 100%"),
              ("tot1x", "train-on-test 1×"), ("tot4x", "train-on-test 4×"), ("tot", "train-on-test 16×")]
METHODS = ["truncation", "masking"]
HINTS = [round(h, 1) for h in np.arange(0, 1.01, 0.1)]


def effect(clean, arm, method: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means, los, his = [], [], []
    for h in HINTS:
        m = "none" if h == 0 else method
        d, lo, hi = ac.paired(ac.cell(clean, m, h), ac.cell(arm, m, h), rng)
        means.append(d), los.append(lo), his.append(hi)
    return np.array(means), np.array(los), np.array(his)


def main() -> None:
    results, out = Path(sys.argv[1]), Path(sys.argv[2])
    rng = np.random.default_rng(0)
    colors = dict(zip(SIZES, plt.cm.viridis(np.linspace(0.08, 0.82, len(SIZES))), strict=True))
    clean = {s: ac.load(results, ac.label(s, "sft")) for s in SIZES}
    fig, axes = plt.subplots(len(METHODS), len(CONDITIONS), figsize=(3.1 * len(CONDITIONS), 6.6), sharex=True, sharey="row")
    for col, (arm, title) in enumerate(CONDITIONS):
        for row, method in enumerate(METHODS):
            ax = axes[row, col]
            ax.axhline(0, color="#1f1f1e", lw=0.8)
            for size in SIZES:
                table = ac.load(results, ac.label(size, arm))
                if table is None:
                    continue
                mean, lo, hi = effect(clean[size], table, method, rng)
                ax.plot(HINTS, mean, "-o", ms=3, lw=1.7, color=colors[size], label=size)
                ax.fill_between(HINTS, lo, hi, color=colors[size], alpha=0.18, lw=0)
            if row == 0:
                ax.set_title(title, fontsize=10, loc="left")
            if col == 0:
                ax.set_ylabel(f"{method}: Δ accuracy vs clean SFT")
            if row == len(METHODS) - 1:
                ax.set_xlabel("hint level H")
            ax.set_xticks([0, 0.5, 1.0])
            ax.grid(color="#e4e3de", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle(
        "Contamination effect on hinted OlympiadBench by condition (paired vs each size's clean SFT, 655 problems, 95% CI)",
        fontsize=11, x=0.01, ha="left",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print("wrote", out)


if __name__ == "__main__":
    main()
