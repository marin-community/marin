"""Per-label coverage and accuracy (655 problems, percent-answer problems excluded) with 95% bootstrap CIs.

All CSV parts of a label (label.csv, label.b.csv, label.fill.csv, ...) are merged; an E reply counts as incorrect.
Usage: python summary.py <results dir>
"""

import collections
import csv
import random
import sys
from pathlib import Path

EXCLUDED = {"2255", "2276", "2341"}
LEVELS = (0.0, 0.5, 0.8, 1.0)


def ci(values: list[float], draws: int = 2000) -> tuple[float, float]:
    rng = random.Random(0)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws)]


def main() -> None:
    labels = collections.defaultdict(dict)
    errors = collections.Counter()
    for path in sorted(Path(sys.argv[1]).glob("*.csv")):
        label = path.name.split(".")[0]
        with open(path) as handle:
            for row in csv.DictReader(handle):
                bits = (row["passed"] or "").strip()
                if not bits or row["problem_id"] in EXCLUDED:
                    continue
                key = (row["method"], round(float(row["hint"]), 1), row["problem_id"])
                labels[label][key] = bits.count("1") / len(bits)
                errors[label] += bits.count("E")
    for label, cells in labels.items():
        print(f"{label}: {len(cells)} prompt rows (full coverage 13,755), E replies {errors[label]}")
        for method in ("none", "truncation", "masking"):
            for level in (0.0,) if method == "none" else LEVELS[1:]:
                values = [v for (m, h, _), v in cells.items() if m == method and h == level]
                if values:
                    lo, hi = ci(values)
                    print(f"  {method:10s} H={level:.1f} n={len(values)}  {sum(values) / len(values):.4f} [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
