"""Base-vs-variant hinted OlympiadBench accuracy per method and hint level, with paired bootstrap CIs over problems.

Problems 2255, 2276 and 2341 (percent answers, which the base run graded inconsistently) are excluded everywhere.
A reply graded E counts as incorrect, as in the base accuracies.
Usage: python -m scratch_olymp.compare <base prefix>/<label> <variant prefix>/<label> [--levels 0,0.5,1]
"""

import argparse
import csv

import fsspec
import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3

EXCLUDED = {"2255", "2276", "2341"}
RESAMPLES = 2000


def rates(label: str) -> dict[tuple[str, float, str], tuple[float, int, int]]:
    """(method, hint, problem) -> (accuracy, passes, E count) from every CSV part of ``label``."""
    fs, root = fsspec.core.url_to_fs(label)
    out = {}
    for path in sorted(fs.glob(f"{root}*.csv")):
        if not path.rsplit("/", 1)[-1].startswith(root.rsplit("/", 1)[-1] + "."):
            continue
        with fs.open(path, "r") as handle:
            for row in csv.DictReader(handle):
                bits = (row["passed"] or "").strip()
                if not bits or row["problem_id"] in EXCLUDED:
                    continue
                key = (row["method"], round(float(row["hint"]), 1), row["problem_id"])
                out[key] = (bits.count("1") / len(bits), bits.count("1"), bits.count("E"))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("variant")
    parser.add_argument("--levels", default="0,0.5,1")
    args = parser.parse_args()
    configure_coreweave_s3()
    base, variant = rates(args.base), rates(args.variant)
    rng = np.random.default_rng(0)
    print(f"base rows {len(base)}  variant rows {len(variant)}  E replies base {sum(v[2] for v in base.values())} "
          f"variant {sum(v[2] for v in variant.values())}")
    levels = [float(x) for x in args.levels.split(",")]
    for method in ("none", "truncation", "masking"):
        for level in [0.0] if method == "none" else levels:
            if method != "none" and level == 0.0:
                continue
            keys = sorted(k for k in base if k[0] == method and k[1] == level and k in variant)
            if not keys:
                continue
            b = np.array([base[k][0] for k in keys])
            v = np.array([variant[k][0] for k in keys])
            idx = rng.integers(0, len(keys), size=(RESAMPLES, len(keys)))
            bb, vv, dd = b[idx].mean(1), v[idx].mean(1), (v - b)[idx].mean(1)
            ci = lambda x: f"[{np.percentile(x, 2.5):.4f}, {np.percentile(x, 97.5):.4f}]"  # noqa: E731
            print(f"{method:10s} H={level:.1f} n={len(keys):3d}  base {b.mean():.4f} {ci(bb)}  "
                  f"variant {v.mean():.4f} {ci(vv)}  delta {v.mean() - b.mean():+.4f} {ci(dd)}")


if __name__ == "__main__":
    main()
