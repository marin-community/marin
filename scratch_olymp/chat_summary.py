"""H=0 chat-format accuracy with a 95% bootstrap CI over problems, plus the share of replies with no \\boxed answer.

Problems 2255, 2276 and 2341 are excluded, as in every other comparison.
Usage: python -m scratch_olymp.chat_summary <prefix>/<label> [...]   (reads <label>*.csv and *.completions.jsonl parts)
"""

import csv
import json
import sys

import fsspec
import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3

EXCLUDED = {"2255", "2276", "2341"}


def main() -> None:
    configure_coreweave_s3()
    rng = np.random.default_rng(0)
    for label in sys.argv[1:]:
        fs, root = fsspec.core.url_to_fs(label)
        stem = root.rsplit("/", 1)[-1]
        rates, unboxed, replies = {}, 0, 0
        for path in sorted(fs.glob(f"{root}*")):
            name = path.rsplit("/", 1)[-1]
            if not name.startswith(stem + "."):
                continue
            with fs.open(path, "r") as handle:
                if name.endswith(".csv"):
                    for row in csv.DictReader(handle):
                        bits = (row["passed"] or "").strip()
                        if bits and row["problem_id"] not in EXCLUDED:
                            rates[row["problem_id"]] = bits.count("1") / len(bits)
                elif name.endswith(".completions.jsonl"):
                    for line in handle:
                        record = json.loads(line)
                        if str(record["problem_id"]) in EXCLUDED:
                            continue
                        for text in record["completions"]:
                            replies += 1
                            unboxed += "\\boxed" not in text
        values = np.array(list(rates.values()))
        boot = values[rng.integers(0, len(values), size=(2000, len(values)))].mean(1)
        print(f"{stem}: n={len(values)} accuracy {values.mean():.4f} "
              f"[{np.percentile(boot, 2.5):.4f}, {np.percentile(boot, 97.5):.4f}]  no-\\boxed replies {unboxed}/{replies}")


if __name__ == "__main__":
    main()
