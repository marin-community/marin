# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize one region's judgment shards without reading traces across regions."""

import argparse
import gzip
import json
from collections import defaultdict
from statistics import mean

from rigging.filesystem.buckets import filesystem_for

LENGTH_BINS = (512, 2048, 8192, 32768)


def distribution(rows: list[dict]) -> dict:
    scored = [row for row in rows if row["reward"] is not None]
    positive = [row for row in scored if row["reward"] > 0]
    negative = [row for row in scored if row["reward"] < 0]
    bins = []
    lower = 0
    for upper in (*LENGTH_BINS, None):
        within = [
            row
            for row in scored
            if row["generated_tokens"] >= lower and (upper is None or row["generated_tokens"] < upper)
        ]
        clean = [row for row in within if row["reward"] > 0]
        bins.append(
            {
                "lower": lower,
                "upper": upper,
                "scored": len(within),
                "negative": sum(row["reward"] < 0 for row in within),
                "mean_positive_reward": mean(row["reward"] for row in clean) if clean else None,
            }
        )
        if upper is not None:
            lower = upper
    return {
        "attempted": len(rows),
        "scored": len(scored),
        "unscored": len(rows) - len(scored),
        "negative": len(negative),
        "negative_rate": len(negative) / len(scored) if scored else None,
        "positive": len(positive),
        "mean_positive_reward": mean(row["reward"] for row in positive) if positive else None,
        "archived_105": sum(row["archived_105_source"] is not None for row in rows),
        "length_bins": bins,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    fs, base = filesystem_for(args.input)
    series = defaultdict(list)
    runs = defaultdict(list)
    arms = defaultdict(list)
    seen = set()
    examples = []
    for key in sorted(fs.find(base)):
        if not key.endswith(".jsonl.gz") or "/part-" not in key:
            continue
        for line in gzip.decompress(fs.cat(key)).splitlines():
            row = json.loads(line)
            if row["key"] in seen:
                raise ValueError("duplicate stable trace key in judgment shards")
            seen.add(row["key"])
            for membership in row.get("series_memberships", [row["series"]]):
                series[membership].append(row)
                arms[(membership, row["arm"])].append(row)
            runs[(row["series"], row["run"])].append(row)
            if len(examples) < 20:
                examples.append(
                    {
                        name: row[name]
                        for name in ("key", "series", "run", "generated_tokens", "reward", "categories", "error")
                    }
                )
    result = {
        "input": args.input,
        "series": {name: distribution(rows) for name, rows in series.items()},
        "arms": {"/".join(key): distribution(rows) for key, rows in arms.items()},
        "runs": {"/".join(key): distribution(rows) for key, rows in runs.items()},
        "examples": examples,
    }
    destination, key = filesystem_for(args.output + "/summary.json")
    destination.pipe(key, json.dumps(result, allow_nan=False).encode())
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
