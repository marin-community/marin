# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize one region's judgment shards without reading traces across regions."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from rigging.filesystem.buckets import filesystem_for

from experiments.post_training.loop_rubric_judge.score import SHARED_SERIES_RUN_PREFIXES

LENGTH_BINS = (512, 2048, 8192, 32768)


@dataclass
class SeriesCoverage:
    generated_traces: int = 0
    rollouts_with_conversations: int = 0
    raw_attempts: int | None = 0
    scored: int = 0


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
        "errors": dict(Counter(row["error"] for row in rows if row["error"])),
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
    keys = sorted(fs.find(base))
    for key in keys:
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
    coverage_runs = {}
    coverage_series = defaultdict(SeriesCoverage)
    for key in keys:
        if not key.endswith("/coverage.json"):
            continue
        entry = json.loads(fs.cat(key))
        run, counts = entry["run"], entry["results"]
        name = run["run"]
        memberships = (
            ["91"]
            if "unique_records" in run
            else (["105", "115"] if name.startswith(SHARED_SERIES_RUN_PREFIXES) else [run["series"]])
        )
        denominator = run["unique_records"] if "unique_records" in run else counts["generated_rollouts"]
        scored = counts.get("scored", 0)
        coverage_runs[name] = {
            **entry,
            "series_memberships": memberships,
            "generated_traces": denominator,
            "scored_fraction": scored / denominator if denominator else None,
        }
        if not entry["coverage_complete"]:
            continue
        for membership in memberships:
            aggregate = coverage_series[membership]
            aggregate.generated_traces += denominator
            aggregate.rollouts_with_conversations += counts.get("rollouts_with_conversations", denominator)
            if "raw_attempts" in counts and aggregate.raw_attempts is not None:
                aggregate.raw_attempts += counts["raw_attempts"]
            else:
                aggregate.raw_attempts = None
            aggregate.scored += scored
    coverage_summary = {
        name: (
            asdict(counts)
            | {
                "scored_fraction": counts.scored / counts.generated_traces if counts.generated_traces else None,
                "scored_fraction_of_conversations": (
                    counts.scored / counts.rollouts_with_conversations if counts.rollouts_with_conversations else None
                ),
                "scored_fraction_of_attempts": counts.scored / counts.raw_attempts if counts.raw_attempts else None,
            }
        )
        for name, counts in coverage_series.items()
    }
    examples = []
    for name, group in sorted(series.items()):
        # Shared-series rows appear once in the example table.
        group = [row for row in group if row["series"] == name]
        negative = sorted(
            [row for row in group if row["reward"] is not None and row["reward"] < 0], key=lambda r: r["key"]
        )
        positive = sorted(
            [row for row in group if row["reward"] is not None and row["reward"] > 0],
            key=lambda r: r["generated_tokens"],
        )
        failed = [row for row in group if row["reward"] is None]
        selected = (
            negative[:2] + ([positive[0], positive[len(positive) // 2], positive[-1]] if positive else []) + failed[:1]
        )
        for row in selected:
            examples.append(
                {
                    field: row[field]
                    for field in ("key", "series", "run", "generated_tokens", "reward", "categories", "error")
                }
            )
    result = {
        "input": args.input,
        "series": {name: distribution(rows) for name, rows in series.items()},
        "arms": {"/".join(key): distribution(rows) for key, rows in arms.items()},
        "runs": {"/".join(key): distribution(rows) for key, rows in runs.items()},
        "examples": examples,
        "coverage": {"series": coverage_summary, "runs": coverage_runs},
    }
    destination, key = filesystem_for(args.output + "/summary.json")
    destination.pipe(key, json.dumps(result, allow_nan=False).encode())
    readme = Path(__file__).with_name("results-schema.md").read_text()
    destination, key = filesystem_for(args.output + "/README.md")
    destination.pipe(key, readme.encode())
    print(json.dumps({name: result[name] for name in ("input", "series", "arms")}, allow_nan=False), flush=True)
    print(json.dumps({"coverage": coverage_summary}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
