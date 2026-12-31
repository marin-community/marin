# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the recorded evidence of the ``#155`` Lean campaign for the cohorts an audit is about.

The campaign archives one small parquet per shard beside the rollout records: the
``pool_task_key``, ``task_id``, ``trial``, ``outcome``, ``error`` and the task's own
evidence. That is what the live dispatch saw per task, so it is the record a repair is
justified against, and it needs no rollout reader.
"""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

ARCHIVES = ("s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-v2/archives",)
"""Where the campaign keeps one directory per shard, with its evidence beside its records."""

EVIDENCE_FILE = "evidence.parquet"
NAME_NEEDLES = ("goedel", "proofnet", "lean-reference-repair")
"""A shard's directory names its source or its campaign, so unrelated shards need no read."""

ERROR_CHARS = 300
"""Characters of a recorded error kept: the compiler's first diagnostic, not a log."""


@dataclass(frozen=True)
class Record:
    """One recorded trial of one pool key."""

    shard: str
    key: str
    source: str
    trial: str
    outcome: str
    error: str


def shard_directories(root: str, needles: Sequence[str] = NAME_NEEDLES) -> list[str]:
    """The shard directories below ``root`` whose name mentions one of ``needles``."""
    return sorted(
        str(path) for path in StoragePath(root).ls() if path.isdir() and any(n in path.name.lower() for n in needles)
    )


def records(shard: str) -> list[Record]:
    """Every trial ``shard`` recorded, or none when the shard kept no evidence."""
    path = StoragePath(f"{shard}/{EVIDENCE_FILE}")
    if not path.exists():
        return []
    table = pq.read_table(pa.BufferReader(path.read_bytes()), columns=["task_id", "trial", "outcome", "error"])
    name = shard.rsplit("/", 1)[-1]
    return [
        Record(
            shard=name,
            key=str(row["task_id"]),
            source=str(row["task_id"]).partition(":")[0],
            trial=str(row["trial"]),
            outcome=str(row["outcome"]),
            error=str(row["error"])[:ERROR_CHARS],
        )
        for row in table.to_pylist()
    ]


def read_all(root: str, jobs: int) -> tuple[list[Record], Counter]:
    """Every record of the cohort's shards, and how many reads failed."""
    directories = shard_directories(root)
    failures: Counter = Counter()
    read: list[Record] = []

    def one(directory: str) -> list[Record]:
        try:
            return records(directory)
        except (OSError, ValueError, pa.ArrowException) as failure:
            failures[type(failure).__name__] += 1
            return []

    with ThreadPoolExecutor(jobs) as pool:
        for found in pool.map(one, directories):
            read.extend(found)
    return read, failures


def summarize(found: Sequence[Record]) -> dict[str, dict[str, int]]:
    """The outcomes and error classes of each cohort, by pool source."""
    summary: dict[str, dict[str, Counter]] = {}
    for record in found:
        counts = summary.setdefault(record.source, {"outcomes": Counter(), "errors": Counter()})
        counts["outcomes"][record.outcome] += 1
        if record.error and record.error != "None":
            counts["errors"][record.error] += 1
    return {
        source: {"outcomes": dict(counts["outcomes"]), "errors": dict(counts["errors"].most_common(10))}
        for source, counts in summary.items()
    }


def collect(root: str, jobs: int = 16, cohorts: Sequence[str] = ()) -> dict:
    """The campaign's records for ``cohorts`` (or every Lean cohort when none is named)."""
    found, failures = read_all(root, jobs)
    if cohorts:
        found = [record for record in found if record.source in cohorts]
    keys = {record.key for record in found}
    return {
        "root": root,
        "read_failures": dict(failures),
        "records": len(found),
        "keys": len(keys),
        "summary": summarize(found),
        "rows": [
            {
                "key": record.key,
                "source": record.source,
                "trial": record.trial,
                "outcome": record.outcome,
                "error": record.error,
            }
            for record in sorted(found, key=lambda record: (record.source, record.key, record.trial))
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--root", action="append", help="an archives directory; defaults to ARCHIVES")
    parser.add_argument("--cohort", action="append", help="a pool source prefix to keep; defaults to every Lean one")
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    document = {
        "roots": [collect(root, args.jobs, args.cohort or ()) for root in args.root or ARCHIVES],
    }
    StoragePath(args.out).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"summaries": [root["summary"] for root in document["roots"]]}, sort_keys=True)[:3000])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
