# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the recorded ``#155`` rollouts of the Lean cohorts: who graded what, and why a grade failed.

A grade's ``INFRA_ERROR`` status is what a broken frozen reference produces: the
grader raises before it reads a reply, so the pipeline records an infrastructure
error instead of a score. This reports each task key's recorded grades, with the
first diagnostic, so a key whose reference cannot compile is distinguishable
from a key whose replies simply did not prove the theorem.
"""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE
from rigging.filesystem.storage_path import StoragePath

SEEDTASKS_PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks"
"""Where the ``#155`` pool and its rollout archives live."""

ROOT_PREFIXES = ("rollouts-",)
"""Rollout archive roots, named by campaign; the pool itself sits beside them."""

TASK_PREFIXES = ("goedel_v3:", "marcusm117_proofnet_verified_fuzzed:")
"""The ``TASK_ID`` prefixes of the Lean cohorts, as the pool spells them."""

COLUMNS = ("task_id", "harness", "outcome", "failure", "grades")
REASON_CHARS = 400
"""Characters of a grade's reason kept: the grader's first diagnostic, not its whole log."""


@dataclass
class KeyEvidence:
    """Every recorded grade of one task key."""

    key: str
    attempts: int = 0
    statuses: Counter = field(default_factory=Counter)
    scores: Counter = field(default_factory=Counter)
    reasons: Counter = field(default_factory=Counter)

    def record(self, attempt: dict) -> None:
        self.attempts += 1
        grades = attempt.get("grades") or []
        if not grades:
            self.statuses["ungraded"] += 1
            if failure := attempt.get("failure"):
                self.reasons[json.dumps(failure)[:REASON_CHARS]] += 1
            return
        for grade in grades:
            self.statuses[str(grade.get("status"))] += 1
            self.scores[str(grade.get("score"))] += 1
            reason = grade.get("reason") or grade.get("detail_json") or ""
            if reason:
                self.reasons[str(reason)[:REASON_CHARS]] += 1

    def document(self) -> dict:
        return {
            "attempts": self.attempts,
            "statuses": dict(self.statuses),
            "scores": dict(self.scores),
            "reasons": dict(self.reasons.most_common(5)),
        }


def archive_roots(prefix: str = SEEDTASKS_PREFIX) -> list[str]:
    """The rollout archive roots below ``prefix``."""
    return sorted(str(path) for path in StoragePath(prefix).ls() if path.isdir() and path.name.startswith(ROOT_PREFIXES))


def matching_shards(root: str, prefixes: Sequence[str] = TASK_PREFIXES) -> tuple[list[str], int]:
    """The shards of ``root`` that hold a row of the cohorts, and how many shards it has.

    A shard's name does not repeat its source, so this reads the ``task_id`` column alone
    first: an archive holds thousands of shards, and only a handful hold these keys.
    """
    view = ReadView(root)
    shards = view.list_shards(ROLLOUT_ATTEMPTS_TABLE)
    batches_by_shard = view.shard_batches(ROLLOUT_ATTEMPTS_TABLE, columns=("task_id",), batch_size=1024)
    found = []
    for shard, batches in zip(shards, batches_by_shard, strict=True):
        with closing(batches):
            holds = any(
                str(row["task_id"]).startswith(tuple(prefixes)) for batch in batches for row in batch.rows.to_pylist()
            )
        if holds:
            found.append(shard.path)
    return found, len(shards)


def attempts(root: str, paths: Sequence[str], prefixes: Sequence[str] = TASK_PREFIXES) -> Iterator[dict]:
    """Every attempt row of ``paths``, a batch at a time, with its recorded grades."""
    view = ReadView(root)
    shards = view.list_shards(ROLLOUT_ATTEMPTS_TABLE)
    wanted = set(paths)
    batches_by_shard = view.shard_batches(ROLLOUT_ATTEMPTS_TABLE, columns=COLUMNS, batch_size=256)
    for shard, batches in zip(shards, batches_by_shard, strict=True):
        if shard.path not in wanted:
            continue
        with closing(batches):
            for batch in batches:
                for row in batch.rows.to_pylist():
                    if str(row["task_id"]).startswith(tuple(prefixes)):
                        yield row


def evidence(root: str) -> tuple[dict[str, KeyEvidence], list[str], int]:
    """Each Lean task key's recorded grades in one archive, the shards that hold them, and the shard count."""
    paths, shards = matching_shards(root)
    keys: dict[str, KeyEvidence] = {}
    for row in attempts(root, paths):
        keys.setdefault(row["task_id"], KeyEvidence(row["task_id"])).record(row)
    return keys, paths, shards


def summarize(keys: dict[str, dict]) -> dict[str, dict[str, int]]:
    """The number of grades in each status, by cohort."""
    summary: dict[str, dict[str, int]] = defaultdict(Counter)
    for keys_of_root in keys.values():
        for evidence_of_key in keys_of_root.values():
            cohort = evidence_of_key.key.partition(":")[0]
            summary[cohort].update(evidence_of_key.statuses)
    return {cohort: dict(counts) for cohort, counts in summary.items()}


def collect(prefix: str = SEEDTASKS_PREFIX) -> dict:
    """Every archive below ``prefix``, read for the Lean cohorts' recorded grades."""
    roots = archive_roots(prefix)
    by_root, shards = {}, {}
    for root in roots:
        keys, paths, total = evidence(root)
        by_root[root] = {key: value.document() for key, value in keys.items()}
        shards[root] = {"total": total, "with_cohort_rows": len(paths)}
    return {
        "prefix": prefix,
        "roots": roots,
        "shards": shards,
        "task_prefixes": list(TASK_PREFIXES),
        "statuses": summarize(by_root),
        "keys": by_root,
    }


def write(document: dict, out: str) -> None:
    StoragePath(out).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--prefix", default=SEEDTASKS_PREFIX)
    parser.add_argument("--out", required=True)
    parser.add_argument("--report", type=Path, help="also write the JSON here, for inspection")
    args = parser.parse_args()
    document = collect(args.prefix)
    write(document, args.out)
    if args.report is not None:
        args.report.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"roots": document["roots"], "statuses": document["statuses"]}, sort_keys=True))


if __name__ == "__main__":
    main()
