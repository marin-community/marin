# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report the agentic shard fleet's progress and failure classes from the shards' own attempt archives.

A shard's parquet only lands when the shard finishes, so the live signal is the attempt archive every
shard writes as it goes. This reads each archive's attempts table, maps the archive back to its shard
through the corpus it was built from, and reports per shard: attempts started and finished, their
outcomes, the mean completion length, and every failure's exception class with one example message. It
reads only attempt rows; it never rewrites anything.

    uv run --no-sync python experiments/seed_rollouts/agentic/progress.py \
      --root s3://.../rollouts-20261222-agentic
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import PurePosixPath

from evalrecords.rollout_attempts import ATTEMPTS_TABLE
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

MANIFEST_DIRECTORY = "normalize"


def children(path: StoragePath) -> list[StoragePath]:
    """The immediate children of a prefix, or none when it does not exist."""
    return path.ls() if path.exists() else []


def shard_names(root: str) -> dict[str, str]:
    """Map each corpus identity to the shard whose corpus it holds."""
    names = {}
    for identity in children(StoragePath(f"{root}/corpora")):
        for corpus in children(identity / MANIFEST_DIRECTORY):
            names[identity.name] = PurePosixPath(str(corpus)).stem
    return names


def teacher_of(shard_id: str) -> str:
    """The teacher and harness a shard id names, as one report key."""
    parts = shard_id.split("__")
    if len(parts) > 2:
        return f"{parts[1]}|{parts[2]}"
    return shard_id


def tally(root: str) -> dict:
    """Attempt counts, outcomes, completion lengths and failure classes per teacher."""
    shards = shard_names(root)
    counts: dict[str, Counter] = defaultdict(Counter)
    lengths: dict[str, list[int]] = defaultdict(list)
    failures: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, dict[str, str]] = defaultdict(dict)
    for identity in children(StoragePath(f"{root}/archives")):
        shard = shards.get(identity.name, identity.name[:12])
        teacher = teacher_of(shard)
        try:
            reader = ReadView(str(identity))
            rows = list(reader.iter_rows(ATTEMPTS_TABLE))
        except Exception as error:
            counts[teacher][f"unreadable:{type(error).__name__}"] += 1
            continue
        counts[teacher]["shards"] += 1
        for row in rows:
            if row["phase"] == "started":
                counts[teacher]["started"] += 1
                continue
            counts[teacher]["finished"] += 1
            counts[teacher][f"outcome:{row['outcome']}"] += 1
            if row["completion_tokens"]:
                lengths[teacher].append(int(row["completion_tokens"]))
            if row["outcome"] in ("infra_error", "invalid_task") and row["result_blob"]:
                blob = reader.read_blob(row["result_blob"])
                failure = (json.loads(blob).get("failure") or {}) if blob else {}
                name = failure.get("exception_type") or row["outcome"]
                failures[teacher][name] += 1
                if name not in examples[teacher]:
                    examples[teacher][name] = str(failure.get("message") or failure)[:300]
    report = {}
    for teacher, counter in sorted(counts.items()):
        values = lengths.get(teacher, [])
        finished = counter["finished"]
        report[teacher] = {
            **dict(counter),
            "finished": finished,
            "graded_fraction": round(counter["outcome:graded"] / finished, 3) if finished else None,
            "mean_completion_tokens": round(sum(values) / len(values), 1) if values else None,
            "failures": dict(failures[teacher].most_common(8)),
            "failure_examples": dict(list(examples[teacher].items())[:6]),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="The lane's data root.")
    parser.add_argument("--out", required=True, help="Where to write the report, so a check-in can read it.")
    arguments = parser.parse_args()
    configure_coreweave_s3()
    report = json.dumps({"teachers": tally(arguments.root)}, indent=1, sort_keys=True)
    StoragePath(arguments.out).write_text(report)
    print(report)


if __name__ == "__main__":
    main()
