# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report the agentic shard fleet's progress from the shards' own attempt archives.

A shard's parquet only lands when the shard finishes, so the live signal is the attempt archive every
shard writes as it goes. This reads each archive's attempts table and reports, per teacher, how many
attempts started and finished, their outcomes, the mean completion length, and the throughput those
attempts imply. It reads only attempt rows and their own columns; it never rewrites anything.

    uv run --no-sync python experiments/seed_rollouts/agentic/progress.py \
      --root s3://.../rollouts-20261222-agentic
"""

import argparse
import json
from collections import Counter, defaultdict

from evalrecords.rollout_attempts import ATTEMPTS_TABLE
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath


def archives(root: str) -> list[str]:
    """The identity directories under the root's archive prefix."""
    path = StoragePath(f"{root}/archives")
    if not path.exists():
        return []
    return sorted(str(path / entry.rstrip("/")) for entry in path.ls() if entry.rstrip("/").count("/") == 0)


def tally(root: str) -> dict:
    """Attempt counts and completion lengths per teacher."""
    counts: dict[str, Counter] = defaultdict(Counter)
    lengths: dict[str, list[int]] = defaultdict(list)
    for archive in archives(root):
        try:
            reader = ReadView(archive)
            rows = list(reader.iter_rows(ATTEMPTS_TABLE))
        except Exception as error:
            counts["<unreadable>"]["archives"] += 1
            counts["<unreadable>"][type(error).__name__] += 1
            continue
        for row in rows:
            shard_id = row["task_id"].split(":", 1)[0] if row["task_id"] else ""
            teacher = shard_id.split("__")[1] if "__" in shard_id else "<unknown>"
            if row["phase"] == "started":
                counts[teacher]["started"] += 1
                continue
            counts[teacher]["finished"] += 1
            counts[teacher][f"outcome:{row['outcome']}"] += 1
            counts[teacher][f"stop:{row['stop_reason']}"] += 1
            if row["completion_tokens"]:
                lengths[teacher].append(int(row["completion_tokens"]))
    report = {}
    for teacher, counter in sorted(counts.items()):
        finished = counter["finished"]
        values = lengths.get(teacher, [])
        report[teacher] = {
            **dict(counter),
            "finished": finished,
            "mean_completion_tokens": round(sum(values) / len(values), 1) if values else None,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="The lane's data root.")
    arguments = parser.parse_args()
    configure_coreweave_s3()
    print(
        json.dumps(
            {"archives": len(archives(arguments.root)), "teachers": tally(arguments.root)}, indent=1, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
