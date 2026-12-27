# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Point each teacher's claim cursor at its first unfinished repaired FACET shard.

The repaired FACET rows sit at the tail of every plan after the first one, so a cursor near the head
would not reach them for hours. Moving the advisory cursor makes the fleet claim them next; every other
shard stays claimable exactly as before.
"""

import json
from datetime import UTC, datetime

from marin.rollouts.shard_queue import CURSOR_FILE
from rigging.filesystem.conditional_object import ConditionalWriteError, conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.seed_rollouts.agentic.teachers import is_retired_teacher

QUEUE = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-autobalance"
PREFIX = "v95-facet-atlas-v2"


def main() -> None:
    configure_coreweave_s3()
    report = {}
    for entry in sorted(StoragePath(f"{QUEUE}/queue").ls(), key=str):
        if not entry.isdir():
            continue
        teacher = entry.name
        if is_retired_teacher(teacher):
            continue
        plan_path = StoragePath(f"{QUEUE}/queue/{teacher}/plan.jsonl")
        if not plan_path.exists():
            continue
        with plan_path.open("r") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        # Index 0 carries a FACET row on every plan and is already leased by the first-wave claims, so a
        # cursor there yields ordinary shards; the repaired rows that need the fleet are the tail.
        pending = [
            index
            for index, row in enumerate(rows)
            if index > 0
            and str(row["shard_id"]).startswith(PREFIX)
            and not StoragePath(f"{QUEUE}/queue/{teacher}/done/{row['shard_id']}.json").exists()
        ]
        if not pending:
            report[teacher] = {"facet_rows": 0}
            continue
        cursor = conditional_object(f"{QUEUE}/queue/{teacher}/{CURSOR_FILE}")
        before = cursor.read()
        data = json.dumps({"next_index": pending[0], "updated_at": datetime.now(UTC).isoformat()}).encode()
        updated = True
        try:
            cursor.write(data, expected_version=before.version if before else None)
        except ConditionalWriteError:
            updated = False
        report[teacher] = {
            "facet_rows": len(pending),
            "next_index": pending[0],
            "plan_rows": len(rows),
            "cursor_before": before.data.decode() if before else None,
            "cursor_updated": updated,
        }
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
