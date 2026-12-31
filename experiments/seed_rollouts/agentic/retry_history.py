# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Show whether a dataset's transient failures recur across retries or stop at the first attempt."""

import json
from collections import Counter, defaultdict

from evalrecords.rollout_attempts import ATTEMPTS_TABLE, AttemptPhase
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

ARCHIVES = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-v2/archives"
DATASET = "f04f4546f9fa91b2c401"
MAX_ARCHIVES = 300


def main() -> None:
    configure_coreweave_s3()
    per_task: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for entry in [item for item in StoragePath(ARCHIVES).ls() if item.isdir()][:MAX_ARCHIVES]:
        try:
            rows = list(ReadView(str(entry)).iter_rows(ATTEMPTS_TABLE))
        except Exception:
            continue
        for row in rows:
            if row["phase"] != AttemptPhase.FINISHED:
                continue
            if not str(row.get("dataset") or "").startswith(DATASET):
                continue
            per_task[str(row["task_id"])].append(
                (int(row.get("retry") or 0), str(row.get("outcome")), str(row.get("error") or "")[:40])
            )
    depths = Counter(len(attempts) for attempts in per_task.values())
    sequences = Counter(tuple(sorted(attempts)) for attempts in per_task.values() if len(attempts) > 1)
    print(
        json.dumps(
            {
                "tasks": len(per_task),
                "attempts_per_task": depths.most_common(),
                "repeat_sequences": [
                    {"sequence": [list(item) for item in key], "tasks": count} for key, count in sequences.most_common(3)
                ],
                "examples": [{"task": task, "attempts": attempts} for task, attempts in list(per_task.items())[:3]],
            },
            default=str,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
