# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Split the attempts that produced no final grade by typed exception and by task prefix."""

import json
from collections import Counter

from evalrecords.rollout_attempts import ATTEMPTS_TABLE, AttemptPhase
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

ARCHIVES = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-v2/archives"
MAX_ARCHIVES = 300
WANTED = "Execution has no final grade"


def main() -> None:
    configure_coreweave_s3()
    typed: Counter = Counter()
    prefixes: Counter = Counter()
    for entry in [item for item in StoragePath(ARCHIVES).ls() if item.isdir()][:MAX_ARCHIVES]:
        try:
            reader = ReadView(str(entry))
            rows = list(reader.iter_rows(ATTEMPTS_TABLE))
        except Exception:
            continue
        for row in rows:
            if row["phase"] != AttemptPhase.FINISHED or row.get("outcome") != "infra_error":
                continue
            if str(row.get("error") or "") != WANTED:
                continue
            task = str(row.get("task_id") or "").split(":")[0]
            prefixes[task] += 1
            blob = row.get("result_blob")
            key = ("no_blob",) if not blob else None
            if blob:
                try:
                    payload = json.loads(reader.read_blob(blob) or b"{}")
                except Exception:
                    key = ("unreadable",)
                else:
                    failure = payload.get("failure") or {}
                    key = (failure.get("operation"), failure.get("exception_type"), payload.get("stop_reason"))
            typed[key] += 1
    print(
        json.dumps(
            {
                "typed": [{"key": list(k), "count": c} for k, c in typed.most_common(8)],
                "task_prefixes": prefixes.most_common(10),
            },
            default=str,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
