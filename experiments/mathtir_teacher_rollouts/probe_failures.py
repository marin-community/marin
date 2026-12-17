# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print why attempts ended without a grade, from the checkpointed records."""

import json
import logging
from collections import Counter

from experiments.mathtir_teacher_rollouts import common, records

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[failures] %(levelname)s %(message)s")
    state = records.completed_attempts(common.TRIES)
    urls = sorted(attempt.kept_url for attempt in state.values() if attempt.kept_url)
    failed: list[records.RolloutRecord] = []
    for url in urls:
        record = records.read_record(url)
        if record.grade_status != "graded":
            failed.append(record)
    counts = Counter(
        (record.grade_status, (record.failure or {}).get("category") or "-", (record.grade_error or "")[:80])
        for record in failed
    )
    logger.info("%d attempts recorded, %d without a grade", len(urls), len(failed))
    for (status, category, error), count in counts.most_common(10):
        print(f"{count:5d} {status} {category} {error}", flush=True)
    shown = 0
    for record in failed:
        if shown == 12:
            break
        shown += 1
        print(
            json.dumps(
                {
                    "task": record.task_id[-12:],
                    "attempt": record.attempt,
                    "try": record.try_index,
                    "status": record.grade_status,
                    "error": (record.grade_error or "")[:300],
                    "failure": (record.failure or {}).get("exception"),
                    "notes": record.notes[:2],
                },
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
