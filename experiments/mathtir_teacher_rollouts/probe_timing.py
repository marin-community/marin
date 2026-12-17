# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print where an attempt's wall clock goes, from the checkpointed records."""

import json
import logging

from experiments.mathtir_teacher_rollouts import common, records

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[timing] %(levelname)s %(message)s")
    state = records.completed_attempts(common.TRIES)
    urls = sorted(attempt.kept_url for attempt in state.values() if attempt.kept_url)[:12]
    logger.info("%d attempts recorded; reading %d", len(state), len(urls))
    for url in urls:
        record = records.read_record(url)
        metrics = {key: round(value, 1) for key, value in record.metrics.items() if "timing" in key or "setup" in key}
        print(
            json.dumps(
                {
                    "attempt": record.attempt,
                    "try": record.try_index,
                    "turns": record.turns,
                    "seconds": round(record.duration_seconds, 1),
                    "metrics": metrics,
                    "stop": record.stop_reason,
                },
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
