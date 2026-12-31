# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count rollout objects written in the last window, per teacher.

The Hublot index publishes per teacher in batches, so an indexed rows/hour figure can fall while
production is unchanged. Object modification times in the shared rollouts prefix are the
production-side measure: a parquet appears when a shard finishes.
"""

import json
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

BASE = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-v2"
TEACHERS = (
    "deepseek-v4.1-flash-1214",
    "mistral-5-flash-preview",
    "amazon-ergo-1.0",
    "glm-5.3-awq-int4",
    "hy4-nvfp4-h100",
    "inkling-2-small-h100",
    "muse-spark-open-816b-a42b-nvfp4-h100",
    "kimi-k3.1-pro-reap50-hvp100",
)


def main(minutes: str = "120") -> None:
    configure_coreweave_s3()
    cutoff = datetime.now(UTC) - timedelta(minutes=int(minutes))
    counts = Counter()
    rows = Counter()
    total = 0
    for entry in StoragePath(f"{BASE}/rollouts").ls():
        if not entry.name.endswith(".parquet"):
            continue
        total += 1
        try:
            stamp = entry.mtime()
        except Exception:
            continue
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=UTC)
        if stamp < cutoff:
            continue
        name = entry.name
        key = next(
            (t for t in ("deepseek", "mistral", "ergo", "glm", "hy4", "inkling", "muse", "kimi") if t in name), "other"
        )
        counts[key] += 1
        try:
            with entry.open("rb") as handle:
                rows[key] += pq.ParquetFile(handle).metadata.num_rows
        except Exception:
            pass
    print(
        json.dumps(
            {
                "cutoff_minutes": int(minutes),
                "objects_total": total,
                "written_in_window": dict(counts),
                "rows_in_window": dict(rows),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "120")
