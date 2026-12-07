# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Freeze the Kimi accepted inventory from the scope-screened census shards."""

import argparse
import json
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("census_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    shards = [json.loads(path.read_bytes()) for path in sorted(args.census_dir.glob("*.json"))]
    if not shards:
        raise ValueError("The census directory contains no shards")
    cutoff = min(datetime.fromisoformat(shard["started_at"]) for shard in shards)
    rows = [
        {key: value for key, value in row.items() if key != "task_fields"}
        for shard in shards
        for row in shard["rows"]
        if row["status"] == "accepted" and datetime.fromisoformat(row["published_at"]) <= cutoff
    ]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The snapshot must contain unique accepted IDs")
    args.output.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in sorted(rows, key=lambda r: r["id"]))
    )
    print(cutoff.isoformat())


if __name__ == "__main__":
    main()
