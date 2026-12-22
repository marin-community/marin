# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report the sources the collapse rule folds for one verified cross-source dedup snapshot.

    uv run python -m infra.marina.apps.rl_data_catalog.collapse_report \
        --prefix s3://marin-us-east-02a/marin/rl-data/atlas/cross_source_dedup/"$LOAD_ID" \
        --expected-sha256 0903fc704cf3349ca9b36e4a51d0be49794240fd50c5fe880955cbc49da46132

Prints one line per folded source and, with ``--json``, writes the same rows as JSON. It only
reads the snapshot, so it is safe to run against the served catalog's artifacts.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from rigging.filesystem.s3_compat import configure_coreweave_s3

from .sync_dedup import read_snapshot

HEADER = ("source_id", "parent_source_id", "raw", "duplicate", "share", "rule")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report the sources the collapse rule folds for one snapshot.")
    parser.add_argument("--prefix", required=True, help="Snapshot directory (s3://... or a local path).")
    parser.add_argument("--expected-sha256", required=True, help="Digest the duplicate map must have.")
    parser.add_argument("--json", help="Write the folded rows to this path as JSON.")
    args = parser.parse_args(argv)

    if str(args.prefix).startswith("s3://"):
        configure_coreweave_s3()
    snapshot = read_snapshot(args.prefix, args.expected_sha256)
    rows = [
        {
            "source_id": source.source_id,
            "parent_source_id": source.parent_source_id,
            "raw_task_count": source.raw_task_count,
            "duplicate_task_count": source.duplicate_task_count,
            "duplicate_share": source.duplicate_share,
            "containment_share": source.containment_share,
            "rule": source.rule.value,
        }
        for source in snapshot.collapsed
    ]
    print("\t".join(HEADER))
    for row in rows:
        print(
            "\t".join(
                (
                    row["source_id"],
                    row["parent_source_id"],
                    str(row["raw_task_count"]),
                    str(row["duplicate_task_count"]),
                    f"{row['duplicate_share']:.4f}",
                    row["rule"],
                )
            )
        )
    print(
        f"{len(rows)} folded sources under {len({row['parent_source_id'] for row in rows})} parents "
        f"of {len(snapshot.source_stats)} scanned sources"
    )
    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "snapshot": args.prefix,
                    "scanned_sources": len(snapshot.source_stats),
                    "collapsed": rows,
                },
                indent=2,
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
