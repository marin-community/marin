# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print part of an audit report that lives in object storage, without copying it to a workstation.

The audits write their full evidence to S3 from an in-region job; reading it back for
the report is the same boundary, so it also runs as a small in-region job and prints
only the fields a reader needs.
"""

import argparse
import json
from collections import Counter

from rigging.filesystem.storage_path import StoragePath

LINE_CHARS = 400
"""Characters of one JSON line printed: enough for a verdict, not for a transcript."""


def summarize(document: object, field: str) -> list[str]:
    """One line per top-level entry of ``field``, or per cohort when the report holds cohorts."""
    if not isinstance(document, dict):
        raise ValueError("the report is not a JSON object")
    entries = document.get(field) if field else document
    if isinstance(entries, list):
        return [json.dumps(entry, sort_keys=True)[:LINE_CHARS] for entry in entries]
    if isinstance(entries, dict):
        return [json.dumps({key: value}, sort_keys=True)[:LINE_CHARS] for key, value in entries.items()]
    return [json.dumps(entries, sort_keys=True)[:LINE_CHARS]]


def matching(rows: list[dict], needle: str, limit: int) -> str:
    """Each row whose JSON text holds ``needle``, bounded, with its outcome counts."""
    hits = [row for row in rows if needle in json.dumps(row, sort_keys=True)]
    counts = Counter(str(row.get("outcome")) for row in hits)
    lines = [json.dumps({str(entry.get("id")): entry}, sort_keys=True)[:LINE_CHARS] for entry in hits[:limit]]
    return json.dumps({"matched": len(hits), "outcomes": dict(counts), "rows": lines}, sort_keys=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--uri", required=True)
    parser.add_argument("--field", default="", help="a top-level field to print; empty prints the whole report")
    parser.add_argument("--grep", help="print the entries whose JSON text contains this substring")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    document = json.loads(StoragePath(args.uri).read_text())
    if args.grep is not None:
        rows = [row for cohort in document.get("cohorts", []) for row in cohort.get("tasks", [])]
        rows += document.get("rows", [])
        print(matching(rows, args.grep, args.limit))
        return
    for line in summarize(document, args.field):
        print(line)


if __name__ == "__main__":
    main()
