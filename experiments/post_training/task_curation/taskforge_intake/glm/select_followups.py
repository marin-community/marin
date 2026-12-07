# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Choose one accepted checkpoint per ID outside the original confirmation export."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def select_followups(census, original_export_ids):
    """Use the newest follow-up by run date, then break ties by root path."""
    by_id = defaultdict(list)
    for row in census:
        if row["id"] not in original_export_ids and not row["root"].startswith("full-s-"):
            by_id[row["id"]].append(row)

    def order(row):
        root = row["root"]
        return root.split("-", 2)[1], root

    selected = []
    for identity in sorted(by_id):
        chosen, *other_accepts = sorted(by_id[identity], key=order, reverse=True)
        selected.append({**chosen, "other_accepts": other_accepts} if other_accepts else chosen)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_accepted_tsv", type=Path)
    parser.add_argument("census_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    original = {row.split("\t")[1] for row in args.export_accepted_tsv.read_text().splitlines()}
    shards = sorted(args.census_dir.glob("*.json"))
    if not original or not shards:
        raise ValueError("The confirmation export and census shards must be present")
    census = (row for shard in shards for row in json.loads(shard.read_bytes())["rows"])
    selected = select_followups(census, original)
    if not selected:
        raise ValueError("The census contains no follow-up accepts")
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in selected))


if __name__ == "__main__":
    main()
