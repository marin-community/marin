# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Choose one accepted checkpoint per ID outside the original confirmation export."""

import argparse
import json
from collections import Counter, defaultdict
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


def summarize(shards, rows, exported, atlas, selected):
    """Reduce frozen census shards and check the prior Atlas cohort against the export."""
    roots = {}
    for shard in shards:
        for root, counts in shard["counts"].items():
            roots.setdefault(root, Counter()).update(counts)
    initial = {row["id"] for row in rows if row["root"].startswith("full-s-")}
    confirmed = {row["id"] for row in rows if row["root"].startswith("confirm-")}
    accepted = {row["id"] for row in rows if not row["root"].startswith("full-s-")}
    if not atlas or not atlas <= exported <= confirmed:
        raise ValueError("The prior Atlas cohort and confirmation export disagree with the census")
    return {
        "roots": dict(sorted(roots.items())),
        "confirmed_unique": len(confirmed),
        "confirmed_export": len(exported),
        "atlas": len(atlas),
        "unique_accepted": len(accepted),
        "additional_accepted": len(selected),
        "remainder": len(accepted - atlas),
        "original_only": len(initial - accepted),
        "multiple_accepted_roots": sum("other_accepts" in row for row in selected),
        "followup_overlap_with_atlas": sum(row["id"] in atlas for row in selected),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_accepted_tsv", type=Path)
    parser.add_argument("atlas_ids", type=Path)
    parser.add_argument("census_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()

    original = {row.split("\t")[1] for row in args.export_accepted_tsv.read_text().splitlines()}
    shards = sorted(args.census_dir.glob("*.json"))
    if not original or not shards:
        raise ValueError("The confirmation export and census shards must be present")
    data = [json.loads(shard.read_bytes()) for shard in shards]
    rows = [row for shard in data for row in shard["rows"]]
    selected = select_followups(rows, original)
    if not selected:
        raise ValueError("The census contains no follow-up accepts")
    atlas = set(args.atlas_ids.read_text().splitlines())
    summary = summarize(data, rows, original, atlas, selected)
    args.summary.write_text(json.dumps(summary, indent=2))
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in selected))


if __name__ == "__main__":
    main()
