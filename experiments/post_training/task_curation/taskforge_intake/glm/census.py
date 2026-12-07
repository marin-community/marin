# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Discover the main-split Forge follow-up roots and inventory their accepted slots."""

import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

FORGE = "s3://marin-us-east-02a/marin/forge"
RUN = re.compile(r"(confirm|rebuild|leftovers|revise|postmortem)-\d{8}(?:-[\w-]+)?")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("shard", type=int)
    parser.add_argument("shards", type=int)
    args = parser.parse_args()
    configure_coreweave_s3()
    fs, bucket_root = url_to_fs(FORGE)

    def directories(path):
        try:
            return [entry["name"] for entry in fs.ls(path, detail=True) if entry["type"] == "directory"]
        except FileNotFoundError:
            return []

    runs = [path for path in directories(bucket_root) if RUN.fullmatch(path.rsplit("/", 1)[-1])]
    roots = [f"{bucket_root}/full-s-20261108/S"]
    for run in runs:
        for directory in directories(run):
            suffix = directory.rsplit("/", 1)[-1]
            if suffix == "dm":
                continue
            roots.append(f"{directory}/S" if suffix == "main" else f"{directory}/main/S")

    def scan_capability(pair):
        root, cap = pair
        rows = []
        statuses = Counter()
        for slot in directories(cap):
            if not slot.rsplit("/", 1)[-1].isdecimal():
                continue
            try:
                data = fs.cat_file(f"{slot}/status.json")
            except FileNotFoundError:
                statuses["missing_status"] += 1
                continue
            status = json.loads(data)
            terminal = status["terminal"]
            statuses[str(terminal)] += 1
            if terminal == "accepted":
                rows.append(
                    {
                        "id": slot.removeprefix(root + "/"),
                        "root": root.removeprefix(bucket_root + "/"),
                        "workpiece": f"s3://{slot}/workpiece.json",
                        "status_sha256": hashlib.sha256(data).hexdigest(),
                    }
                )
        return rows, statuses

    groups = []
    seen_roots = []
    for root in sorted(roots):
        capabilities = [path for path in directories(root) if re.match(r"d\d+\.", path.rsplit("/", 1)[-1])]
        if not capabilities:
            continue
        seen_roots.append(root.removeprefix(bucket_root + "/"))
        groups.extend(
            (root, cap)
            for cap in capabilities
            if int(hashlib.sha256(cap.encode()).hexdigest()[:8], 16) % args.shards == args.shard
        )
    assert groups and any(root.startswith("confirm-20261113/") for root in seen_roots)
    started = datetime.now(UTC).isoformat()
    counts = {}
    found = []
    with ThreadPoolExecutor(max_workers=32) as pool:
        for (root, _), (rows, statuses) in zip(groups, pool.map(scan_capability, groups), strict=True):
            counts.setdefault(root.removeprefix(bucket_root + "/"), Counter()).update(statuses)
            found.extend(rows)
    output = StoragePath(args.output) / f"{args.shard:02}.json"
    output.write_text(json.dumps({"roots": seen_roots, "counts": counts, "rows": found, "started": started}))
    print(f"{len(groups)} capability/root groups, {len(found)} accepted checkpoint rows", flush=True)


if __name__ == "__main__":
    main()
