# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify exact user exclusions against the immutable manifests of active owners."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from marin.rollouts.shards import written_task_keys
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

BASE = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
AGENTIC = f"{BASE}-agentic-v2"
CHAT = f"{BASE}/nonagentic_chat"


def read(path, **options):
    with StoragePath(path).open("rb") as source:
        return pq.read_table(source, **options)


def main(owners_document):
    configure_coreweave_s3()
    owners = json.loads(owners_document)
    excluded = set()
    for kind, count in (("lean", 484), ("systemverilog", 1337)):
        found = set(read(f"{BASE}/held_sources/{kind}-exclusions.parquet", columns=["POOL_TASK_KEY"])[0].to_pylist())
        if len(found) != count or excluded & found:
            raise ValueError(f"Invalid exclusion receipt for {kind}")
        excluded |= found
    grouped = defaultdict(list)
    for root, location, teacher, stream in owners:
        grouped[location].append((root, teacher, int(stream)))

    def scan(entry):
        uri, slots = entry
        root_map = defaultdict(list)
        for root, teacher, stream in slots:
            root_map[teacher, stream].append(root)
        fields = ["shard_id", "teacher", "runner_stream", "source", "task_keys"]
        result = []
        for row in read(uri, columns=fields).to_pylist():
            roots = root_map.get((row["teacher"], row["runner_stream"]), ())
            hits = excluded.intersection(row["task_keys"])
            if not roots or not hits:
                continue
            key = row["shard_id"]
            written = written_task_keys(f"{AGENTIC}/rollouts/{key}.parquet")
            remaining = hits - written
            result += [
                {
                    "root": root,
                    "manifest": uri,
                    "source": row["source"],
                    "teacher": row["teacher"],
                    "shard": key,
                    "excluded_in_manifest": len(hits),
                    "excluded_not_written": len(remaining),
                }
                for root in roots
            ]
        return result

    with ThreadPoolExecutor(max_workers=12) as workers:
        hits = [hit for nested in workers.map(scan, grouped.items()) for hit in nested]
    by_source = Counter()
    for hit in hits:
        by_source[hit["source"]] += hit["excluded_not_written"]
        print(json.dumps({"active_owner_exclusion_hit": hit}), flush=True)
    summary = {
        "active_owner_exclusions": sum(by_source.values()),
        "findings": len(hits),
        "active_roots": len(owners),
        "unique_manifests": len(grouped),
        "by_source": dict(by_source),
    }
    print(json.dumps(summary), flush=True)
    if summary["active_owner_exclusions"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main(*sys.argv[1:])
