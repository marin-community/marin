# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify excluded exact keys against the live chat owners' shard assignments."""

import json
import re
import sys
from collections import defaultdict

from marin.rollouts.shards import written_task_keys
from pyarrow import parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

BASE = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
CHAT = f"{BASE}/nonagentic_chat"
ROOT_PREFIX = "/benfeuer/seedroll-chat-"
MANIFESTS = {
    "c3c283c358f6": "shards.chat.graded.parquet",
    "v62-kimi-bul": "shards.chat.graded.v62.parquet",
    "v68-kimi-adm": "shards.chat.graded.v68.parquet",
}


def main(document: str) -> None:
    configure_coreweave_s3()
    excluded = set()
    for kind, expected in (("lean", 484), ("systemverilog", 1337)):
        with StoragePath(f"{BASE}/held_sources/{kind}-exclusions.parquet").open("rb") as stream:
            keys = set(pq.read_table(stream, columns=["POOL_TASK_KEY"])[0].to_pylist())
        if len(keys) != expected or excluded & keys:
            raise ValueError(f"Invalid exclusion receipt for {kind}")
        excluded.update(keys)

    assignments = json.loads(document)["assignments"]
    grouped = defaultdict(list)
    for assignment in assignments:
        slot, root = assignment["slot"], assignment["root"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", slot) or root != f"{ROOT_PREFIX}{slot}":
            raise ValueError("Unexpected chat owner")
        grouped[MANIFESTS[assignment["revision"]]].append(assignment)
    findings = []
    total_shards = 0
    for filename, owners in grouped.items():
        with StoragePath(f"{CHAT}/{filename}").open("rb") as stream:
            rows = pq.read_table(stream, columns=["shard_id", "teacher", "task_keys"]).to_pylist()
        manifest = {row["shard_id"]: row for row in rows}
        if len(manifest) != len(rows):
            raise ValueError(f"Repeated shard IDs in {filename}")
        for owner in owners:
            slot = owner["slot"]
            queue = json.loads(StoragePath(f"{CHAT}/queues/{slot}.json").read_text())
            for entry in queue["shards"]:
                shard = manifest[entry["shard_id"]]
                if shard["teacher"] != queue["teacher"]:
                    raise ValueError(f"Manifest teacher differs from {slot}")
                total_shards += 1
                hits = excluded.intersection(shard["task_keys"])
                if hits:
                    written = written_task_keys(f"{CHAT}/rollouts/{shard['shard_id']}.parquet")
                    findings.append(
                        {
                            "root": owner["root"],
                            "manifest": filename,
                            "shard": shard["shard_id"],
                            "excluded_in_manifest": len(hits),
                            "pending_exclusion_hits": len(hits - written),
                        }
                    )
    summary = {
        "active_chat_owner_exclusions": sum(item["pending_exclusion_hits"] for item in findings),
        "active_roots": len(assignments),
        "unique_manifests": len(grouped),
        "assigned_shards": total_shards,
        "findings": findings,
    }
    print(json.dumps(summary), flush=True)
    if summary["active_chat_owner_exclusions"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main(sys.argv[1])
