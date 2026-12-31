# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Independently verify approved excluded keys in the physical pool and released queues."""

import json
import sys
from collections import Counter

from pyarrow import parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

BASE = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"


def read(path, columns):
    with StoragePath(path).open("rb") as handle:
        return pq.read_table(handle, columns=columns)


def main(release, physical_version, chat_release=None, proof_label=None):
    configure_coreweave_s3()
    receipt = {"release": release, "receipt_counts": {}, "sources": {}, "checks": {}}
    forbidden = set()
    for kind, expected in (("lean", 484), ("systemverilog", 1337)):
        path = f"{BASE}/held_sources/{kind}-exclusions.parquet"
        rows = read(path, ["SOURCE", "POOL_TASK_KEY", "EXCLUSION_REASON"]).to_pylist()
        keys = {row["POOL_TASK_KEY"] for row in rows}
        if (
            len(keys) != expected
            or len(rows) != expected
            or forbidden & keys
            or not all(row["EXCLUSION_REASON"] for row in rows)
        ):
            raise ValueError(f"Invalid approved {kind} receipt")
        receipt["receipt_counts"][kind] = expected
        receipt["sources"].update(Counter(row["SOURCE"] for row in rows))
        forbidden.update(keys)
    chat_release = chat_release or release
    paths = {
        "physical_release": (f"{BASE}/seed_tasks.filtered.mode.graded.all.{physical_version}.parquet", "POOL_TASK_KEY"),
        "agentic_queue": (f"{BASE}-agentic-v2/manifest.{release}.parquet", "task_keys"),
        "chat_queue": (f"{BASE}/nonagentic_chat/shards.chat.graded.{chat_release}.parquet", "task_keys"),
    }
    for mode, (location, column) in paths.items():
        hits = set()
        with StoragePath(location).open("rb") as handle:
            parquet = pq.ParquetFile(handle)
            for batch in parquet.iter_batches(batch_size=1024, columns=[column]):
                for value in batch.column(0).to_pylist():
                    if column == "task_keys":
                        hits.update(forbidden.intersection(value))
                    elif value in forbidden:
                        hits.add(value)
        receipt["checks"][mode] = {"path": location, "excluded_keys_found": len(hits)}
        if hits:
            raise ValueError(f"Found {len(hits)} approved excluded keys in {location}")
    expected_label = f"{release}-chat-{chat_release}"
    if proof_label is not None and proof_label != expected_label:
        raise ValueError(f"Proof label must be {expected_label!r}")
    path = f"{BASE}/held_sources/approved-exclusions-proof.{proof_label or release}.json"
    StoragePath(path).write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"approval_exclusion_proof": path, **receipt}), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
