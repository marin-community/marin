# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage the authored contracts at a frozen rich Taskforge inventory.

Run snapshot.py in eight shards with the intake ledger and scope-screen list.
Fetch the census shards, run select_snapshot.py, and upload the resulting
inventory to rich-inputs/accepted.jsonl. Run stage.py in four shards with the
intake root that contains this inventory. The frozen rich-candidate/manifest.json
binds that inventory and the four Parquet parts by digest.

The shared prepare.py, publish.py, and repair_candidate.py at Marin revision
52da38b181c568585190b2d4fed32d54ead53e5d (PR #12995) take the kimi cohort. They produce
tasks.parquet and historical-quality.jsonl, verify the OpenMDW license, and
replay the one oracle-directory repair. Atlas consumes the private pin
open-athena/taskforge-kimi-rich-candidate-20261207@9cb77048bbada95b72441191648956315815f940.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import ValidationError
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("shard", type=int)
    parser.add_argument("shards", type=int)
    args = parser.parse_args()
    configure_coreweave_s3()

    root = StoragePath(args.root)
    inventory = (root / "rich-inputs" / "accepted.jsonl").read_bytes()
    rows = [json.loads(line) for line in inventory.splitlines()]
    assert len({row["id"] for row in rows}) == len(rows) > 0

    def read_task(row):
        raw = StoragePath(row["state"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row["sha256"], row["id"]
        head = json.loads(raw)
        assert head["status"]["terminal"] == "accepted", row["id"]
        workpiece = head["workpiece"]
        task = dict(workpiece["submission"]["task"])
        task["id"] = row["id"]
        task["source"] = {
            "dataset": "rich-taskforge-kimi-20261201",
            "row": row["id"],
            "revision": row["sha256"],
            "importer_revision": "2026.12.07.1",
        }
        serialized = json.dumps(task, sort_keys=True, separators=(",", ":"))
        validation_errors = []
        try:
            TaskSpec.model_validate(task)
        except ValidationError as error:
            validation_errors = sorted(
                {".".join(map(str, field["loc"])) + ": " + field["type"] for field in error.errors()}
            )
        return {
            "path": row["id"],
            "task_spec": serialized,
            "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
            "atlas_schema_errors": validation_errors,
        }

    output = root / "rich-candidate"
    schema = pa.schema(
        [
            ("path", pa.string()),
            ("task_spec", pa.string()),
            ("task_sha256", pa.string()),
            ("atlas_schema_errors", pa.list_(pa.string())),
        ]
    )
    buffer = pa.BufferOutputStream()
    outcomes = []
    with ThreadPoolExecutor(max_workers=12) as pool, pq.ParquetWriter(buffer, schema) as writer:
        batch = []
        for task in pool.map(read_task, rows[args.shard :: args.shards]):
            outcomes.append({"id": task["path"], "schema_errors": task["atlas_schema_errors"]})
            batch.append(task)
            if len(batch) == 16:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))
    data = buffer.getvalue().to_pybytes()
    name = f"authored-tasks-{args.shard:02}.parquet"
    (output / name).write_bytes(data)
    receipt = {
        "inventory_sha256": hashlib.sha256(inventory).hexdigest(),
        "payload": name,
        "payload_sha256": hashlib.sha256(data).hexdigest(),
        "rows": outcomes,
    }
    (output / f"part-{args.shard:02}.json").write_text(json.dumps(receipt))


if __name__ == "__main__":
    main()
