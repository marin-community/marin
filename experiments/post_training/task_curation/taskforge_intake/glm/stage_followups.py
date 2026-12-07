# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage accepted Forge follow-up tasks without substituting their authored graders."""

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
    inventory = (root / "glm-followup-inputs" / "accepted.jsonl").read_bytes()
    selected = list(map(json.loads, inventory.splitlines()))
    assert len(selected) == len({row["id"] for row in selected}) > 0

    def load(row):
        path = StoragePath(row["workpiece"])
        status_data = (path.parent / "status.json").read_bytes()
        assert hashlib.sha256(status_data).hexdigest() == row["status_sha256"], row["id"]
        raw = path.read_bytes()
        workpiece = json.loads(raw)
        assert workpiece["terminal"] == "accepted", row["id"]
        proposal = workpiece["proposal"]["header"]
        submission = workpiece["submission"]
        evidence = workpiece["evidence"][-1]
        task = dict(submission["task"])
        digest = hashlib.sha256(raw).hexdigest()
        task["id"] = row["id"]
        task["source"] = {
            "dataset": "forge-main-followup-workpieces",
            "revision": digest,
            "row": row["id"],
            "importer_revision": "2026.12.07.1",
        }
        task_spec = json.dumps(task, sort_keys=True, separators=(",", ":"))
        errors = []
        try:
            TaskSpec.model_validate(task)
        except ValidationError as error:
            errors = sorted({".".join(map(str, e["loc"])) + ": " + e["type"] for e in error.errors()})
        meta = {
            **row,
            "workpiece_sha256": digest,
            "origin": (workpiece.get("origin") or {}).get("path"),
            "clean": not workpiece.get("notes") and not workpiece.get("missing_evidence"),
            "confirmation": evidence["confirmation"],
            "solver_trials": len(evidence["solver"]),
            "verification": submission.get("verification") or proposal.get("verification"),
            "proposal_verification": proposal.get("verification"),
            "grader": task["grader"]["kind"],
            "schema_errors": errors,
        }
        data = {
            "path": row["id"],
            "task_spec": task_spec,
            "task_sha256": hashlib.sha256(task_spec.encode()).hexdigest(),
        }
        return meta, data

    output = root / "glm-followup-candidate"
    schema = pa.schema([("path", pa.string()), ("task_spec", pa.string()), ("task_sha256", pa.string())])
    buffer = pa.BufferOutputStream()
    rows = []
    with ThreadPoolExecutor(max_workers=12) as pool, pq.ParquetWriter(buffer, schema) as writer:
        batch = []
        for meta, data in pool.map(load, selected[args.shard :: args.shards]):
            rows.append(meta)
            batch.append(data)
            if len(batch) == 16:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))

    payload = buffer.getvalue().to_pybytes()
    name = f"authored-tasks-{args.shard:02}.parquet"
    (output / name).write_bytes(payload)
    assert hashlib.sha256((output / name).read_bytes()).hexdigest() == hashlib.sha256(payload).hexdigest()
    (output / f"part-{args.shard:02}.json").write_text(
        json.dumps(
            {
                "inventory_sha256": hashlib.sha256(inventory).hexdigest(),
                "payload": name,
                "payload_sha256": hashlib.sha256(payload).hexdigest(),
                "rows": rows,
            }
        )
    )


if __name__ == "__main__":
    main()
