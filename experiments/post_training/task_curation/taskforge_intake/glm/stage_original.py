# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage the GLM Taskforge remainder with the Atlas Forge conversion."""

import gzip
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import task_identity

from experiments.post_training.task_curation.forge_release import lowered_spec, published_envelope

RECORDS = StoragePath("s3://marin-us-east-02a/marin/forge-viz/v1/records")


def main():
    configure_coreweave_s3()
    draft = StoragePath(sys.argv[1])
    inputs = draft / "glm-inputs"
    original_ids = set((inputs / "original-ids.txt").read_text().splitlines())
    selection = [json.loads(line) for line in (inputs / "selection.jsonl").read_text().splitlines()]
    accepted = {line.split("\t")[1] for line in (inputs / "accepted.tsv").read_text().splitlines()}
    assert accepted == {r["id"] for r in selection} and len(accepted) == len(selection)
    assert original_ids == {r["id"] for r in selection if r["choice"] == "selected"}
    assert len(original_ids) == 4000
    remainder = sorted((row for row in selection if row["id"] not in original_ids), key=lambda row: row["id"])

    def lower(row):
        identity = row["id"]
        record_path = RECORDS / identity / "task.json.gz"
        raw = record_path.read_bytes()
        record = json.loads(gzip.decompress(raw))
        assert record["id"] == identity and record["workpiece"]["terminal"] == "accepted", identity
        candidate = {**row, "record": str(record_path), "record_sha256": hashlib.sha256(raw).hexdigest()}
        try:
            spec = lowered_spec(record)
        except (ValueError, KeyError) as error:
            print(f"Conversion refused: {identity}: {type(error).__name__}", flush=True)
            return {**candidate, "conversion_error": type(error).__name__}, None
        candidate["contract_sha256"] = task_identity(spec.task)
        return candidate, {"path": identity, "lowered_task_spec": json.dumps(published_envelope(spec))}

    with ThreadPoolExecutor(max_workers=32) as pool:
        results = list(pool.map(lower, remainder))
    candidates, lowered = zip(*results, strict=True)
    rows = [row for row in lowered if row is not None]
    assert rows and len(results) == len(accepted - original_ids)
    output = draft / "glm-candidate"
    inventory = "".join(json.dumps(row, sort_keys=True) + "\n" for row in candidates).encode()
    (output / "inventory.jsonl").write_bytes(inventory)
    buffer = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows), buffer)
    binary = buffer.getvalue().to_pybytes()
    (output / "tasks.parquet").write_bytes(binary)
    manifest = {
        "original_pin": "open-athena/forge-main-taskcompendium-20261117@2f1155cb0278fbb3dd4ee5b0685ae68800d2a143",
        "original_rows": len(original_ids),
        "accepted": len(accepted),
        "remainder": len(remainder),
        "choices": dict(Counter(row["choice"] for row in candidates)),
        "converted": len(rows),
        "unconverted": len(remainder) - len(rows),
        "inventory_sha256": hashlib.sha256(inventory).hexdigest(),
        "tasks_sha256": hashlib.sha256(binary).hexdigest(),
    }
    (output / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode())
    print(manifest, flush=True)


if __name__ == "__main__":
    main()
