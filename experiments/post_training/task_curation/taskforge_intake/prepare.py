# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Materialize Taskforge Atlas candidates and a per-task historical flag ledger."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec

from experiments.post_training.task_curation.forge_release import (
    golden_oracle_resources,
    root_workspace_resources,
)

ROOT = "s3://marin-us-east-02a/marin/rl-data/atlas/draft-intake/taskforge-20261207-v1"
OUTPUT = "s3://marin-us-east-02a/marin/rl-data/atlas/taskforge-intake/2026.12.07.1"
# The Forge and rich Taskforge lowerers both use this for a machine with no authored workdir.
CAMPAIGN_WORKDIR = "/workspace"
MANIFESTS = {
    "glm": ("glm-candidate/source-manifest.json", "f7cfe8b3495dbe3a5c4b182149125d8d56425bea7a0b0f6e8ee9a7f7114bb7d9"),
    "kimi": ("rich-candidate/manifest.json", "874833139f19e04b7fc1c4969033988ba0a156e5220521c8af50a83c6c0c895b"),
}
SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("task_spec", pa.string()),
        ("task_sha256", pa.string()),
        ("runtime", pa.string()),
    ]
)


def verified(ref):
    data = StoragePath(ref["uri"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError(f"Digest changed for {ref['uri']}")
    return data


def read_jsonl(ref):
    return {row["id"]: row for row in map(json.loads, verified(ref).splitlines())}


def workpiece(meta):
    if "record" in meta:
        raw = verified({"uri": meta["record"], "sha256": meta["record_sha256"]})
        return json.loads(gzip.decompress(raw))["workpiece"], meta["record"]
    if "workpiece" in meta:
        source = meta["workpiece"]
        return json.loads(verified({"uri": source, "sha256": meta["workpiece_sha256"]})), source
    source = meta["state"]
    return json.loads(verified({"uri": source, "sha256": meta["sha256"]}))["workpiece"], source


def prepare(row, meta, kind):
    identity = row["path"]
    if "lowered_task_spec" in row:
        envelope = json.loads(row["lowered_task_spec"])
        task, runtime = envelope["task"], json.dumps(envelope["runtime"])
        lowered = True
    else:
        serialized = row["task_spec"]
        if hashlib.sha256(serialized.encode()).hexdigest() != row["task_sha256"]:
            raise ValueError(f"Task hash changed for {identity}")
        task, runtime = json.loads(serialized), None
        lowered = False
    if task["id"] != identity:
        raise ValueError(f"Row identity differs for {identity}")
    wp, source = workpiece(meta)
    if wp["terminal"] != "accepted":
        raise ValueError(f"Workpiece {identity} is no longer accepted")
    notes = wp.get("notes") or []
    missing = wp.get("missing_evidence") or []
    audit = {
        "id": identity,
        "workpiece_uri": source,
        "grader": task["grader"]["kind"],
        "review_notes": bool(notes),
        "missing_evidence": bool(missing),
        "review_note_count": len(notes),
        "missing_evidence_count": len(missing),
    }
    if audit["grader"] == "decision_model":
        return {**audit, "status": "user_excluded_decision_model"}, None
    if kind == "glm":
        task = {
            **task,
            "labels": {
                **task.get("labels", {}),
                "forge.review_notes": str(bool(notes)).lower(),
                "forge.missing_evidence": str(bool(missing)).lower(),
            },
        }
    requirements = task["environment_requirements"]
    machine = requirements.get("command_semantics") is not None
    if not lowered and machine and not requirements.get("working_directory"):
        task = {**task, "environment_requirements": {**requirements, "working_directory": CAMPAIGN_WORKDIR}}
        audit["campaign_workdir_default"] = CAMPAIGN_WORKDIR
    if not lowered and machine and kind == "glm":
        task, moved = root_workspace_resources(task)
        audit["workspace_paths_rooted"] = moved
    if not lowered and not any(
        f["path"] in ("solution/solve.sh", "solution/answer.txt") for f in task.get("resources", {}).get("oracle", ())
    ):
        if any(control["kind"] == "positive" for control in wp["submission"]["controls"]):
            goldens, count = golden_oracle_resources({"id": identity, "rollout_spec": {"task": task}, "workpiece": wp})
            if count:
                existing = task.get("resources") or {}
                task["resources"] = {**existing, "oracle": [*existing.get("oracle", []), *goldens]}
                audit["oracle_resources_added"] = count
    TaskSpec.model_validate(task)
    serialized = json.dumps(task, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**audit, "status": "candidate"}, {
        "path": identity,
        "task_spec": serialized,
        "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        "runtime": runtime,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=tuple(MANIFESTS))
    parser.add_argument("shard", type=int)
    args = parser.parse_args()
    configure_coreweave_s3()
    name, digest = MANIFESTS[args.cohort]
    manifest = json.loads(verified({"uri": f"{ROOT}/{name}", "sha256": digest}))
    if args.cohort == "glm" and args.shard == -1:
        part, inventory = manifest["original_export"]["lowered_tasks"], manifest["original_export"]["inventory"]
    elif args.cohort == "glm":
        part, inventory = manifest["followups"]["authored_task_parts"][args.shard], manifest["followups"]["inventory"]
    else:
        part, inventory = manifest["authored_task_parts"][args.shard], manifest["inventory"]
    metadata = read_jsonl(inventory)
    archived = pq.read_table(pa.BufferReader(verified(part)))
    if archived.num_rows != part.get("rows", manifest.get("original_export", {}).get("rows")):
        raise ValueError("Input row count differs from the frozen manifest")
    output = StoragePath(OUTPUT) / args.cohort
    name = "original" if args.shard == -1 else f"{args.shard:02}"
    rows = []
    ledger = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for batch in archived.to_batches(max_chunksize=32):
            records = batch.to_pylist()
            for audit, row in pool.map(lambda r: prepare(r, metadata[r["path"]], args.cohort), records):
                ledger.append(audit)
                if row is not None:
                    rows.append(row)
    assert len(ledger) == archived.num_rows and len({r["id"] for r in ledger}) == len(ledger)
    payload = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), payload)
    data = payload.getvalue().to_pybytes()
    evidence = "".join(json.dumps(row, sort_keys=True) + "\n" for row in ledger).encode()
    (output / f"tasks-{name}.parquet").write_bytes(data)
    (output / f"history-{name}.jsonl").write_bytes(evidence)
    receipt = {
        "tasks_uri": str(output / f"tasks-{name}.parquet"),
        "tasks_sha256": hashlib.sha256(data).hexdigest(),
        "history_uri": str(output / f"history-{name}.jsonl"),
        "history_sha256": hashlib.sha256(evidence).hexdigest(),
        "counts": dict(Counter(row["status"] for row in ledger)),
        "note_flags": sum(row["review_notes"] for row in ledger),
        "missing_flags": sum(row["missing_evidence"] for row in ledger),
        "oracle_resources_added": sum(row.get("oracle_resources_added", 0) for row in ledger),
    }
    (output / f"receipt-{name}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
