#!/usr/bin/env python3
"""Emit the live-catalog plan for the lc-ordinality re-ingestion from a Phase 2 catalog.

Reads only the catalog database the in-region Phase 2 job produced (a SQLite file), so no object
storage is read on the operator machine beyond downloading that one file. The plan is printed between
``PLAN-JSONL-BEGIN`` / ``PLAN-JSONL-END`` markers and also written to ``--out-uri``.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import uuid
from pathlib import Path

from datetime import UTC, datetime

import click
import fsspec

REGISTRY_COLUMNS = (
    "source_id",
    "status",
    "exclusion_reason",
    "replacement_source_id",
    "parent_source_id",
    "spec_digest",
    "upstream_digest",
    "converter_digest",
    "env_digest",
    "grader_digest",
    "modes_digest",
    "modes_json",
    "spec_commit_sha",
    "on_main",
    "upstream_json",
    "final_tasks_uri",
    "final_tasks_sha256",
    "final_task_count",
    "commit_receipt_id",
    "drift_json",
    "intended_use",
    "declared_tags_json",
    "updated_at",
)
RECEIPT_COLUMNS = ("receipt_id", "source_id", "stage", "status", "stage_commit_sha", "input_pin", "output_ref", "created_at")


def read_plan(db_path: Path, source_ids: list[str]) -> list[dict]:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    plan = []
    for source_id in source_ids:
        row = connection.execute(
            f"SELECT {', '.join(REGISTRY_COLUMNS)} FROM atlas_v2_source_registry WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        if row is None:
            raise click.ClickException(f"{source_id} is not in the catalog")
        registry = dict(row)
        if registry.pop("drift_json", None) is not None:
            raise click.ClickException(f"{source_id} still carries a drift record")
        receipts = [
            dict(receipt)
            for receipt in connection.execute(
                f"SELECT {', '.join(RECEIPT_COLUMNS)} FROM atlas_v2_stage_receipts"
                " WHERE source_id = ? AND status = 'valid' ORDER BY stage",
                (source_id,),
            ).fetchall()
        ]
        status = registry["status"]
        commit = next((receipt for receipt in receipts if receipt["stage"] == "commit_db"), None)
        promotion = None
        if status == "Available":
            if commit is None:
                raise click.ClickException(f"{source_id} has no valid commit_db receipt")
            output_ref = json.loads(commit["output_ref"])
            promotion = {
                "commit_receipt_id": commit["receipt_id"],
                "final_task_count": output_ref["final_task_count"],
                "final_tasks_uri": output_ref["final_tasks_uri"],
                "final_tasks_sha256": output_ref["final_tasks_sha256"],
                "main_commit_sha": output_ref.get("main_commit_sha"),
                "worker_commit_sha": output_ref.get("worker_commit_sha"),
            }
        elif status != "Excluded":
            raise click.ClickException(f"{source_id} has unsupported status {status!r}")
        plan.append(
            {
                "source_id": source_id,
                "registry": registry,
                "receipts": receipts,
                "promotion": promotion,
                "promoted_at": registry.get("updated_at") or datetime.now(UTC).isoformat(),
            }
        )
    return plan


@click.command()
@click.option("--db-uri", required=True)
@click.option("--sources", required=True)
@click.option("--out-uri", required=True)
def main(db_uri: str, sources: str, out_uri: str) -> None:
    source_ids = [source.strip() for source in sources.split(",") if source.strip()]
    with tempfile.TemporaryDirectory() as directory:
        local = Path(directory) / f"plan-{uuid.uuid4()}.db"
        filesystem, remote = fsspec.core.url_to_fs(db_uri, skip_instance_cache=True)
        with filesystem.open(remote, "rb") as source, local.open("wb") as sink:
            sink.write(source.read())
        plan = read_plan(local, source_ids)
    payload = "\n".join(json.dumps(entry, sort_keys=True) for entry in plan) + "\n"
    filesystem, remote = fsspec.core.url_to_fs(out_uri, skip_instance_cache=True)
    with filesystem.open(remote, "wb") as sink:
        sink.write(payload.encode())
    print("PLAN-JSONL-BEGIN", flush=True)
    for entry in plan:
        print(json.dumps(entry, sort_keys=True), flush=True)
    print("PLAN-JSONL-END", flush=True)


if __name__ == "__main__":
    main()
