#!/usr/bin/env python3
"""Print one source's registry row and receipts from an in-region Atlas catalog SQLite DB."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import uuid
from pathlib import Path

import click
import fsspec


@click.command()
@click.option("--db-uri", required=True)
@click.option("--source", "source_id", required=True)
def main(db_uri: str, source_id: str) -> None:
    with tempfile.TemporaryDirectory() as directory:
        local = Path(directory) / f"db-{uuid.uuid4()}.sqlite"
        fs, remote = fsspec.core.url_to_fs(db_uri, skip_instance_cache=True)
        with fs.open(remote, "rb") as source, local.open("wb") as sink:
            sink.write(source.read())
        connection = sqlite3.connect(local)
        connection.row_factory = sqlite3.Row
        row = connection.execute("SELECT * FROM atlas_v2_source_registry WHERE source_id = ?", (source_id,)).fetchone()
        receipts = connection.execute(
            "SELECT receipt_id, stage, status, stage_commit_sha, input_pin, output_ref, created_at "
            "FROM atlas_v2_stage_receipts WHERE source_id = ? ORDER BY created_at",
            (source_id,),
        ).fetchall()
    out = {
        "registry": dict(row) if row else None,
        "receipts": [
            {
                **{key: receipt[key] for key in ("receipt_id", "stage", "status", "stage_commit_sha", "created_at")},
                "input_pin": json.loads(receipt["input_pin"]) if receipt["input_pin"] else None,
                "output_ref": json.loads(receipt["output_ref"]) if receipt["output_ref"] else None,
            }
            for receipt in receipts
        ],
    }
    print("CATALOG-JSON-BEGIN", flush=True)
    print(json.dumps(out, indent=1, sort_keys=True, default=str), flush=True)
    print("CATALOG-JSON-END", flush=True)


if __name__ == "__main__":
    main()
