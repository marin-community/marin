#!/usr/bin/env python3
"""In-region readback of the Kimina stage catalog receipts and registry state."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

import fsspec

DB_URI = (
    "s3://marin-us-east-02a/marin/scratch/atlas-manager/burndown-pending-0101/shard-5/"
    "results/kimina-s16/atlas_v2.db"
)


def main() -> None:
    local = Path(tempfile.mkdtemp()) / "atlas_v2.db"
    fs, path = fsspec.core.url_to_fs(DB_URI)
    with fs.open(path, "rb") as src, local.open("wb") as dst:
        dst.write(src.read())
    with sqlite3.connect(f"file:{local}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        for row in conn.execute("select * from atlas_v2_source_registry"):
            print("REGISTRY", json.dumps(dict(row), default=str, sort_keys=True), flush=True)
        for row in conn.execute(
            "select receipt_id, stage, status, input_pin, output_ref, created_at "
            "from atlas_v2_stage_receipts order by created_at"
        ):
            output = row["output_ref"]
            pin = row["input_pin"]
            print(
                "RECEIPT",
                json.dumps(
                    {
                        "receipt_id": row["receipt_id"],
                        "stage": row["stage"],
                        "status": row["status"],
                        "input_pin": json.loads(pin) if isinstance(pin, str) else pin,
                        "output_ref": json.loads(output) if isinstance(output, str) else output,
                        "created_at": row["created_at"],
                    },
                    default=str,
                    sort_keys=True,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
