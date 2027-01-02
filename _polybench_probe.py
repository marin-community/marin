#!/usr/bin/env python3
"""In-region: reproduce SWE-PolyBench golden controls for specific raw rows with full diagnostics."""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
import tempfile
from pathlib import Path

import click
import fsspec
import pyarrow.csv as pacsv
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from shellbox.context import ShellboxContext
from rigging.secrets import get_secret
from taskcompendium.models import Source
from taskcompendium.pipeline.models import Controls, RawRow
from taskcompendium.pipeline.verification import DIAGNOSTIC_TAIL_CHARS
import taskcompendium.pipeline.verification as verification
from taskcompendium.pipeline.controls import run_controls
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store
from experiments.post_training.task_curation.datasets import swe_polybench

CSV_BLOCK_BYTES = 1 << 25


@click.command()
@click.option("--db-uri", required=True)
@click.option("--source-id", required=True)
@click.option("--rows", required=True)
@click.option("--tail-chars", default=30000, type=int)
def main(db_uri: str, source_id: str, rows: str, tail_chars: int) -> None:
    verification.DIAGNOSTIC_TAIL_CHARS = tail_chars
    local = Path(tempfile.mkdtemp()) / "atlas.db"
    fs, path = fsspec.core.url_to_fs(db_uri)
    with fs.open(path, "rb") as src:
        local.write_bytes(src.read())
    with sqlite3.connect(local) as conn:
        conn.row_factory = sqlite3.Row
        receipt = conn.execute(
            "select output_ref from atlas_v2_stage_receipts where source_id=? and stage='archive' and status='valid'",
            (source_id,),
        ).fetchone()
    out = json.loads(receipt["output_ref"]) if isinstance(receipt["output_ref"], str) else receipt["output_ref"]
    store = open_object_store("s3://marin-us-east-02a/marin/scratch/atlas-manager/promote-0102-a/storage")
    manifest = store.read_json_verified(out["manifest_uri"], expected_sha256=out["manifest_sha256"])
    entry = next(f for f in manifest["files"] if str(f["relpath"]).endswith(".csv"))
    raw = store.read_bytes_verified(str(entry["s3_uri"]), expected_sha256=str(entry["sha256"]))
    table = pacsv.read_csv(
        io.BytesIO(raw),
        read_options=pacsv.ReadOptions(block_size=CSV_BLOCK_BYTES),
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
    )
    records = table.to_pylist()
    key = get_secret(ACCOUNT_KEY_ENVS[Account.DATA])

    from shellbox.backends.daytona.machine import DaytonaImageBuild, DaytonaMachineFactory

    factory = DaytonaMachineFactory(
        client_factory=DaytonaConnection(api_key=key).client_factory(),
        image_build=DaytonaImageBuild.DECLARATIVE,
    )
    controls = Controls(golden=swe_polybench.golden_fix, memory_mb=8192, storage_mb=10240)
    for index in sorted(int(v) for v in rows.split(",") if v.strip()):
        machines = ShellboxContext((factory,))
        row = records[index]
        raw_row = RawRow(
            id=str(index),
            source=Source(dataset="SWE-PolyBench", revision=swe_polybench.REVISION, row=str(index), importer_revision="diag"),
            data=row,
        )
        task = swe_polybench.convert(raw_row, None)
        if not hasattr(task, "grader"):
            print(f"[probe:{index}] rejection={task}", flush=True)
            continue
        print(
            f"[probe:{index}] instance={row.get('instance_id')} repo={row.get('repo')} "
            f"workdir={task.environment_requirements.working_directory} "
            f"cmd={row.get('test_command')}",
            flush=True,
        )
        env = task.environment_requirements.model_copy(update={"offline_after_setup": True})
        task = task.model_copy(update={"environment_requirements": env})
        report = run_controls(task, controls=controls, machines=machines)
        for check in report.checks:
            print(f"[probe:{index}] check={check.check} status={check.status} detail_len={len(check.detail)}", flush=True)
            if check.status.value not in ("pass",):
                print(f"[probe:{index}] DETAIL_BEGIN\n{check.detail}\n[probe:{index}] DETAIL_END", flush=True)
    print("[probe] done", flush=True)


if __name__ == "__main__":
    main()
