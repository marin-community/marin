#!/usr/bin/env python3
"""In-region: run a shell command inside one SWE-PolyBench row's published image."""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
import tempfile
from dataclasses import replace
from pathlib import Path

import click
import fsspec
import pyarrow.csv as pacsv
from rigging.secrets import get_secret
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from shellbox.context import ShellboxContext
from shellbox.machine import Command, NetworkPolicy
from shellbox.requirements import machine_spec
from taskcompendium.models import Source
from taskcompendium.pipeline.models import RawRow
from taskcompendium.runtime.environment import resolve_host_environment

from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store
from experiments.post_training.task_curation.datasets import swe_polybench

CSV_BLOCK_BYTES = 1 << 25


async def _run(image_workdir: str, instance: str, digest: str, command: str) -> None:
    from shellbox.backends.daytona.machine import DaytonaImageBuild, DaytonaMachineFactory

    key = get_secret(ACCOUNT_KEY_ENVS[Account.DATA])
    factory = DaytonaMachineFactory(
        client_factory=DaytonaConnection(api_key=key).client_factory(),
        image_build=DaytonaImageBuild.DECLARATIVE,
    )
    raw_row = RawRow(
        id="0",
        source=Source(dataset="SWE-PolyBench", revision=swe_polybench.REVISION, row="0", importer_revision="diag"),
        data={
            "instance_id": instance,
            "repo": "microsoft/vscode" if "vscode" in instance else "tailwindlabs/tailwindcss",
            "language": "TypeScript",
            "problem_statement": "diag",
            "base_commit": "0" * 40,
            "patch": "x",
            "test_patch": "x",
            "test_command": "true",
            "F2P": "['x']",
            "P2P": "[]",
        },
    )
    original = swe_polybench.PUBLISHED_IMAGES.get(instance)
    if original is not None:
        task = swe_polybench.convert(raw_row, None)
    else:
        raise SystemExit(f"unknown instance {instance}")
    env = task.environment_requirements.model_copy(update={"offline_after_setup": False, "network": NetworkPolicy.ALLOW})
    request = machine_spec(env)
    request = await asyncio.to_thread(resolve_host_environment, env, request, {})
    request = replace(
        request,
        network=NetworkPolicy.ALLOW,
        offline_after_setup=False,
        cpus=4,
        memory_mb=8192,
        storage_mb=10240,
        startup_timeout=1800,
    )
    async with ShellboxContext((factory,)) as ctx:
        machine = await ctx.create_machine(request)
        try:
            result = await machine.run(Command(("bash", "-c", command), cwd=image_workdir, timeout=180))
        finally:
            await machine.close()
    print(f"[cmd] exit={result.exit_code} reason={result.reason} truncated={result.stdout_truncated}", flush=True)
    print("[cmd] STDOUT_BEGIN", flush=True)
    print(result.stdout.decode(errors="replace"), flush=True)
    print("[cmd] STDOUT_END", flush=True)
    print(result.stderr.decode(errors="replace")[-12000:], flush=True)


@click.command()
@click.option("--db-uri", required=True)
@click.option("--rows", required=True)
@click.option("--command", required=True)
def main(db_uri: str, rows: str, command: str) -> None:
    local = Path(tempfile.mkdtemp()) / "atlas.db"
    fs, path = fsspec.core.url_to_fs(db_uri)
    with fs.open(path, "rb") as src:
        local.write_bytes(src.read())
    with sqlite3.connect(local) as conn:
        conn.row_factory = sqlite3.Row
        receipt = conn.execute(
            "select output_ref from atlas_v2_stage_receipts where source_id=? and stage='archive' and status='valid'",
            ("AmazonScience:SWE-PolyBench/typescript",),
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
    index = int(rows.split(",")[0])
    row = table.to_pylist()[index]
    instance = str(row["instance_id"])
    image = swe_polybench.PUBLISHED_IMAGES[instance]
    asyncio.run(_run(image.workdir, instance, image.digest, command))


if __name__ == "__main__":
    main()
