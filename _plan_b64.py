#!/usr/bin/env python3
"""In-region: emit the live-Postgres plan for a staging catalog as chunked base64 JSONL.

Reads the staging SQLite catalog from object storage inside the region, validates the staged
catalog rows, and prints the promotion plan in fixed-width base64 chunks so the workstation can
recover it from the Iris job log without any local object-storage read.
"""

from __future__ import annotations

import base64
import json
import tempfile
import uuid
import zlib
from pathlib import Path

import click
import fsspec

from _live_plan import read_plan

CHUNK_SIZE = 4096


@click.command()
@click.option("--db-uri", required=True)
@click.option("--sources", required=True)
@click.option("--out-uri", default=None)
def main(db_uri: str, sources: str, out_uri: str | None) -> None:
    source_ids = [source.strip() for source in sources.split(",") if source.strip()]
    with tempfile.TemporaryDirectory() as directory:
        local = Path(directory) / f"plan-{uuid.uuid4()}.db"
        filesystem, remote = fsspec.core.url_to_fs(db_uri, skip_instance_cache=True)
        with filesystem.open(remote, "rb") as source, local.open("wb") as sink:
            sink.write(source.read())
        plan = read_plan(local, source_ids)
    payload = "\n".join(json.dumps(entry, sort_keys=True) for entry in plan) + "\n"
    if out_uri:
        filesystem, remote = fsspec.core.url_to_fs(out_uri, skip_instance_cache=True)
        with filesystem.open(remote, "wb") as sink:
            sink.write(payload.encode())
    encoded = base64.b64encode(zlib.compress(payload.encode(), 9)).decode()
    print(f"PLAN-B64-META sources={len(source_ids)} bytes={len(payload)} encoded={len(encoded)}", flush=True)
    print("PLAN-B64-BEGIN", flush=True)
    for offset in range(0, len(encoded), CHUNK_SIZE):
        print(f"PLAN-B64:{encoded[offset : offset + CHUNK_SIZE]}", flush=True)
    print("PLAN-B64-END", flush=True)


if __name__ == "__main__":
    main()
