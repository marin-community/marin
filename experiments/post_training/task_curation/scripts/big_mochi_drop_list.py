# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared record and publication for the Big Mochi drop-list builders.

A drop list is one `task_spec` parquet version folder plus a manifest: the Big Mochi task
sets exclude every task in it. Each source's builder resolves its own reviewed rows, then
calls `write_version`, which refuses an existing version (version folders are immutable) and
records the commit that built it. `recorded_commit` makes a missing commit an error rather
than an "unknown" provenance value in an immutable manifest.
"""

import argparse
import io
import json
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath


TASK_SPEC_COLUMN = "task_spec"
"""The column every drop list carries: one TaskSpec document per dropped task."""


@dataclass(frozen=True)
class ReviewedDrop:
    """One reviewed task to exclude: its id, its source row, why, and where the evidence is."""

    task_id: str
    source_row: str
    reason: str
    evidence: str


def task_id(task_spec: str) -> str:
    """The TaskCompendium id of one published task spec document."""
    return json.loads(task_spec)["id"]


def recorded_commit(explicit: str | None) -> str:
    """The commit a manifest records: the explicit argument, else this checkout's HEAD.

    Raises when neither is available, so an immutable manifest never claims an unknown build.
    """
    if explicit:
        return explicit
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=top.stdout.strip()
    )
    return head.stdout.strip()


def write_version(root: StoragePath, version: str, table: pa.Table, manifest: dict) -> None:
    """Write one immutable drop-list version: `drops.parquet` plus `manifest.json`."""
    directory = root / version
    if directory.exists():
        raise FileExistsError(f"{directory} already exists")
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    (directory / "drops.parquet").write_bytes(buffer.getvalue())
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {directory}", flush=True)


def drops_manifest(drops: Iterable[ReviewedDrop]) -> list[dict]:
    """One manifest entry per reviewed drop, the same shape for every source's list."""
    return [
        {"task_id": drop.task_id, "source_row": drop.source_row, "reason": drop.reason, "evidence": drop.evidence}
        for drop in drops
    ]


def add_publication_arguments(parser: argparse.ArgumentParser, *, base_version: bool = False) -> None:
    """The flags every drop-list builder shares: the immutable version, the commit, the write switch."""
    if base_version:
        parser.add_argument("--base-version", required=True)
    parser.add_argument("--new-version", required=True)
    parser.add_argument("--commit", help="repository commit to record; defaults to `git rev-parse HEAD`")
    parser.add_argument("--write", action="store_true", help="write the new version; without it, only report")


def publish(
    root: StoragePath,
    version: str,
    table: pa.Table,
    *,
    builder: str,
    source: str,
    added: Sequence[ReviewedDrop],
    commit: str | None,
    extra: Mapping[str, object] | None = None,
) -> None:
    """Write one version with the manifest every drop list shares, plus this source's extra fields."""
    manifest = {
        **(extra or {}),
        "source": source,
        "rows": table.num_rows,
        "builder": builder,
        "commit": recorded_commit(commit),
        "added": drops_manifest(added),
    }
    write_version(root, version, table, manifest)
