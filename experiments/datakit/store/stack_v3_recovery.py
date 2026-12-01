# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recover Hero Stack v3 locators against a complete, pinned provider revision."""

import argparse
import hashlib
import json
import logging
import re
import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi
from huggingface_hub.hf_api import RepoFile
from marin.datakit.download.stack_v3 import HF_DATASET_ID
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.store.provider_reconstruction import (
    ProviderTransform,
    ReconstructionRecipe,
    provider_normalizer,
)
from experiments.datakit.store.reconstruct_selected_source import PROVIDER_COLUMNS
from experiments.datakit.store.upstream_locators import SourceFile, SourceManifest, SourceRef

logger = logging.getLogger(__name__)
IDENTITY_COLUMNS = ["repo_id", "commit_id"]
REQUEST_COLUMNS = [
    "marin_source",
    "id",
    "source_id",
    "commit_id",
    "source_rows",
    "normalized_shard",
    "normalized_row",
    "cluster_id",
    "quality_bucket",
]
IDENTITY_BATCH_SIZE = 8192
REPLAY_BATCH_SIZE = 8


@dataclass(frozen=True)
class ParquetPin:
    path: str
    size: int
    sha256: str

    def __post_init__(self):
        if not re.fullmatch(r"data/[^/]+\.parquet", self.path) or self.size <= 0:
            raise ValueError(f"Invalid Stack v3 Parquet path or size: {self.path}")
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError(f"Missing immutable LFS pin for {self.path}")


@dataclass(frozen=True)
class Snapshot:
    revision: str
    files: tuple[ParquetPin, ...]

    def __post_init__(self):
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("Use the full immutable Stack v3 commit SHA")
        names = [file.path for file in self.files]
        if not names or names != sorted(set(names)):
            raise ValueError("Stack v3 snapshot files must be unique and in lexical path order")


def discover_snapshot(revision: str) -> Snapshot:
    """Enumerate the complete original data directory at one immutable Hub commit."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Use the full immutable Stack v3 commit SHA")
    api = HfApi()
    if api.dataset_info(HF_DATASET_ID, revision=revision).sha != revision:
        raise ValueError("Hub resolved a different Stack v3 commit")
    files = []
    for entry in api.list_repo_tree(HF_DATASET_ID, "data", revision=revision, repo_type="dataset"):
        if isinstance(entry, RepoFile) and entry.path.endswith(".parquet"):
            if entry.lfs is None:
                raise ValueError(f"Stack v3 file lacks an LFS pin: {entry.path}")
            files.append(ParquetPin(entry.path, entry.size, entry.lfs.sha256))
    return Snapshot(revision, tuple(sorted(files, key=lambda file: file.path)))


@contextmanager
def open_parquet(snapshot: Snapshot, pin: ParquetPin) -> Iterator[pq.ParquetFile]:
    """Open a revision-pinned provider file for projected Parquet reads."""
    uri = f"hf://datasets/{HF_DATASET_ID}@{snapshot.revision}/{pin.path}"
    fs, path = filesystem_for(uri)
    info = fs.info(path, expand_info=True)
    lfs = info.get("lfs")
    if info["size"] != pin.size or lfs is None or lfs.sha256 != pin.sha256:
        raise ValueError(f"Provider pin changed for {pin.path}")
    with fs.open(path, "rb", block_size=64 * 1024, cache_type="none") as stream:
        yield pq.ParquetFile(stream, pre_buffer=False)


def build_index(snapshot: Snapshot, path: Path) -> SourceManifest:
    """Commit projected identity rows one file at a time and resume at file boundaries."""
    binding = json.dumps(asdict(snapshot), sort_keys=True)
    with closing(sqlite3.connect(path, timeout=60)) as db:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS snapshot (binding TEXT PRIMARY KEY)")
            db.execute("CREATE TABLE IF NOT EXISTS files (file_index INTEGER PRIMARY KEY, rows INTEGER NOT NULL)")
            db.execute(
                """CREATE TABLE IF NOT EXISTS positions (
                   repo_id INTEGER NOT NULL, commit_id TEXT NOT NULL, file_index INTEGER NOT NULL,
                   row_group INTEGER NOT NULL, group_row INTEGER NOT NULL, file_row INTEGER NOT NULL
                )"""
            )
            saved = db.execute("SELECT binding FROM snapshot").fetchall()
            if not saved:
                db.execute("INSERT INTO snapshot VALUES (?)", (binding,))
            elif saved != [(binding,)]:
                raise ValueError("This index is bound to a different Stack v3 snapshot")
        for file_index, pin in enumerate(snapshot.files):
            with db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM files WHERE file_index=?", (file_index,)).fetchone():
                    continue
                count = 0
                with open_parquet(snapshot, pin) as parquet:
                    for group in range(parquet.num_row_groups):
                        group_count = 0
                        for batch in parquet.iter_batches(
                            row_groups=[group], columns=IDENTITY_COLUMNS, batch_size=IDENTITY_BATCH_SIZE
                        ):
                            columns = batch.to_pydict()
                            db.executemany(
                                "INSERT INTO positions VALUES (?, ?, ?, ?, ?, ?)",
                                (
                                    (repo, commit, file_index, group, group_count + i, count + i)
                                    for i, (repo, commit) in enumerate(
                                        zip(columns["repo_id"], columns["commit_id"], strict=True)
                                    )
                                ),
                            )
                            group_count += batch.num_rows
                            count += batch.num_rows
                        if group_count != parquet.metadata.row_group(group).num_rows:
                            raise ValueError(f"Incomplete row group in {pin.path}")
                    if count != parquet.metadata.num_rows:
                        raise ValueError(f"Incomplete identity scan for {pin.path}")
                db.execute("INSERT INTO files VALUES (?, ?)", (file_index, count))
            logger.info("Indexed Stack v3 file %d/%d", file_index + 1, len(snapshot.files))
        with db:
            db.execute("CREATE INDEX IF NOT EXISTS repo_commit ON positions (repo_id, commit_id)")
        return _manifest(db, snapshot)


def _manifest(db: sqlite3.Connection, snapshot: Snapshot) -> SourceManifest:
    completed = db.execute("SELECT file_index, rows FROM files ORDER BY file_index").fetchall()
    indexed = db.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name='repo_commit'").fetchone()
    if not indexed or [index for index, _ in completed] != list(range(len(snapshot.files))):
        raise ValueError("Recovery requires a complete Stack v3 index")
    return SourceManifest(
        SourceRef(HF_DATASET_ID, "default", "train", snapshot.revision),
        tuple(SourceFile(snapshot.files[index].path, count) for index, count in completed),
        "Lexical original data/*.parquet path order at the pinned Hub revision, with verified physical row counts",
    )


def _load_requests(db: sqlite3.Connection, paths: list[str]) -> int:
    db.execute(
        """CREATE TEMP TABLE requests (
           occurrence INTEGER PRIMARY KEY, repo_id INTEGER NOT NULL, commit_id TEXT, id TEXT NOT NULL,
           payload TEXT NOT NULL
        )"""
    )
    count = 0
    for uri in paths:
        fs, path = filesystem_for(uri)
        with fs.open(path, "rb") as stream:
            parquet = pq.ParquetFile(stream)
            columns = [name for name in REQUEST_COLUMNS if name in parquet.schema_arrow.names]
            if not {"marin_source", "id", "source_id"} <= set(columns):
                raise ValueError(f"Request ledger lacks required Hero identity fields: {uri}")
            for batch in parquet.iter_batches(columns=columns, batch_size=IDENTITY_BATCH_SIZE):
                records = []
                for row in batch.to_pylist():
                    if row["marin_source"] != "stack-v3":
                        continue
                    repo_id = json.loads(row["source_id"]) if isinstance(row["source_id"], str) else row["source_id"]
                    commit = row.get("commit_id")
                    if type(repo_id) is not int or (commit is not None and (not isinstance(commit, str) or not commit)):
                        raise ValueError("Stack v3 recovery requires an integer repo_id and optional commit_id")
                    if not isinstance(row["id"], str) or not re.fullmatch(r"[0-9a-f]{32}", row["id"]):
                        raise ValueError("Stack v3 recovery requires the frozen Hero canonical ID")
                    records.append((count, repo_id, commit, row["id"], json.dumps(row)))
                    count += 1
                db.executemany("INSERT INTO requests VALUES (?, ?, ?, ?, ?)", records)
    if not count:
        raise ValueError("Request ledgers contain no Stack v3 occurrences")
    return count


def _verify_candidates(
    db: sqlite3.Connection, snapshot: Snapshot, manifest: SourceManifest, recipe: ReconstructionRecipe
) -> None:
    if recipe.transform is not ProviderTransform.STACK_V3:
        raise ValueError("Use the frozen Stack v3 reconstruction recipe")
    normalize = provider_normalizer(recipe)
    db.execute(
        """CREATE TEMP TABLE verified (
           repo_id INTEGER, commit_id TEXT, file_index INTEGER, file_row INTEGER, id TEXT
        )"""
    )
    candidates = db.execute(
        """SELECT DISTINCT p.file_index, p.row_group, p.group_row, p.file_row, p.repo_id, p.commit_id
           FROM (SELECT DISTINCT repo_id, commit_id FROM requests) AS r
           JOIN positions AS p ON p.repo_id=r.repo_id
               AND (r.commit_id IS NULL OR r.commit_id=p.commit_id)
           ORDER BY p.file_index, p.row_group, p.group_row"""
    )
    for file_index, entries in groupby(candidates, key=lambda row: row[0]):
        pin = snapshot.files[file_index]
        with open_parquet(snapshot, pin) as parquet:
            if parquet.metadata.num_rows != manifest.files[file_index].num_rows:
                raise ValueError(f"Row count changed for {pin.path}")
            group_starts = []
            position = 0
            for group in range(parquet.num_row_groups):
                group_starts.append(position)
                position += parquet.metadata.row_group(group).num_rows
            for group, matches in groupby(entries, key=lambda row: row[1]):
                group_start = group_starts[group]
                targets = iter(matches)
                target = next(targets)
                offset = 0
                for batch in parquet.iter_batches(
                    row_groups=[group],
                    columns=PROVIDER_COLUMNS[ProviderTransform.STACK_V3],
                    batch_size=REPLAY_BATCH_SIZE,
                ):
                    while target is not None and target[2] < offset + batch.num_rows:
                        _, _, group_row, file_row, repo_id, commit = target
                        row = batch.slice(group_row - offset, 1).to_pylist()[0]
                        identity = (row["repo_id"], row["commit_id"])
                        if identity != (repo_id, commit) or group_start + group_row != file_row:
                            raise ValueError(f"Indexed row identity changed for {pin.path}:{file_row}")
                        doc = next(normalize([row]), None)
                        db.execute(
                            "INSERT INTO verified VALUES (?, ?, ?, ?, ?)",
                            (repo_id, commit, file_index, file_row, None if doc is None else doc["id"]),
                        )
                        target = next(targets, None)
                    if target is None:
                        break
                    offset += batch.num_rows
                if target is not None:
                    raise ValueError(f"Could not reopen an indexed row in {pin.path}")
    db.execute("CREATE INDEX verified_identity ON verified(repo_id, commit_id)")


def _write_report(db: sqlite3.Connection, manifest: SourceManifest, output: Path) -> dict[str, int]:
    offsets = []
    total = 0
    for file in manifest.files:
        offsets.append(total)
        total += file.num_rows
    digest = manifest.sha256
    counts: Counter[str] = Counter()
    with output.open("x") as stream:
        for ordinal, repo, commit, canonical_id, payload in db.execute("SELECT * FROM requests ORDER BY occurrence"):
            hits = []
            examined = 0
            candidates = db.execute(
                """SELECT file_index, file_row, id, commit_id FROM verified
                   WHERE repo_id=? AND (? IS NULL OR commit_id=?) ORDER BY file_index, file_row""",
                (repo, commit, commit),
            )
            for file_index, file_row, actual_id, observed_commit in candidates:
                examined += 1
                if actual_id == canonical_id:
                    hits.append(
                        {
                            "source_ref": digest,
                            "file": manifest.files[file_index].path,
                            "row_offset": offsets[file_index] + file_row,
                            "file_row_offset": file_row,
                            "commit_id": observed_commit,
                        }
                    )
            if not examined:
                status = "missing_identity"
            elif not hits:
                status = "changed_content"
            elif len(hits) == 1:
                status = "recovered"
            else:
                status = "ambiguous"
            original = json.loads(payload)
            original["historical_source_rows"] = original.pop("source_rows", None)
            counts[status] += 1
            stream.write(
                json.dumps(
                    {
                        **original,
                        "occurrence": ordinal,
                        "status": status,
                        "candidates_checked": examined,
                        "matching_rows": hits,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    return dict(counts)


def recover(index: Path, requests: list[str], recipe: ReconstructionRecipe, output: Path) -> dict:
    """Write one metadata-only outcome per Stack v3 occurrence from the requested ledgers."""
    if output.exists():
        raise FileExistsError(f"Use a fresh recovery report directory: {output}")
    with closing(sqlite3.connect(f"{index.resolve().as_uri()}?mode=ro", uri=True)) as db:
        (binding,) = db.execute("SELECT binding FROM snapshot").fetchone()
        saved = json.loads(binding)
        snapshot = Snapshot(saved["revision"], tuple(ParquetPin(**file) for file in saved["files"]))
        manifest = _manifest(db, snapshot)
        # Requests and candidate verification stay disk-backed for large ledgers.
        db.execute("PRAGMA temp_store=FILE")
        count = _load_requests(db, requests)
        _verify_candidates(db, snapshot, manifest, recipe)
        output.mkdir()
        path = output / "recovery.jsonl"
        counts = _write_report(db, manifest, path)
        if sum(counts.values()) != count:
            raise ValueError("Recovery report does not account for every input occurrence")
    with path.open("rb") as stream:
        report_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "replacement_revision": snapshot.revision,
        "source_manifest": asdict(manifest),
        "source_manifest_sha256": manifest.sha256,
        "provider_file_pins": [asdict(file) for file in snapshot.files],
        "recipe": asdict(recipe),
        "occurrences": count,
        "outcomes": counts,
        "recovery_sha256": report_hash,
    }
    pending_marker = output / ".complete.pending"
    pending_marker.write_text(json.dumps(report, indent=2) + "\n")
    pending_marker.replace(output / "_complete.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="Index provider identity columns for a pinned revision")
    index.add_argument("--revision", required=True)
    index.add_argument("--index", required=True, type=Path)
    client = commands.add_parser("recover", help="Verify replacement locators for Hero selection or release ledgers")
    client.add_argument("--index", required=True, type=Path)
    client.add_argument("--requests", required=True, nargs="+")
    client.add_argument("--recipe", required=True, type=Path)
    client.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.command == "index":
        manifest = build_index(discover_snapshot(args.revision), args.index)
        logger.info("Complete Stack v3 index manifest %s", manifest.sha256)
    else:
        value = json.loads(args.recipe.read_text())
        value["transform"] = ProviderTransform(value["transform"])
        if "drop_fields" in value:
            value["drop_fields"] = tuple(value["drop_fields"])
        report = recover(args.index, args.requests, ReconstructionRecipe(**value), args.output)
        print(json.dumps(report["outcomes"], sort_keys=True))


if __name__ == "__main__":
    main()
