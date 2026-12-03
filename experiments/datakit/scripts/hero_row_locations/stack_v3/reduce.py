# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seal a complete Stack v3 locator recovery from file receipts and frozen requests."""

import argparse
import hashlib
import io
import json
import logging
import re
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import prefix_join

from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    publish_marker,
    sha256,
    stable_json,
    upload_content,
)
from experiments.datakit.store.stack_v3_recovery import HF_DATASET_ID, ParquetPin, Snapshot
from experiments.datakit.store.upstream_locators import SourceFile, SourceManifest, SourceRef

MIB = 1024**2
CONFIG_LIMIT = 4 * MIB
REQUEST_LIMIT = 128 * MIB
MAX_SEALED_REQUEST_BYTES = 512 * MIB
RECEIPT_LIMIT = 32 * MIB
CLUSTER = 22
SOURCE = "stack-v3"
EXPECTED_FILES = 8192
EXPECTED_OCCURRENCES = 580134
EXPECTED_QUALITY_COUNTS = {0: 3470, 1: 187723, 2: 244675, 3: 136165, 4: 8101}
REQUEST_COLUMNS = ["id", "repo_id", "commit_id", "normalized_shard", "normalized_row", "quality_bucket"]
CANONICAL_HASH = re.compile(r"[0-9a-f]{32}")
RECOVERY_FILE_LIMITS = {
    "recovery.jsonl": 4 * 1024 * MIB,
    "receipt-inventory.json": 16 * MIB,
    "_complete.json": CONFIG_LIMIT,
}
RECOVERY_PUBLICATION_SCHEMA = "hero-stack-v3-recovery-publication-v1"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FileReceipt:
    rows: int
    identity_bytes: int
    replay_bytes: int
    candidates: list[tuple[int, str | None, int, str | None]]
    uri: str
    sha256: str


def read_bounded(uri: str, limit: int) -> bytes:
    fs, key = filesystem_for(uri)
    with fs.open(key, "rb", block_size=64 * 1024, cache_type="none") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Object exceeds its byte limit: {uri}")
    return data


def read_pinned(uri: str, limit: int, sha256: str) -> bytes:
    data = read_bounded(uri, limit)
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"SHA-256 mismatch: {uri}")
    return data


def canonical_or_none(value) -> bool:
    return value is None or (isinstance(value, str) and bool(CANONICAL_HASH.fullmatch(value)))


def valid_commit(value) -> bool:
    return value is None or (isinstance(value, str) and bool(value))


def nonnegative_integer(value) -> bool:
    return type(value) is int and value >= 0


def read_requests(request_pin: dict) -> bytes:
    """Read the request Parquet by digest with a bounded, measured size."""
    limit = request_pin.get("bytes", REQUEST_LIMIT)
    if type(limit) is not int or not 0 < limit <= MAX_SEALED_REQUEST_BYTES:
        raise ValueError("Invalid frozen request byte count")
    raw = read_pinned(request_pin["uri"], limit, request_pin["sha256"])
    if "bytes" in request_pin and len(raw) != limit:
        raise ValueError("Frozen request size differs from its binding")
    return raw


def load_requests(
    db: sqlite3.Connection, request_pin: dict, expected_occurrences: int, expected_qualities: dict[int, int] | None
) -> int:
    data = read_requests(request_pin)
    table = pq.ParquetFile(io.BytesIO(data))
    if table.metadata.num_rows != expected_occurrences or request_pin["count"] != expected_occurrences:
        raise ValueError("Request count disagrees with frozen selection")
    db.execute(
        """CREATE TABLE requests (
            ordinal INTEGER PRIMARY KEY, id TEXT NOT NULL, repo_id INTEGER NOT NULL, commit_id TEXT,
            normalized_shard TEXT NOT NULL, normalized_row INTEGER NOT NULL, quality_bucket INTEGER NOT NULL,
            UNIQUE (normalized_shard, normalized_row)
        )"""
    )
    totals = Counter()
    ordinal = 0
    for batch in table.iter_batches(columns=REQUEST_COLUMNS, batch_size=16384):
        rows = []
        for row in batch.to_pylist():
            canonical, repo, commit, shard, offset, quality = (row[name] for name in REQUEST_COLUMNS)
            if (
                canonical is None
                or not canonical_or_none(canonical)
                or type(repo) is not int
                or not valid_commit(commit)
                or not isinstance(shard, str)
                or not shard
                or not nonnegative_integer(offset)
                or type(quality) is not int
                or quality not in EXPECTED_QUALITY_COUNTS
            ):
                raise ValueError(f"Invalid frozen Stack v3 request at occurrence {ordinal}")
            rows.append((ordinal, canonical, repo, commit, shard, offset, quality))
            totals[quality] += 1
            ordinal += 1
        db.executemany("INSERT INTO requests VALUES (?,?,?,?,?,?,?)", rows)
    if ordinal != expected_occurrences or (expected_qualities is not None and totals != expected_qualities):
        raise ValueError("Frozen request count or quality buckets do not reconcile")
    db.execute("CREATE INDEX request_identity ON requests (repo_id, commit_id)")
    return ordinal


def read_receipt(prefix: str, snapshot: Snapshot, config_sha256: str, requests_sha256: str, index: int) -> FileReceipt:
    uri = prefix_join(prefix, f"files/{index:05d}.json")
    raw = read_bounded(uri, RECEIPT_LIMIT)
    data = json.loads(raw)
    if (
        type(data["file_index"]) is not int
        or data["file_index"] != index
        or data["pin"] != asdict(snapshot.files[index])
        or data["config_sha256"] != config_sha256
        or data["revision"] != snapshot.revision
        or data["requests_sha256"] != requests_sha256
        or data["complete"] is not True
    ):
        raise ValueError(f"Receipt binding differs from the recovery plan: {uri}")
    rows = identity_bytes = replay_bytes = 0
    replayed_ranges = []
    for group_index, group in enumerate(data["row_groups"]):
        if (
            group["index"] != group_index
            or group["first_file_row"] != rows
            or any(
                not nonnegative_integer(group[key])
                for key in ("index", "first_file_row", "rows", "identity_projected_bytes", "replay_projected_bytes")
            )
            or (group["rows"] and not group["identity_projected_bytes"])
        ):
            raise ValueError(f"Discontinuous row group coverage: {uri}")
        if group["replay_projected_bytes"]:
            replayed_ranges.append(range(rows, rows + group["rows"]))
        rows += group["rows"]
        identity_bytes += group["identity_projected_bytes"]
        replay_bytes += group["replay_projected_bytes"]
    totals = {"rows_read": rows, "identity_projected_bytes": identity_bytes, "replay_projected_bytes": replay_bytes}
    if any(not nonnegative_integer(data[key]) or value != data[key] for key, value in totals.items()):
        raise ValueError(f"Receipt row or projection totals disagree: {uri}")
    if identity_bytes + replay_bytes > 2 * snapshot.files[index].size:
        raise ValueError(f"Receipt exceeds the pinned file read envelope: {uri}")
    candidates = []
    seen = set()
    for candidate in data["candidates"]:
        repo, commit, row, canonical = (candidate[key] for key in ("repo_id", "commit_id", "file_row", "id"))
        if (
            type(repo) is not int
            or not valid_commit(commit)
            or not nonnegative_integer(row)
            or row in seen
            or not any(row in offsets for offsets in replayed_ranges)
            or not canonical_or_none(canonical)
        ):
            raise ValueError(f"Invalid or repeated provider row candidate: {uri}")
        seen.add(row)
        candidates.append((repo, commit, row, canonical))
    return FileReceipt(rows, identity_bytes, replay_bytes, candidates, uri, hashlib.sha256(raw).hexdigest())


def load_receipts(
    db: sqlite3.Connection, prefix: str, snapshot: Snapshot, config_sha256: str, requests_sha256: str, workers: int
) -> list[dict]:
    db.execute(
        """CREATE TABLE candidates (
            repo_id INTEGER NOT NULL, commit_id TEXT, file_index INTEGER NOT NULL,
            file_row INTEGER NOT NULL, id TEXT
        )"""
    )
    inventory = []
    first_split_row = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for group in batched(range(len(snapshot.files)), 2 * workers):
            results = pool.map(
                lambda index: read_receipt(prefix, snapshot, config_sha256, requests_sha256, index), group
            )
            for index, receipt in zip(group, results, strict=True):
                db.executemany(
                    "INSERT INTO candidates VALUES (?,?,?,?,?)",
                    ((repo, commit, index, row, canonical) for repo, commit, row, canonical in receipt.candidates),
                )
                inventory.append(
                    {
                        "file_index": index,
                        "uri": receipt.uri,
                        "sha256": receipt.sha256,
                        "first_split_row": first_split_row,
                        "rows": receipt.rows,
                        "identity_projected_bytes": receipt.identity_bytes,
                        "replay_projected_bytes": receipt.replay_bytes,
                        "candidates": len(receipt.candidates),
                    }
                )
                first_split_row += receipt.rows
            if group[-1] % (256 * workers) < 2 * workers:
                logger.info("Validated Stack v3 receipts %d/%d", group[-1] + 1, len(snapshot.files))
    if db.execute(
        """SELECT 1 FROM candidates AS c
           WHERE NOT EXISTS (SELECT 1 FROM requests WHERE repo_id=c.repo_id AND commit_id=c.commit_id)
             AND NOT EXISTS (SELECT 1 FROM requests WHERE repo_id=c.repo_id AND commit_id IS NULL)
           LIMIT 1"""
    ).fetchone():
        raise ValueError("Provider receipt contains an identity outside the frozen requests")
    db.execute("CREATE INDEX candidate_identity ON candidates (repo_id, commit_id, id, file_index, file_row)")
    db.execute("CREATE INDEX candidate_repo ON candidates (repo_id, id, file_index, file_row)")
    return inventory


def write_recovery(
    db: sqlite3.Connection, manifest: SourceManifest, inventory: list[dict], output: Path, cluster: int
) -> tuple[dict, dict]:
    outcomes = Counter()
    quality_outcomes = defaultdict(Counter)
    source_sha = manifest.sha256
    with output.open("x") as stream:
        for ordinal, canonical, repo, commit, shard, offset, quality in db.execute(
            "SELECT * FROM requests ORDER BY ordinal"
        ):
            predicate, args = ("repo_id=?", (repo,)) if commit is None else ("repo_id=? AND commit_id=?", (repo, commit))
            (examined,) = db.execute(f"SELECT COUNT(*) FROM candidates WHERE {predicate}", args).fetchone()
            hits = [
                {
                    "source_ref": source_sha,
                    "file": manifest.files[file_index].path,
                    "row_offset": inventory[file_index]["first_split_row"] + file_row,
                    "file_row_offset": file_row,
                    "commit_id": observed_commit,
                }
                for file_index, file_row, observed_commit in db.execute(
                    f"""SELECT file_index, file_row, commit_id FROM candidates
                        WHERE {predicate} AND id=? ORDER BY file_index, file_row""",
                    (*args, canonical),
                )
            ]
            if not examined:
                status = "missing_identity"
            elif not hits:
                status = "changed_content"
            else:
                status = "recovered" if len(hits) == 1 else "ambiguous"
            outcomes[status] += 1
            quality_outcomes[quality][status] += 1
            row = {
                "occurrence": ordinal,
                "id": canonical,
                "source_id": repo,
                "commit_id": commit,
                "marin_source": SOURCE,
                "cluster_id": cluster,
                "normalized_shard": shard,
                "normalized_row": offset,
                "quality_bucket": quality,
                "status": status,
                "candidates_checked": examined,
                "matching_rows": hits,
            }
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    return dict(outcomes), {quality: dict(counts) for quality, counts in sorted(quality_outcomes.items())}


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reduce(
    config_uri: str,
    config_sha256: str,
    receipt_prefix: str,
    output: Path,
    *,
    workers: int = 8,
    expected_files: int = EXPECTED_FILES,
    expected_occurrences: int | None = None,
) -> dict:
    """Verify every pinned receipt before emitting any complete recovery artifact."""
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    if min(workers, expected_files) < 1:
        raise ValueError("Require positive file, request and worker counts")
    config = json.loads(read_pinned(config_uri, CONFIG_LIMIT, config_sha256))
    snapshot = Snapshot(config["revision"], tuple(ParquetPin(**file) for file in config["files"]))
    if len(snapshot.files) != expected_files:
        raise ValueError("Pinned provider inventory does not cover the expected complete revision")
    request_pin = config["requests"]
    scope = config.get("sealed_selection")
    cluster = CLUSTER
    if scope is not None:
        cluster = scope["cluster"]
        if expected_occurrences is not None and expected_occurrences != scope["selected_occurrences"]:
            raise ValueError("Requested occurrence count differs from the sealed selection")
        expected_occurrences = scope["selected_occurrences"]
        expected_qualities = {int(bucket): count for bucket, count in scope["quality_counts"].items()}
    else:
        expected_occurrences = EXPECTED_OCCURRENCES if expected_occurrences is None else expected_occurrences
        expected_qualities = EXPECTED_QUALITY_COUNTS if expected_occurrences == EXPECTED_OCCURRENCES else None
    if expected_occurrences < 1:
        raise ValueError("Require a positive request count")
    with TemporaryDirectory(prefix=".stack-v3-reduce-", dir=output.parent) as directory:
        temp = Path(directory)
        with closing(sqlite3.connect(temp / "reducer.sqlite")) as db, db:
            db.execute("PRAGMA temp_store=FILE")
            count = load_requests(db, request_pin, expected_occurrences, expected_qualities)
            inventory = load_receipts(db, receipt_prefix, snapshot, config_sha256, request_pin["sha256"], workers)
            manifest = SourceManifest(
                SourceRef(HF_DATASET_ID, "default", "train", snapshot.revision),
                tuple(SourceFile(pin.path, item["rows"]) for pin, item in zip(snapshot.files, inventory, strict=True)),
                "Lexical original data/*.parquet path order at the pinned Hub revision, "
                "with verified physical row counts",
            )
            result = temp / "result"
            result.mkdir()
            report_path = result / "recovery.jsonl"
            outcomes, quality_outcomes = write_recovery(db, manifest, inventory, report_path, cluster)
            if sum(outcomes.values()) != count:
                raise ValueError("Recovery report does not account for every frozen occurrence")
        inventory_path = result / "receipt-inventory.json"
        inventory_path.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
        marker = {
            "cluster": cluster,
            "complete_revision": True,
            "replacement_revision": snapshot.revision,
            "config_sha256": config_sha256,
            "provider_file_pins": [asdict(pin) for pin in snapshot.files],
            "source_manifest": asdict(manifest),
            "source_manifest_sha256": manifest.sha256,
            "recipe": config["recipe"],
            "requests": request_pin,
            "receipt_inventory_sha256": file_sha256(inventory_path),
            "recovery_sha256": file_sha256(report_path),
            "file_count": len(inventory),
            "rows_read": sum(item["rows"] for item in inventory),
            "identity_projected_bytes": sum(item["identity_projected_bytes"] for item in inventory),
            "replay_projected_bytes": sum(item["replay_projected_bytes"] for item in inventory),
            "candidate_rows": sum(item["candidates"] for item in inventory),
            "occurrences": count,
            "outcomes": outcomes,
            "quality_counts": {quality: sum(counts.values()) for quality, counts in quality_outcomes.items()},
            "quality_outcomes": quality_outcomes,
        }
        (result / "_complete.json").write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")
        result.rename(output)
    return marker


def publish_recovery(output: Path, root: str, config: dict, receipts: str) -> dict:
    """Publish digest-addressed artifacts and verify every remote object before sealing."""
    publication = {
        "schema": RECOVERY_PUBLICATION_SCHEMA,
        "config": config,
        "receipt_prefix": receipts,
        "objects": {name: upload_content(output / name, root, name, cap) for name, cap in RECOVERY_FILE_LIMITS.items()},
    }
    uri = prefix_join(root, "recovery-publication.json")
    publish_marker(uri, publication)
    return {"uri": uri, "sha256": sha256(stable_json(publication))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--receipt-prefix", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--expected-files", type=int, default=EXPECTED_FILES)
    parser.add_argument("--expected-occurrences", type=int)
    parser.add_argument("--publish-prefix")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    report = reduce(
        args.config,
        args.config_sha256,
        args.receipt_prefix,
        args.output,
        workers=args.workers,
        expected_files=args.expected_files,
        expected_occurrences=args.expected_occurrences,
    )
    if args.publish_prefix:
        publication = publish_recovery(
            args.output,
            args.publish_prefix,
            {"uri": args.config, "sha256": args.config_sha256},
            args.receipt_prefix,
        )
        print(json.dumps({"recovery_publication": publication}, sort_keys=True))
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "outcomes",
                    "file_count",
                    "rows_read",
                    "identity_projected_bytes",
                    "replay_projected_bytes",
                    "recovery_sha256",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
