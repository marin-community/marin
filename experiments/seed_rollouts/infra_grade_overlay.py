# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and publish a Hublot grade overlay that marks infrastructure failures absent.

Reads canonical rollout candidates and each shard's packed evidence, then merges the
new rows into a new immutable release under ``<nonagentic_root>/grade_overlays`` without
modifying any original ledger, evidence object, or the active ``current.json`` pointer.

The candidate list is produced read-only from the canonical Hublot index and contains
only the metadata needed to match rows and locate their evidence.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import logging
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from marin.rollouts.shards import provider_transport_failure
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.seed_rollouts.hublot.store import (
    DEFAULT_NONAGENTIC_ROOT,
    GRADE_OVERLAY_ATTEMPT_COLUMNS,
    GRADE_OVERLAY_COLUMNS,
)

logger = logging.getLogger("infra_grade_overlay")

INFRA_OUTCOMES = frozenset({"infra_error", "unavailable"})
OVERLAY_SCHEMA = pa.schema(
    [
        ("source", pa.string()),
        ("teacher", pa.string()),
        ("shard_id", pa.string()),
        ("pool_task_key", pa.string()),
        ("task_id", pa.string()),
        ("canonical_grade", pa.float64()),
        ("canonical_outcome", pa.string()),
        ("canonical_error_class", pa.string()),
        ("superseded_grade", pa.float64()),
        ("superseded_outcome", pa.string()),
        ("current_base_grade", pa.float64()),
        ("current_base_outcome", pa.string()),
        ("current_stop_reason", pa.string()),
        ("current_completion_tokens", pa.int64()),
        ("match_status", pa.string()),
        ("mode", pa.string()),
        ("current_parquet_path", pa.string()),
        ("current_row_index", pa.int64()),
        ("current_parquet_mtime", pa.float64()),
    ]
)


def overlay_key(row: dict[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        str(row["source"]),
        str(row["teacher"]),
        str(row["shard_id"]),
        str(row["pool_task_key"]),
        str(row["task_id"]),
    )


def evidence_path_for(parquet_path: str, shard_id: str) -> str:
    marker = f"/rollouts/{shard_id}.parquet"
    if marker in parquet_path:
        return parquet_path.replace(marker, f"/archives/{shard_id}/evidence.parquet")
    root = parquet_path.split("/rollouts/", 1)[0]
    return f"{root}/archives/{shard_id}/evidence.parquet"


def read_latest_failures(parquet_path: str, shard_id: str, keys: set[str]) -> dict[str, dict[str, Any] | None]:
    """Read the latest packed attempt failure for each requested pool task key."""
    path = StoragePath(evidence_path_for(parquet_path, shard_id))
    failures: dict[str, tuple[tuple[int, int, int], dict[str, Any] | None]] = {}
    if not path.exists():
        return {}
    try:
        with path.open("rb") as stream:
            parquet = pq.ParquetFile(stream, pre_buffer=False)
            available = set(parquet.schema_arrow.names)
            columns = [name for name in ("pool_task_key", "trial", "retry", "evidence") if name in available]
            if "pool_task_key" not in columns or "evidence" not in columns:
                return {}
            order = 0
            for batch in parquet.iter_batches(batch_size=4, columns=columns, use_threads=False):
                values = {name: batch.column(name).to_pylist() for name in columns}
                for index in range(batch.num_rows):
                    key = values["pool_task_key"][index]
                    order += 1
                    if key not in keys:
                        continue
                    trial = int(values.get("trial", [0] * batch.num_rows)[index] or 0)
                    retry = int(values.get("retry", [0] * batch.num_rows)[index] or 0)
                    raw = values["evidence"][index]
                    failure = None
                    if raw:
                        try:
                            failure = json.loads(raw).get("failure")
                        except ValueError:
                            failure = None
                    rank = (trial, retry, order)
                    previous = failures.get(key)
                    if previous is None or rank > previous[0]:
                        failures[key] = (rank, failure)
    except Exception as error:
        logger.warning("Could not read evidence %s: %s", path, error)
        return {}
    return {key: failure for key, (_, failure) in failures.items()}


def classify_candidates(candidates: list[dict[str, Any]], *, workers: int) -> tuple[list[dict[str, Any]], Counter]:
    """Add overlay records for infrastructure failures that still carry numeric grades."""
    records: list[dict[str, Any]] = []
    reasons: Counter = Counter()
    evidence_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        outcome = row.get("outcome")
        if row.get("grade") is None:
            continue
        if outcome in INFRA_OUTCOMES:
            records.append(overlay_record(row, reason="infra_numeric", failure=None))
            reasons["infra_numeric"] += 1
            continue
        if row.get("mode") == "agentic":
            evidence_groups[(str(row["parquet_path"]), str(row["shard_id"]))].append(row)

    def check_group(item: tuple[tuple[str, str], list[dict[str, Any]]]):
        (parquet_path, shard_id), rows = item
        keys = {str(row["pool_task_key"]) for row in rows}
        failures = read_latest_failures(parquet_path, shard_id, keys)
        matched = []
        for row in rows:
            failure = failures.get(str(row["pool_task_key"]))
            if provider_transport_failure(failure):
                matched.append(overlay_record(row, reason="provider_transport", failure=failure))
        return len(rows), matched

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(check_group, item) for item in evidence_groups.items()]
        done = 0
        for future in as_completed(futures):
            checked, matched = future.result()
            records.extend(matched)
            reasons["provider_transport"] += len(matched)
            reasons["evidence_rows_checked"] += checked
            done += 1
            if done % 100 == 0 or done == len(futures):
                logger.info("Checked %d/%d evidence shards (%d matches)", done, len(futures), len(records))
    return records, reasons


def overlay_record(row: dict[str, Any], *, reason: str, failure: dict[str, Any] | None) -> dict[str, Any]:
    exception_type = (failure or {}).get("exception_type") or (failure or {}).get("error_type")
    outcome = str(row.get("outcome") or "")
    error_class = row.get("error_class") or exception_type or outcome
    mode = str(row.get("mode") or "chat")
    teacher = str(row["teacher"])
    return {
        "source": str(row["source"]),
        "teacher": teacher,
        "shard_id": str(row["shard_id"]),
        "pool_task_key": str(row["pool_task_key"]),
        "task_id": str(row["task_id"]),
        "canonical_grade": None,
        "canonical_outcome": "infra_error",
        "canonical_error_class": str(error_class) if error_class else None,
        "superseded_grade": float(row["grade"]),
        "superseded_outcome": outcome or None,
        "current_base_grade": float(row["grade"]),
        "current_base_outcome": outcome or None,
        "current_stop_reason": row.get("stop_reason"),
        "current_completion_tokens": None if row.get("completion_tokens") is None else int(row["completion_tokens"]),
        "match_status": "exact",
        "mode": mode,
        "current_parquet_path": str(row["parquet_path"]),
        "current_row_index": int(row["row_index"]),
        "current_parquet_mtime": float(row["parquet_mtime"]),
        "reason": reason,
        "failure_exception_type": exception_type,
        "failure_provider_status": (failure or {}).get("provider_status_code"),
    }


def load_existing_overlay(nonagentic_root: str) -> tuple[list[dict[str, Any]], str | None]:
    overlay_dir = StoragePath(nonagentic_root) / "grade_overlays"
    current_path = overlay_dir / "current.json"
    if not current_path.exists():
        return [], None
    pointer = json.loads(current_path.read_text())
    release = pointer["release"]
    parquet_path = overlay_dir / release / "grades.parquet"
    data = parquet_path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != pointer["sha256"]:
        raise ValueError(f"Active grade overlay {release} failed its checksum")
    table = pq.read_table(io.BytesIO(data))
    columns = (*GRADE_OVERLAY_COLUMNS, *GRADE_OVERLAY_ATTEMPT_COLUMNS)
    existing = []
    for row in table.to_pylist():
        normalized = {column: row.get(column) for column in columns}
        if not normalized.get("mode"):
            normalized["mode"] = "chat"
        existing.append(normalized)
    logger.info("Loaded %d existing overlay rows from %s", len(existing), release)
    return existing, release


def publish_overlay(
    *,
    nonagentic_root: str,
    release: str,
    existing: list[dict[str, Any]],
    new_records: list[dict[str, Any]],
    previous_release: str | None,
) -> dict[str, Any]:
    overlay_dir = StoragePath(nonagentic_root) / "grade_overlays"
    dest_dir = overlay_dir / release
    dest_parquet = dest_dir / "grades.parquet"
    if dest_parquet.exists():
        raise FileExistsError(f"Overlay release already exists: {dest_parquet}")
    merged = existing + new_records
    table = pa.Table.from_pylist(merged, schema=OVERLAY_SCHEMA)
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd")
    payload = buf.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    dest_parquet.write_bytes(payload)
    pointer = {
        "release": release,
        "rows": len(merged),
        "sha256": digest,
        "previous_release": previous_release,
        "new_rows": len(new_records),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    (dest_dir / "pointer.json").write_text(json.dumps(pointer, indent=2) + "\n")
    return pointer


def summarize(
    matched: list[dict[str, Any]], kept: list[dict[str, Any]], reasons: Counter, *, candidate_count: int
) -> dict[str, Any]:
    def counts(records: list[dict[str, Any]]) -> dict[str, Any]:
        by_source_teacher: Counter = Counter()
        by_source: Counter = Counter()
        by_reason_source: Counter = Counter()
        by_reason: Counter = Counter()
        for record in records:
            source = record["source"]
            teacher = record["teacher"]
            reason = record.get("reason", "unknown")
            by_source_teacher[f"{source}\u0000{teacher}"] += 1
            by_source[source] += 1
            by_reason[reason] += 1
            by_reason_source[f"{reason}\u0000{source}"] += 1
        return {
            "by_source": dict(sorted(by_source.items())),
            "by_source_teacher": [
                {"source": key.split("\u0000", 1)[0], "teacher": key.split("\u0000", 1)[1], "rows": count}
                for key, count in sorted(by_source_teacher.items())
            ],
            "by_reason": dict(by_reason),
            "by_reason_source": [
                {"reason": key.split("\u0000", 1)[0], "source": key.split("\u0000", 1)[1], "rows": count}
                for key, count in sorted(by_reason_source.items())
            ],
        }

    return {
        "candidate_rows": candidate_count,
        "matched_rows": len(matched),
        "new_rows": len(kept),
        "skipped_existing": len(matched) - len(kept),
        "scan_reasons": dict(reasons),
        "matched": counts(matched),
        "new": counts(kept),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, type=Path, help="Gzipped JSON list from the canonical index")
    parser.add_argument("--nonagentic-root", default=DEFAULT_NONAGENTIC_ROOT)
    parser.add_argument("--release", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    configure_coreweave_s3()
    started = time.monotonic()
    with gzip.open(args.candidates, "rt") as handle:
        candidates = json.load(handle)
    logger.info("Loaded %d canonical candidate rows", len(candidates))
    records, reasons = classify_candidates(candidates, workers=args.workers)
    existing, previous_release = load_existing_overlay(args.nonagentic_root)
    existing_keys = {overlay_key(row) for row in existing}
    kept: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str, str]] = set()
    for record in records:
        key = overlay_key(record)
        if key in existing_keys or key in seen:
            continue
        seen.add(key)
        kept.append(record)
    summary = summarize(records, kept, reasons, candidate_count=len(candidates))
    summary["existing_overlay_release"] = previous_release
    summary["existing_overlay_rows"] = len(existing)
    summary["elapsed_seconds"] = round(time.monotonic() - started, 2)
    published = [
        {
            key: value
            for key, value in record.items()
            if key not in ("reason", "failure_exception_type", "failure_provider_status")
        }
        for record in kept
    ]
    if args.publish and not args.dry_run:
        pointer = publish_overlay(
            nonagentic_root=args.nonagentic_root,
            release=args.release,
            existing=existing,
            new_records=published,
            previous_release=previous_release,
        )
        summary["pointer"] = pointer
        overlay_dir = StoragePath(args.nonagentic_root) / "grade_overlays" / args.release
        summary_path = overlay_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        summary["pointer_path"] = str(overlay_dir / "pointer.json")
        summary["summary_path"] = str(summary_path)
        summary["grades_path"] = str(overlay_dir / "grades.parquet")
    print("INFRA_GRADE_OVERLAY " + json.dumps(summary, sort_keys=True, default=str), flush=True)


if __name__ == "__main__":
    main()
