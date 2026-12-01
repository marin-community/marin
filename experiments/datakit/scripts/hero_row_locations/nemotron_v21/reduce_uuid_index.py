# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reduce one source and audit the exact bytes of its sealed UUID index."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from rigging.filesystem.buckets import filesystem_for

from . import uuid_index as worker


def audit_indexes(index: Path, archive: Path, binding_sha: str, ledgers: dict, manifest: dict) -> None:
    """Check the readback index against the frozen ledger counts and canonical ID set."""
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("ATTACH DATABASE ? AS historical", (archive.resolve().as_uri() + "?mode=ro",))
        worker.require(conn.execute("PRAGMA quick_check").fetchone() == ("ok",), "Index integrity check failed")
        worker.require(conn.execute("PRAGMA user_version").fetchone() == (2,), "Index version changed")
        worker.require(
            conn.execute("SELECT binding FROM catalog").fetchall() == [(binding_sha,)], "Index binding changed"
        )
        indexed = {int(key): rows for key, rows in conn.execute("SELECT key,main_rows FROM shards")}
        expected = {key: entry["selected_occurrences"] for key, entry in ledgers.items()}
        worker.require(indexed == expected, "Readback per-ledger selected main counts changed")
        bad = conn.execute(
            "SELECT 1 FROM records WHERE length(provider_uuid)!=16 OR length(id)!=16 OR is_main NOT IN (0,1) LIMIT 1"
        ).fetchone()
        worker.require(bad is None, "Invalid row in the durable UUID index")
        unique, main = conn.execute("SELECT COUNT(*),COALESCE(SUM(is_main),0) FROM records").fetchone()
        worker.require(
            (unique, main) == (manifest["summary"]["provider_uuids"], manifest["summary"]["main_provider_uuids"]),
            "UUID count changed on readback",
        )
        for query in (
            "SELECT id FROM historical.selected EXCEPT SELECT id FROM records WHERE is_main=1",
            "SELECT id FROM records EXCEPT SELECT id FROM historical.selected",
        ):
            worker.require(
                conn.execute(f"SELECT 1 FROM ({query}) LIMIT 1").fetchone() is None,
                "Readback canonical ID coverage differs from the archived selection",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-zero-marker-sha256", required=True)
    parser.add_argument("--scratch", default=Path("/tmp"), type=Path)
    parser.add_argument("--work-seconds", type=int, required=True)
    args = parser.parse_args()
    worker.require(0 < args.work_seconds <= worker.MAX_WORK_SECONDS, "Invalid UUID reduce time budget")
    source, ledgers, parts, binding, binding_sha, root = worker.load_job(
        args.plan, args.plan_sha256, args.source, args.output
    )
    worker.require(args.output == source["reserved_output_prefix"], "Output prefix differs from the frozen plan")
    zero_uri = f"{root}/batches/00000/_complete.json"
    worker.pinned_json(zero_uri, args.batch_zero_marker_sha256)
    worker.reduce_batches(source, ledgers, parts, binding, binding_sha, root, args.scratch, args.work_seconds)
    marker = f"{root}/_complete.json"
    marker_bytes = worker.read_bytes(marker, worker.METADATA_CAP)
    manifest = json.loads(marker_bytes)
    expected_batches = [f"{root}/batches/{i:05d}/_complete.json" for i in parts]
    worker.require(
        manifest["complete_uuid_index"] is True
        and manifest["complete_source_locators"] is False
        and manifest["binding"] == binding
        and manifest["binding_sha256"] == binding_sha
        and manifest["historical_selected_multiset_verified"] is True
        and manifest["quality_counts"] == source["expected_quality_counts"]
        and manifest["summary"]["selected_main_rows"] == source["selected_occurrences"]
        and [batch["marker"] for batch in manifest["batches"]] == expected_batches
        and manifest["batches"][0]["marker_sha256"] == args.batch_zero_marker_sha256,
        "Readback UUID manifest differs from frozen source or pinned batch zero",
    )
    historical = worker.pinned_json(
        binding["historical_selected_index_marker"], binding["historical_selected_index_marker_sha256"]
    )
    payload = manifest["index"]
    worker.require(payload["path"] == f"{root}/sha256={payload['sha256']}/uuid.sqlite", "Invalid index address")
    with TemporaryDirectory(prefix="hero-uuid-index-audit-", dir=args.scratch) as temporary:
        index = Path(temporary) / "provider-uuids.sqlite"
        archive = Path(temporary) / "historical.sqlite"
        archive_uri = historical["index_path"]
        archive_fs, archive_key = filesystem_for(archive_uri)
        worker.download(payload["path"], index, payload["size"], payload["sha256"], worker.INDEX_CAP)
        worker.download(archive_uri, archive, archive_fs.size(archive_key), historical["index_sha256"], worker.INDEX_CAP)
        audit_indexes(index, archive, binding_sha, ledgers, manifest)
    report = {
        "source": args.source,
        "binding_sha256": binding_sha,
        "uuid_completion_marker": marker,
        "uuid_completion_marker_sha256": worker.sha256(marker_bytes),
        "index": payload,
        "batches": len(parts),
        "ledgers": len(ledgers),
        "selected_occurrences": source["selected_occurrences"],
        "selected_distinct_ids": manifest["historical_distinct_ids"],
        "retained_duplicate_rows": manifest["summary"]["duplicate_rows"],
        "quality_counts": manifest["quality_counts"],
        "archived_selected_multiset_verified_by_reducer": True,
        "independent_index_readback_verified": True,
        "complete_source_locators": False,
    }
    audit_marker = f"{root}/independent-index-audit.json"
    worker.publish_marker(audit_marker, report)
    print(
        json.dumps(
            {"audit_marker": audit_marker, "audit_marker_sha256": worker.sha256(worker.stable_json(report)), **report}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
