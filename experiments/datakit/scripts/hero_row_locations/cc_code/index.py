# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build or resume a SQLite source locator index from sealed CC Code projections."""

import json
import os
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations.cc_code.io import (
    check_text_proof,
    config_parser,
    download,
    exists,
    load_config,
    parse_manifest,
    publish_file,
    publish_marker,
    read_marker,
    require,
)
from experiments.datakit.store.source_locator_index import (
    append_native_source_locator_file,
    initialize_native_source_locator_index,
    summarize_source_locator_index,
)
from experiments.datakit.store.upstream_locators import SourceManifest


def _load_projections(config: dict) -> tuple[dict, SourceManifest, list[dict]]:
    root = config["projection_root"].rstrip("/")
    completion, _ = read_marker(f"{root}/_complete.json")
    require(
        completion["complete_provider_projections"] and completion["binding_sha256"] == config["binding_sha256"],
        "Projection coverage is incomplete or bound to a different UUID index",
    )
    paths = completion["file_completions"]
    require(
        len(paths) == completion["files"] == completion["expected_files"] == config["provider_files"],
        "Projection count differs from the provider inventory",
    )
    catalogue, _ = read_marker(f"{root}/sources.json")
    manifest_sha = config["source_manifest_sha256"]
    manifest = parse_manifest(catalogue[manifest_sha], manifest_sha)
    files = [read_marker(path)[0] for path in paths]
    for i, (proof, file) in enumerate(zip(files, manifest.files, strict=True)):
        require(
            proof["file_index"] == i
            and proof["complete_provider_file"]
            and proof["proof_type"] == "retained_provider_uuid"
            and proof["binding_sha256"] == config["binding_sha256"]
            and proof["source_manifest_sha256"] == manifest_sha
            and proof["source_sha256"] == config["source_sha256"]
            and proof["selected_index_sha256"] == config["selected_index_sha256"]
            and proof["provider_path"] == file.path
            and proof["provider_rows"] == file.num_rows,
            f"Provider projection binding differs: {file.path}",
        )
    check_text_proof(files[0], config["recipe"])
    require(
        completion["matching_provider_rows"]
        == sum(proof["matching_provider_rows"] for proof in files)
        == config["expected_witnesses"],
        "Projection witness count differs",
    )
    return catalogue, manifest, files


def _restore_seed(local: Path, root: str, manifest: SourceManifest, config: dict) -> dict | None:
    for marker in (f"{root}/_complete.json", f"{root}/_checkpoint.json"):
        if exists(marker):
            seed, _ = read_marker(marker)
            require(
                seed["binding"] == config["binding"] and seed["uuid_binding_sha256"] == config["binding_sha256"],
                "Existing index checkpoint binding differs",
            )
            require(seed["index_bytes"] <= config["max_index_bytes"], "Existing index exceeds the size cap")
            download(seed["index"], local, seed["index_bytes"], seed["index_sha256"])
            with local.open("r+b") as cached:
                os.fsync(cached.fileno())
                if sys.platform == "linux":
                    os.posix_fadvise(cached.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            return seed
    initialize_native_source_locator_index(str(local), manifest, config["binding_sha256"])
    return None


def _checkpoint(
    local: Path,
    catalogue: dict,
    manifest: SourceManifest,
    config: dict,
    seed: dict | None,
    started: float,
    indexed: int,
    read_bytes: int,
    reason: str | None,
) -> dict:
    root = config["output_root"].rstrip("/")
    with closing(sqlite3.connect(local)) as db:
        require(db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0, "Index checkpoint WAL is blocked")
        missing_main = db.execute("SELECT COUNT(*) FROM documents WHERE is_main=0").fetchone()[0]
        unfinished = db.execute("SELECT COUNT(*) FROM native_progress").fetchone()[0]
    summary = summarize_source_locator_index(str(local), manifest)
    complete = indexed == config["provider_files"]
    audit_failed = complete and not (
        unfinished == missing_main == 0
        and summary["distinct_documents"] == config["selected_main_rows"]
        and summary["distinct_locations"] == summary["indexed_matching_outputs"] == config["expected_witnesses"]
        and summary["indexed_chunks"] == config["provider_files"]
    )
    if audit_failed:
        complete = False
        reason = "source_coverage_audit_failed"
    if seed is not None and seed.get("complete_index"):
        require(complete and summary == seed["summary"], "Previously complete source index no longer matches")
        return {"already_complete": True, "index": seed["index"], "summary": summary}
    destination = f"{root}/attempt={uuid4().hex}/source-locators.sqlite"
    index_sha = publish_file(local, destination, config["max_index_bytes"])
    report = {
        "complete_index": complete,
        "complete_source_locators": complete,
        "complete_source": False,
        "full_cluster_complete": False,
        "embeddings_attached": False,
        "proof_type": "retained_provider_uuid",
        "source_sha256": config["source_sha256"],
        "selected_index_sha256": config["selected_index_sha256"],
        "plan_sha256": config["plan_sha256"],
        "binding": config["binding"],
        "uuid_binding_sha256": config["binding_sha256"],
        "index": destination,
        "index_bytes": local.stat().st_size,
        "index_sha256": index_sha,
        "source_catalog": f"{root}/sources.json",
        "summary": summary,
        "documents_without_selected_main_row": missing_main,
        "completed_provider_files": indexed,
        "partial_provider_files": unfinished,
        "new_locator_bytes": read_bytes,
        "stop_reason": reason,
        "duration_seconds": time.monotonic() - started,
    }
    publish_marker(report["source_catalog"], catalogue)
    publish_marker(f"{root}/_checkpoint.json", report)
    if complete:
        publish_marker(f"{root}/_complete.json", report)
    require(not audit_failed, "Native source coverage audit failed; incomplete index checkpoint preserved")
    return report


def build_index(config: dict) -> dict:
    """Resume a pinned SQLite checkpoint and index remaining projection files."""
    started = time.monotonic()
    root = config["output_root"].rstrip("/")
    require(root and config["work_seconds"] > 0, "Configure an index root and a positive work time")
    catalogue, manifest, files = _load_projections(config)
    expected = {file["matches"]: (file["matches_sha256"], file["matching_provider_rows"]) for file in files}
    require(len(expected) == len(files), "Provider projections repeat a locator payload path")
    with tempfile.TemporaryDirectory(prefix="hero-cc-code-index-") as temporary:
        local = Path(temporary) / "source-locators.sqlite"
        seed = _restore_seed(local, root, manifest, config)
        with closing(sqlite3.connect(local)) as db:
            indexed = {path: (digest, rows) for path, digest, rows in db.execute("SELECT path,digest,rows FROM chunks")}
            require(
                set(indexed) <= set(expected) and all(expected[path] == pin for path, pin in indexed.items()),
                "Existing SQLite index chunks differ from the current projections",
            )
            require(
                {path for (path,) in db.execute("SELECT path FROM native_progress")} <= set(expected),
                "Existing SQLite partial chunks include unknown projections",
            )
        read_bytes = 0
        reason = None
        for report in files:
            path = report["matches"]
            if path in indexed:
                continue
            if time.monotonic() - started >= config["work_seconds"]:
                reason = "work_time_limit"
                break
            fs, key = filesystem_for(path)
            size = fs.size(key)
            if read_bytes + size > config["max_locator_bytes"]:
                reason = "locator_read_limit"
                break
            try:
                append_native_source_locator_file(
                    str(local),
                    manifest,
                    report,
                    max_file_bytes=config["max_locator_file_bytes"],
                    transaction_rows=config["transaction_rows"],
                )
            except Exception:
                _checkpoint(
                    local, catalogue, manifest, config, seed, started, len(indexed), read_bytes, "file_indexing_failed"
                )
                raise
            indexed[path] = expected[path]
            read_bytes += size
            print(json.dumps({"completed_provider_files": len(indexed), "new_locator_bytes": read_bytes}), flush=True)
        return _checkpoint(local, catalogue, manifest, config, seed, started, len(indexed), read_bytes, reason)


def main() -> None:
    parser = config_parser(__doc__)
    parser.add_argument("--output-root", help="Override the index directory in the pinned config")
    parser.add_argument("--work-seconds", type=int, help="Override the per-attempt work time in the pinned config")
    args = parser.parse_args()
    config = load_config(args.config, args.config_sha256)
    if args.output_root is not None:
        config["output_root"] = args.output_root
    if args.work_seconds is not None:
        config["work_seconds"] = args.work_seconds
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    print(json.dumps(build_index(config)), flush=True)


if __name__ == "__main__":
    main()
