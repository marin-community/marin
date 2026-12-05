# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 2: archive (immutable raw mirror to object storage with inline SHA-256)."""

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import UUID

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    IntegrityError,
    PrerequisiteMissingError,
    RLSource,
    SourceStatus,
    StageName,
    StageReceipt,
    UpstreamPin,
    sha256_bytes,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

RAW_BUCKET_PREFIX = "s3://marin-us-east-02a/marin/rl-data/atlas/raw"
_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")


@dataclass(frozen=True)
class RemoteFile:
    relpath: str
    data: bytes
    expected_sha256: str | None = None
    expected_bytes: int | None = None


class UpstreamFetcher(Protocol):
    """Resolves an upstream ref to an immutable 40-char SHA and file payloads."""

    def resolve_and_list(self, upstream: UpstreamPin) -> tuple[str, list[RemoteFile]]: ...


class LocalDirectoryUpstreamFetcher:
    """Reads raw fixture files from a local directory for deterministic testing."""

    def __init__(self, root_by_repo: dict[str, Path], resolved_shas: dict[str, str] | None = None) -> None:
        self._roots = root_by_repo
        self._shas = resolved_shas or {}

    def resolve_and_list(self, upstream: UpstreamPin) -> tuple[str, list[RemoteFile]]:
        root = self._roots[upstream.repo]
        base = (root / upstream.subpath) if upstream.subpath else root
        if not base.exists():
            raise IntegrityError(f"Upstream path not found: {base}")

        files: list[RemoteFile] = []
        for path in sorted(p for p in base.rglob("*") if p.is_file()):
            relpath = path.relative_to(base).as_posix()
            data = path.read_bytes()
            files.append(
                RemoteFile(
                    relpath=relpath,
                    data=data,
                    expected_sha256=sha256_bytes(data),
                    expected_bytes=len(data),
                )
            )

        if _SHA40_RE.match(upstream.revision):
            resolved_rev = upstream.revision.lower()
        elif upstream.repo in self._shas:
            resolved_rev = self._shas[upstream.repo]
        else:
            # Deterministic 40-char SHA from repo + revision + file digests.
            combined = "".join(f"{f.relpath}:{f.expected_sha256}" for f in files).encode("utf-8")
            resolved_rev = sha256_bytes(combined)[:40]

        return resolved_rev, files


def _copy_one(remote: RemoteFile, raw_prefix: str, store: ObjectStore) -> dict[str, object]:
    actual_bytes = len(remote.data)
    actual_sha = sha256_bytes(remote.data)
    if remote.expected_bytes is not None and actual_bytes != remote.expected_bytes:
        raise IntegrityError(f"Size mismatch for {remote.relpath}: expected {remote.expected_bytes}, got {actual_bytes}")
    if remote.expected_sha256 is not None and actual_sha != remote.expected_sha256:
        raise IntegrityError(
            f"SHA-256 mismatch for {remote.relpath}: expected {remote.expected_sha256}, got {actual_sha}"
        )
    dest_uri = f"{raw_prefix}/{remote.relpath}"
    if not store.exists_with_sha256(dest_uri, actual_sha):
        store.write_bytes_immutable(dest_uri, remote.data, expected_sha256=actual_sha)
    return {
        "relpath": remote.relpath,
        "s3_uri": dest_uri,
        "bytes": actual_bytes,
        "sha256": actual_sha,
    }


def run_archive(
    *,
    db: AtlasDb,
    store: ObjectStore,
    fetcher: UpstreamFetcher,
    source: RLSource,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    max_workers: int = 8,
) -> StageReceipt:
    """Execute Stage 2 (archive) atomically for a single source."""
    lock = db.acquire_source_lock(
        source_id=source.source_id,
        stage=StageName.ARCHIVE,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=300,
    )
    try:
        with db.source_lock_heartbeat(lock, interval=60.0, ttl=300):
            if existing := db.get_valid_receipt(source.source_id, StageName.ARCHIVE):
                db.release_source_lock(lock)
                return existing

            lic = db.get_valid_receipt(source.source_id, StageName.LICENSE_CHECK)
            if lic is None or lic.output_ref.get("disposition") != "permit":
                raise PrerequisiteMissingError("valid permit license_check receipt required")

            try:
                resolved_rev, remote_files = fetcher.resolve_and_list(source.upstream)
                if not _SHA40_RE.match(resolved_rev):
                    raise IntegrityError(f"resolved_revision must be 40-char hex SHA, got {resolved_rev!r}")

                raw_prefix = f"{RAW_BUCKET_PREFIX}/{slug(source.source_id)}/{resolved_rev}"
                if max_workers <= 1 or len(remote_files) <= 1:
                    copied_entries = [_copy_one(f, raw_prefix, store) for f in remote_files]
                else:
                    with ThreadPoolExecutor(max_workers=min(max_workers, len(remote_files))) as pool:
                        copied_entries = list(pool.map(lambda f: _copy_one(f, raw_prefix, store), remote_files))

                copied_entries.sort(key=lambda e: str(e["relpath"]))
                total_bytes = sum(int(e["bytes"]) for e in copied_entries)
                manifest = {
                    "source_id": source.source_id,
                    "upstream_host": source.upstream.host.value,
                    "upstream_repo": source.upstream.repo,
                    "resolved_revision": resolved_rev,
                    "files": copied_entries,
                    "total_bytes": total_bytes,
                }
                manifest_uri, manifest_sha256 = store.write_json_immutable(
                    f"{raw_prefix}/manifest.json",
                    manifest,
                )
            except IntegrityError as exc:
                with db.transaction() as tx:
                    receipt = tx.insert_stage_receipt(
                        source_id=source.source_id,
                        stage=StageName.ARCHIVE,
                        stage_commit_sha=stage_commit_sha,
                        input_pin=source.upstream.to_dict(),
                        output_ref={
                            "disposition": "failed",
                            "error": str(exc),
                        },
                    )
                    tx.set_source_status(
                        source.source_id,
                        SourceStatus.EXCLUDED,
                        exclusion_reason="archive-integrity-failed",
                    )
                    tx.release_source_lock(lock)
                return receipt

            with db.transaction() as tx:
                receipt = tx.insert_stage_receipt(
                    source_id=source.source_id,
                    stage=StageName.ARCHIVE,
                    stage_commit_sha=stage_commit_sha,
                    input_pin={**source.upstream.to_dict(), "resolved_revision": resolved_rev},
                    output_ref={
                        "disposition": "pass",
                        "raw_prefix": raw_prefix,
                        "manifest_uri": manifest_uri,
                        "manifest_sha256": manifest_sha256,
                        "file_count": len(copied_entries),
                        "total_bytes": total_bytes,
                        "resolved_revision": resolved_rev,
                    },
                )
                tx.revoke_downstream_if_output_changed(
                    source_id=source.source_id,
                    by_stage=StageName.ARCHIVE,
                    stages=(
                        StageName.CONVERT,
                        StageName.DEDUP,
                        StageName.BUILD_ENV,
                        StageName.RUNTIME_CHECK,
                        StageName.QC_REVIEW,
                        StageName.DECONTAMINATE,
                        StageName.COMMIT_DB,
                    ),
                    output_key="resolved_revision",
                    new_value=resolved_rev,
                )
                tx.release_source_lock(lock)
            return receipt
    except Exception:
        db.release_source_lock(lock)
        raise
