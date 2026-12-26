# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 2: archive (immutable raw mirror to object storage with inline SHA-256)."""

import hashlib
import re
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import BinaryIO, Protocol
from uuid import UUID

from finestore.rl.status_taxonomy import ExclusionReason
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.post_training.atlas_v2.db import AtlasDb, commit_stage_exclusion
from experiments.post_training.atlas_v2.models import (
    DOWNSTREAM_CASCADE,
    IntegrityError,
    PrerequisiteMissingError,
    RLSource,
    StageName,
    StageReceipt,
    UpstreamHost,
    UpstreamPin,
    sha256_bytes,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore
from experiments.post_training.task_curation.harbor_packages import (
    stage_archive_packages,
    stage_repository_packages,
)

ARCHIVE_LEASE_TTL = 300
_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
LEGACY_LICENSE_VERDICT = "ALLOWED"
"""A migration-era license receipt records its admission as this verdict, not a disposition."""


@dataclass(frozen=True)
class RemoteFile:
    relpath: str
    open: Callable[[], AbstractContextManager[BinaryIO]]
    expected_sha256: str | None = None
    expected_bytes: int | None = None


class UpstreamFetcher(Protocol):
    """Resolve an upstream revision and its readable files."""

    def resolve_and_list(
        self, upstream: UpstreamPin, *, files: Sequence[str] | None = None
    ) -> tuple[str, list[RemoteFile]]: ...


class LocalDirectoryUpstreamFetcher:
    """Reads raw fixture files from a local directory for deterministic testing."""

    def __init__(self, root_by_repo: dict[str, Path], resolved_shas: dict[str, str] | None = None) -> None:
        self._roots = root_by_repo
        self._shas = resolved_shas or {}

    def resolve_and_list(
        self, upstream: UpstreamPin, *, files: Sequence[str] | None = None
    ) -> tuple[str, list[RemoteFile]]:
        del files
        root = self._roots[upstream.repo]
        base = (root / upstream.subpath) if upstream.subpath else root
        if not base.exists():
            raise IntegrityError(f"Upstream path not found: {base}")

        files: list[RemoteFile] = []
        for path in sorted(p for p in base.rglob("*") if p.is_file()):
            relpath = path.relative_to(base).as_posix()
            with path.open("rb") as reader:
                digest = hashlib.file_digest(reader, "sha256").hexdigest()
            files.append(
                RemoteFile(
                    relpath=relpath,
                    open=partial(path.open, "rb"),
                    expected_sha256=digest,
                    expected_bytes=path.stat().st_size,
                )
            )

        if _SHA40_RE.match(upstream.revision):
            resolved_rev = upstream.revision.lower()
        elif upstream.repo in self._shas:
            resolved_rev = self._shas[upstream.repo]
        else:
            combined = (
                f"{upstream.repo}@{upstream.revision}:" + "".join(f"{f.relpath}:{f.expected_sha256}" for f in files)
            ).encode("utf-8")
            resolved_rev = sha256_bytes(combined)[:40]

        return resolved_rev, files


def _copy_one(remote: RemoteFile, raw_prefix: str, store: ObjectStore) -> dict[str, object]:
    dest_uri = prefix_join(raw_prefix, remote.relpath)
    with remote.open() as reader:
        digest, size = store.write_stream_immutable(
            dest_uri, reader, expected_sha256=remote.expected_sha256, expected_bytes=remote.expected_bytes
        )
    return {
        "relpath": remote.relpath,
        "s3_uri": dest_uri,
        "bytes": size,
        "sha256": digest,
    }


def _copy_entries(
    remote_files: Sequence[RemoteFile], raw_prefix: str, store: ObjectStore, max_workers: int
) -> list[dict[str, object]]:
    if max_workers <= 1 or len(remote_files) <= 1:
        return [_copy_one(file, raw_prefix, store) for file in remote_files]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(remote_files))) as pool:
        return list(pool.map(lambda file: _copy_one(file, raw_prefix, store), remote_files))


def _harbor_package_root(source: RLSource) -> str | None:
    """The directory a Harbor package source keeps its task packages in, when stage 2 stages them itself."""
    root = source.converter.config.get("source_root")
    return None if root is None else str(root)


def _open_repository_archive(url: str) -> BinaryIO:
    """Open a repository's commit tarball for streaming."""
    return urllib.request.urlopen(url, timeout=120)


def _stage_harbor_packages(source: RLSource, root: str, directory: Path) -> str:
    """Stage one package archive per task of ``source`` and return the revision the package set is pinned by."""
    revision = source.upstream.revision.lower()
    if source.upstream.host is UpstreamHost.GITHUB:
        if not _SHA256_RE.match(revision):
            raise IntegrityError(
                f"a GitHub repository archive needs its SHA-256 digest, got {source.upstream.revision!r}"
            )
        declared_packages = source.converter.config.get("source_packages")
        try:
            with _open_repository_archive(source.upstream.repo) as archive:
                stage_archive_packages(
                    archive,
                    revision,
                    root,
                    StoragePath(str(directory)),
                    None if declared_packages is None else frozenset(str(p) for p in declared_packages),
                )
        except ValueError as exc:
            # A tarball whose bytes do not match the pin is a payload integrity failure, not a transient error.
            raise IntegrityError(str(exc)) from exc
        return revision
    if not _SHA40_RE.match(revision):
        raise IntegrityError(f"Harbor repository needs a full commit, got {source.upstream.revision!r}")
    stage_repository_packages(source.upstream.repo, revision, StoragePath(str(directory)), root=root)
    return revision


def _copy_harbor_packages(
    source: RLSource, root: str, raw_prefix: str, store: ObjectStore, max_workers: int
) -> tuple[str, list]:
    """Stage each task package under ``root`` as one archive, then mirror it like any other raw file."""
    with TemporaryDirectory(prefix="atlas-harbor-packages-") as directory:
        resolved_rev = _stage_harbor_packages(source, root, Path(directory))
        packages = sorted((Path(directory) / "tasks").glob("*.tar.gz"))
        if not packages:
            raise IntegrityError(
                f"{source.upstream.repo}@{source.upstream.revision} staged no task packages under {root!r}"
            )
        remote_files = [
            RemoteFile(
                relpath=f"tasks/{package.name}",
                open=partial(package.open, "rb"),
                expected_sha256=hashlib.file_digest(package.open("rb"), "sha256").hexdigest(),
                expected_bytes=package.stat().st_size,
            )
            for package in packages
        ]
        return resolved_rev, _copy_entries(remote_files, raw_prefix, store, max_workers)


def _license_permits(receipt: StageReceipt) -> bool:
    """Accept an inherited migration-era license receipt as the permit its ALLOWED verdict recorded."""
    if str(receipt.output_ref.get("disposition") or "") == "permit":
        return True
    return bool(receipt.output_ref.get("legacy_import")) and receipt.output_ref.get("verdict") == LEGACY_LICENSE_VERDICT


def run_archive(
    *,
    db: AtlasDb,
    store: ObjectStore,
    fetcher: UpstreamFetcher,
    source: RLSource,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    storage_root: str,
    max_workers: int = 8,
) -> StageReceipt:
    """Execute Stage 2 (archive) atomically for a single source."""
    with db.stage_lease(
        source_id=source.source_id,
        stage=StageName.ARCHIVE,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=ARCHIVE_LEASE_TTL,
    ) as lock:
        if existing := db.get_valid_receipt(source.source_id, StageName.ARCHIVE):
            return existing

        lic = db.get_valid_receipt(source.source_id, StageName.LICENSE_CHECK)
        if lic is None or not _license_permits(lic):
            raise PrerequisiteMissingError("valid permit license_check receipt required")

        try:
            declared_files = [str(f) for f in source.converter.config.get("files") or [] if str(f).strip()]
            harbor_root = _harbor_package_root(source)
            if harbor_root is not None:
                raw_prefix = str(
                    StoragePath.parse(storage_root) / "raw" / slug(source.source_id) / source.upstream.revision.lower()
                )
                resolved_rev, copied_entries = _copy_harbor_packages(source, harbor_root, raw_prefix, store, max_workers)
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
                    prefix_join(raw_prefix, "manifest.json"), manifest
                )
            else:
                resolved_rev, remote_files = fetcher.resolve_and_list(source.upstream, files=declared_files or None)
                if not _SHA40_RE.match(resolved_rev):
                    raise IntegrityError(f"resolved_revision must be 40-char hex SHA, got {resolved_rev!r}")

                seen: set[str] = set()
                for remote in remote_files:
                    name = PurePosixPath(remote.relpath)
                    if (
                        name.is_absolute()
                        or ".." in name.parts
                        or str(name) != remote.relpath
                        or str(name) in {".", "manifest.json"}
                        or remote.relpath in seen
                    ):
                        raise IntegrityError(f"Invalid or duplicate archive path {remote.relpath!r}")
                    seen.add(remote.relpath)

                raw_prefix = str(StoragePath.parse(storage_root) / "raw" / slug(source.source_id) / resolved_rev)
                copied_entries = _copy_entries(remote_files, raw_prefix, store, max_workers)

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
                manifest_name = (
                    f"manifest-{sha256_bytes(chr(10).join(sorted(declared_files)).encode())[:12]}.json"
                    if declared_files
                    else "manifest.json"
                )
                manifest_uri, manifest_sha256 = store.write_json_immutable(
                    prefix_join(raw_prefix, manifest_name),
                    manifest,
                )
        except IntegrityError as exc:
            return commit_stage_exclusion(
                db=db,
                lock=lock,
                source_id=source.source_id,
                stage=StageName.ARCHIVE,
                stage_commit_sha=stage_commit_sha,
                input_pin=source.upstream.to_dict(),
                output_ref={"error": str(exc)},
                exclusion_reason=ExclusionReason.ARCHIVE_INTEGRITY_FAILED,
            )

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
                stages=DOWNSTREAM_CASCADE[StageName.ARCHIVE],
                output_key="resolved_revision",
                new_value=resolved_rev,
            )
            tx.release_source_lock(lock)
        return receipt
