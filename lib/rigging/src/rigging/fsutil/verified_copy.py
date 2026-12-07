# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Inventory the source, copy each object into staging while recording verified
# progress, then promote staged objects and publish the completion manifest last.
"""Resumable, content-verified prefix copies across routed filesystems."""

import hashlib
import json
import logging
import math
import os
import re
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Protocol, cast

from botocore.exceptions import ClientError
from fsspec import AbstractFileSystem

from rigging.filesystem.atomic import atomic_rename
from rigging.filesystem.buckets import S3UploadPolicy, filesystem_for
from rigging.filesystem.transfer import (
    COPY_CHUNK_BYTES,
    TransferLocation,
    _backend,
    _join_path,
    _join_url,
    _relative_path,
    _same_location,
    _strictly_contains,
)

DEFAULT_VERIFIED_COPY_WORKERS = 4
S3_UPLOAD_PART_BYTES = 50 * 1024 * 1024
COMPLETION_MANIFEST = ".verified-copy-manifest.json"
STAGING_SUFFIX = ".verified-copy-staging"
MANIFEST_SCHEMA_VERSION = 1
SHA256_IDENTITY_PREFIX = "sha256="
ETAG_IDENTITY_PREFIX = "etag="
# An S3 ETag is the MD5 of the content for a single upload, and ``<md5 of the part MD5s>-<parts>``
# for a multipart upload. Any other shape is not derived from the content in a way we can repeat.
_SINGLE_PART_ETAG = re.compile(r"[0-9a-f]{32}")
_MULTIPART_ETAG = re.compile(r"[0-9a-f]{32}-[1-9][0-9]*")
# Under these the ETag is not an MD5 of the stored bytes.
_NON_MD5_ENCRYPTION = frozenset({"aws:kms", "aws:kms:dsse"})
# Replies to ``HeadObject`` with ``PartNumber`` that mean the store does not offer it. A HEAD error has no
# body, so botocore reports the HTTP status as the code. Every other error propagates. An expired token
# also answers 400, which this cannot tell apart; the read that follows fails with it and stops the copy.
_PART_NUMBER_UNSUPPORTED_CODES = frozenset(
    {"NotImplemented", "501", "InvalidArgument", "InvalidRequest", "400", "MethodNotAllowed", "405"}
)

logger = logging.getLogger(__name__)


class VerifiedCopyError(ValueError):
    """A verified prefix copy cannot safely continue."""


class SourceCheck(StrEnum):
    """Whether the bytes read were compared with the source's own record of its content."""

    MATCHED = "matched"
    UNCHECKED = "unchecked"


class SourceUncheckedReason(StrEnum):
    """Why the bytes read could not be compared with the source's ETag."""

    NO_ETAG = "no_etag"
    ETAG_NOT_MD5 = "etag_not_md5"
    ENCRYPTED = "encrypted"
    PART_SIZE_UNAVAILABLE = "part_size_unavailable"
    UNEVEN_PARTS = "uneven_parts"
    RECORDED_BEFORE_CHECK = "recorded_before_check"


@dataclass(frozen=True)
class SourceVerification:
    """The outcome of comparing the bytes read with the source's ETag.

    Attributes:
        reason: Why the comparison could not be made; None when it matched.
        part_size: For a matched multipart ETag, the size of every part but the last. With *parts* it
            lets the same ETag be recomputed later from any copy of the bytes, without the source.
        parts: For a matched multipart ETag, the number of parts.
    """

    check: SourceCheck
    reason: SourceUncheckedReason | None = None
    part_size: int | None = None
    parts: int | None = None


SOURCE_MATCHED = SourceVerification(SourceCheck.MATCHED)
SOURCE_RECORDED_BEFORE_CHECK = SourceVerification(SourceCheck.UNCHECKED, SourceUncheckedReason.RECORDED_BEFORE_CHECK)


@dataclass(frozen=True, order=True)
class VerifiedFile:
    path: str
    size: int
    sha256: str
    source_identity: str | None
    source_check: SourceCheck = SourceCheck.UNCHECKED
    source_unchecked_reason: SourceUncheckedReason | None = SourceUncheckedReason.RECORDED_BEFORE_CHECK


@dataclass(frozen=True)
class VerifiedCopyResult:
    manifest_url: str
    copied_files: int
    resumed_files: int
    total_files: int
    total_bytes: int
    source_unchecked_files: int


@dataclass(frozen=True)
class _SourceFile:
    path: str
    source_path: str
    size: int
    identity: str | None


@dataclass(frozen=True)
class _DestinationFile:
    size: int
    identity: str | None


@dataclass(frozen=True)
class VerifiedObject:
    """A copied object that passed verification.

    Attributes:
        sha256: SHA-256 of the bytes read from the source.
        destination_identity: ``etag=...`` when the destination reports an ETag, otherwise another
            provider checksum or version ID as ``<field>=...``, otherwise ``sha256=...`` of the
            copied bytes.
        source_verification: Whether the bytes read matched the source's ETag, or why that was not checked.
    """

    sha256: str
    destination_identity: str
    source_verification: SourceVerification


@dataclass(frozen=True)
class _SourceEtag:
    """How to recompute a source ETag from the bytes read, or why that cannot be done.

    Attributes:
        part_size: Size of every part but the last for a multipart ETag; None for a single upload.
        parts: Number of parts the ETag names; 1 for a single upload.
    """

    etag: str | None
    part_size: int | None = None
    parts: int = 1
    unchecked: SourceUncheckedReason | None = None


@dataclass(frozen=True)
class _CopiedFile:
    sha256: str
    size: int
    expected_etag: str | None
    # The source's ETag recomputed from the bytes read; None when it cannot be recomputed.
    read_etag: str | None


class _CopyDisposition(StrEnum):
    COPIED = "copied"
    RESUMED = "resumed"


@dataclass(frozen=True)
class _CopyOutcome:
    file: VerifiedFile
    disposition: _CopyDisposition


@dataclass(frozen=True)
class _ResumeMarker:
    source_path: str
    source_identity: str | None
    path: str
    size: int
    sha256: str
    staging_identity: str
    source_check: SourceCheck = SourceCheck.UNCHECKED
    source_unchecked_reason: SourceUncheckedReason | None = SourceUncheckedReason.RECORDED_BEFORE_CHECK

    @property
    def source_verification(self) -> SourceVerification:
        return SourceVerification(self.source_check, self.source_unchecked_reason)


@dataclass(frozen=True)
class _CompletionManifest:
    schema_version: int
    source: str
    destination: str
    total_files: int
    total_bytes: int
    files: list[VerifiedFile]


class _MultipartEtag:
    """Hash a byte stream using the documented S3/R2 multipart ETag rules.

    This deliberately implements the small streaming calculation locally: none
    of our S3 dependencies exposes it, and adding a dependency solely for this
    calculation would not improve correctness. The algorithm is specified at
    https://developers.cloudflare.com/r2/objects/upload-objects/#etags.
    """

    def __init__(self, part_size: int):
        self.part_size = part_size
        self.part_hashes: list[bytes] = []
        self.current_hash = hashlib.md5(usedforsecurity=False)
        self.current_size = 0

    def update(self, data: bytes) -> None:
        offset = 0
        while offset < len(data):
            length = min(self.part_size - self.current_size, len(data) - offset)
            self.current_hash.update(data[offset : offset + length])
            self.current_size += length
            offset += length
            if self.current_size == self.part_size:
                self.part_hashes.append(self.current_hash.digest())
                self.current_hash = hashlib.md5(usedforsecurity=False)
                self.current_size = 0

    def etag(self, total_size: int) -> str:
        if total_size < self.part_size:
            return self.current_hash.hexdigest()
        return self.multipart_etag()

    def multipart_etag(self) -> str:
        """The ETag of a multipart upload of the bytes so far, even when they fit in one part."""
        part_hashes = [*self.part_hashes]
        if self.current_size or not part_hashes:
            part_hashes.append(self.current_hash.digest())
        digest = hashlib.md5(b"".join(part_hashes), usedforsecurity=False).hexdigest()
        return f"{digest}-{len(part_hashes)}"


def verified_copy_prefix(
    source_url: str,
    destination_url: str,
    *,
    status_url: str | None = None,
    workers: int = DEFAULT_VERIFIED_COPY_WORKERS,
) -> VerifiedCopyResult:
    """Copy and verify a prefix before publishing its completion manifest.

    Verified per-object records allow retries to reuse destination objects when
    their source and destination identities still match.
    """
    if workers < 1:
        raise VerifiedCopyError("workers must be at least 1")

    source = _resolved_location(source_url, S3UploadPolicy.STANDARD)
    destination = _resolved_location(destination_url, S3UploadPolicy.FIXED_PARTS)
    status = (
        _resolved_location(status_url, S3UploadPolicy.FIXED_PARTS)
        if status_url is not None
        else _sibling_location(destination, ".verified-copy-status")
    )
    staging = _sibling_location(destination, STAGING_SUFFIX)
    _validate_disjoint_locations(source, destination, status, staging)

    source_url, source_fs, source_root = source.url, source.filesystem, source.path
    destination_url, destination_fs, destination_root = destination.url, destination.filesystem, destination.path
    staging_root = staging.path
    status_fs, status_root = status.filesystem, status.path
    sources = _source_files(source_fs, source_root)
    if not sources:
        raise VerifiedCopyError(f"source prefix contains no files: {source_url}")
    if any(source.path == COMPLETION_MANIFEST for source in sources):
        raise VerifiedCopyError(f"source prefix reserves {COMPLETION_MANIFEST!r}")

    manifest_path = _join_path(destination_root, COMPLETION_MANIFEST)
    manifest_url = _join_url(destination_url, COMPLETION_MANIFEST)
    if destination_fs.exists(manifest_path):
        manifest = _completion_manifest(_read_json(destination_fs, manifest_path), source_url, destination_url)
        verified = manifest.files
        _validate_completed_source(source_fs, sources, verified)
        return _result(manifest_url, verified, copied_files=0, resumed_files=len(verified))

    destination_files = _destination_files(destination_fs, destination_root)
    staging_files = _destination_files(destination_fs, staging_root)
    expected_paths = {source.path for source in sources}
    extras = sorted(destination_files.keys() - expected_paths)
    if extras:
        sample = ", ".join(extras[:3])
        raise VerifiedCopyError(f"destination contains {len(extras)} unexpected file(s): {sample}")
    staging_extras = sorted(staging_files.keys() - expected_paths)
    if staging_extras:
        sample = ", ".join(staging_extras[:3])
        raise VerifiedCopyError(f"staging prefix contains {len(staging_extras)} unexpected file(s): {sample}")

    copied_files = 0
    resumed_files = 0
    verified_files: list[VerifiedFile] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _copy_or_resume,
                source,
                source_fs=source_fs,
                destination_fs=destination_fs,
                staging_root=staging_root,
                destination_root=destination_root,
                status_fs=status_fs,
                status_root=status_root,
                staged=staging_files.get(source.path),
                published=destination_files.get(source.path),
            ): source.path
            for source in sources
        }
        for future in as_completed(futures):
            outcome = future.result()
            verified_files.append(outcome.file)
            copied_files += int(outcome.disposition is _CopyDisposition.COPIED)
            resumed_files += int(outcome.disposition is _CopyDisposition.RESUMED)

    verified_files.sort()
    manifest = _CompletionManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        source=source_url,
        destination=destination_url,
        total_files=len(verified_files),
        total_bytes=sum(file.size for file in verified_files),
        files=verified_files,
    )
    staging_files = _destination_files(destination_fs, staging_root)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _promote,
                file,
                filesystem=destination_fs,
                staging_root=staging_root,
                destination_root=destination_root,
                status_fs=status_fs,
                status_root=status_root,
                staged=staging_files.get(file.path),
                published=destination_files.get(file.path),
            ): file.path
            for file in verified_files
        }
        for future in as_completed(futures):
            future.result()
    if destination_fs.exists(staging_root):
        destination_fs.rm(staging_root, recursive=True)
    _write_json_atomic(destination_fs, manifest_path, asdict(manifest))
    return _result(manifest_url, verified_files, copied_files=copied_files, resumed_files=resumed_files)


def _source_files(filesystem: AbstractFileSystem, root: str) -> list[_SourceFile]:
    if not filesystem.exists(root) or not filesystem.isdir(root):
        raise VerifiedCopyError(f"source is not a directory: {root}")
    files = []
    for path, info in _find_files(filesystem, root).items():
        relative = _relative_path(path, root)
        files.append(_SourceFile(relative, path, int(info.get("size") or 0), source_identity(info)))
    files.sort(key=lambda file: file.path)
    return files


def _destination_files(filesystem: AbstractFileSystem, root: str) -> dict[str, _DestinationFile]:
    if not filesystem.exists(root):
        return {}
    if not filesystem.isdir(root):
        raise VerifiedCopyError(f"destination is not a directory: {root}")
    return {
        _relative_path(path, root): _DestinationFile(
            size=int(info.get("size") or 0),
            identity=destination_identity(info),
        )
        for path, info in _find_files(filesystem, root).items()
        if _relative_path(path, root) != COMPLETION_MANIFEST
    }


def _find_files(filesystem: AbstractFileSystem, root: str) -> dict[str, dict[str, Any]]:
    found = cast(dict[str, dict[str, Any]] | list[str], filesystem.find(root, detail=True))
    if not isinstance(found, dict):
        return {path: filesystem.info(path) for path in found if not filesystem.isdir(path)}
    return {path: info for path, info in found.items() if info.get("type") != "directory"}


def _copy_or_resume(
    source: _SourceFile,
    *,
    source_fs: AbstractFileSystem,
    destination_fs: AbstractFileSystem,
    staging_root: str,
    destination_root: str,
    status_fs: AbstractFileSystem,
    status_root: str,
    staged: _DestinationFile | None,
    published: _DestinationFile | None,
) -> _CopyOutcome:
    staging_path = _join_path(staging_root, source.path)
    destination_path = _join_path(destination_root, source.path)
    marker_path = _join_path(status_root, f"{hashlib.sha256(source.path.encode()).hexdigest()}.json")
    marker = _resume_marker(status_fs, marker_path)
    if source.identity is not None and marker is not None:
        expected = _verified_file(source, marker.sha256, marker.source_verification)
        if (
            marker.source_path == source.source_path
            and marker.source_identity == source.identity
            and marker.path == source.path
            and marker.size == source.size
        ):
            candidates = ((staging_path, staged), (destination_path, published))
            if any(
                file is not None
                and file.size == source.size
                and _destination_matches_marker(destination_fs, path, file, marker)
                for path, file in candidates
            ):
                return _CopyOutcome(expected, _CopyDisposition.RESUMED)

    copied = copy_verified_object(
        source_fs,
        source.source_path,
        destination_fs,
        staging_path,
        expected_size=source.size,
        expected_identity=source.identity,
    )
    staging_identity = copied.destination_identity
    verified = _verified_file(source, copied.sha256, copied.source_verification)
    _write_json_atomic(
        status_fs,
        marker_path,
        asdict(
            _ResumeMarker(
                source.source_path,
                source.identity,
                source.path,
                source.size,
                copied.sha256,
                staging_identity,
                copied.source_verification.check,
                copied.source_verification.reason,
            )
        ),
    )
    return _CopyOutcome(verified, _CopyDisposition.COPIED)


def _promote(
    verified: VerifiedFile,
    *,
    filesystem: AbstractFileSystem,
    staging_root: str,
    destination_root: str,
    status_fs: AbstractFileSystem,
    status_root: str,
    staged: _DestinationFile | None,
    published: _DestinationFile | None,
) -> None:
    """Promote a verified staged object after rechecking its resume marker."""
    staging_path = _join_path(staging_root, verified.path)
    destination_path = _join_path(destination_root, verified.path)
    marker_path = _join_path(status_root, f"{hashlib.sha256(verified.path.encode()).hexdigest()}.json")
    marker = _resume_marker(status_fs, marker_path)
    if marker is None or (
        marker.path != verified.path
        or marker.size != verified.size
        or marker.sha256 != verified.sha256
        or marker.source_identity != verified.source_identity
    ):
        raise VerifiedCopyError(f"verified staging record is missing or stale: {verified.path}")

    if (
        published is not None
        and published.size == verified.size
        and _destination_matches_marker(filesystem, destination_path, published, marker)
    ):
        if filesystem.exists(staging_path):
            filesystem.rm(staging_path)
        return
    if (
        staged is None
        or staged.size != verified.size
        or not _destination_matches_marker(filesystem, staging_path, staged, marker)
    ):
        raise VerifiedCopyError(f"verified staged object is missing or stale: {verified.path}")

    parent, separator, _ = destination_path.rpartition("/")
    if separator:
        filesystem.makedirs(parent, exist_ok=True)
    # CoreWeave rejects UploadPartCopy for a one-part MPU containing a small file.
    # The destination content check below still verifies an ordinary copy.
    copy_options = {"preserve_etag": True} if _is_s3(filesystem) and verified.size >= S3_UPLOAD_PART_BYTES else {}
    filesystem.cp_file(staging_path, destination_path, **copy_options)
    filesystem.invalidate_cache(destination_path)
    promoted = _DestinationFile(
        size=int((info := filesystem.info(destination_path)).get("size") or 0),
        identity=destination_identity(info),
    )
    if promoted.size != verified.size or not _destination_matches_marker(filesystem, destination_path, promoted, marker):
        filesystem.rm(destination_path)
        raise VerifiedCopyError(f"promoted object does not match verified staging object: {verified.path}")
    filesystem.rm(staging_path)


def copy_verified_object(
    source_fs: AbstractFileSystem,
    source_path: str,
    destination_fs: AbstractFileSystem,
    destination_path: str,
    *,
    expected_size: int,
    expected_identity: str | None,
) -> VerifiedObject:
    """Stream one object, check that the source did not change, and verify the destination.

    S3 destinations publish only after the whole upload succeeds. A destination filesystem built
    with ``S3UploadPolicy.FIXED_PARTS`` is checked by its multipart ETag; any other destination
    object, and any object smaller than one part, is read back and hashed. A destination that
    fails a check is removed.

    The bytes read are compared with the source's ETag when *expected_identity* is an S3 ETag
    that is an MD5 of the content: a single upload, or a multipart upload whose part size the
    store reports. A mismatch raises. Any other source is copied and reported as unchecked in
    the result, with the reason.

    Args:
        expected_size: Source size recorded before the copy.
        expected_identity: Source identity from :func:`source_identity`, recorded before the copy.

    Raises:
        VerifiedCopyError: If the source changed during the copy or the destination does not match.
    """
    source_etag = _source_etag(source_fs, source_path, expected_size=expected_size, expected_identity=expected_identity)
    copied = _copy_with_hash(source_fs, source_path, destination_fs, destination_path, source_etag)
    if copied.size != expected_size:
        destination_fs.rm(destination_path)
        raise VerifiedCopyError(f"source size changed while copying {source_path}")
    source_fs.invalidate_cache(source_path)
    current_info = source_fs.info(source_path)
    current_identity = source_identity(current_info, matching=expected_identity)
    if int(current_info.get("size") or 0) != expected_size or current_identity != expected_identity:
        destination_fs.rm(destination_path)
        raise VerifiedCopyError(f"source identity changed while copying {source_path}")
    try:
        source = _source_verification(source_fs, source_path, source_etag, copied, expected_size=expected_size)
    except VerifiedCopyError:
        destination_fs.rm(destination_path)
        raise
    try:
        identity = _verify_destination(
            destination_fs,
            destination_path,
            expected_size=expected_size,
            expected_sha256=copied.sha256,
            expected_etag=copied.expected_etag,
        )
    except VerifiedCopyError:
        destination_fs.rm(destination_path)
        raise
    return VerifiedObject(copied.sha256, identity, source)


class EtagForm(StrEnum):
    """What an S3 ETag says about how its object was uploaded."""

    SINGLE = "single"
    MULTIPART = "multipart"
    OTHER = "other"


def _identity_etag(identity: str | None) -> str | None:
    """The unquoted ETag that a :func:`source_identity` string names, or None when it names something else."""
    key, _, value = (identity or "").partition("=")
    if f"{key.lower()}=" != ETAG_IDENTITY_PREFIX:
        return None
    return value.strip('"')


def etag_form(identity: str | None) -> EtagForm:
    """Classify a :func:`source_identity` string by the shape of its ETag; anything else is OTHER."""
    etag = _identity_etag(identity)
    if etag is None:
        return EtagForm.OTHER
    if _SINGLE_PART_ETAG.fullmatch(etag):
        return EtagForm.SINGLE
    if _MULTIPART_ETAG.fullmatch(etag):
        return EtagForm.MULTIPART
    return EtagForm.OTHER


def _source_etag(
    source_fs: AbstractFileSystem, source_path: str, *, expected_size: int, expected_identity: str | None
) -> _SourceEtag:
    """Decide how the bytes read from *source_path* can be compared with its ETag."""
    etag = _identity_etag(expected_identity)
    if not _is_s3(source_fs) or etag is None:
        return _SourceEtag(None, unchecked=SourceUncheckedReason.NO_ETAG)
    form = etag_form(expected_identity)
    if form is EtagForm.SINGLE:
        return _SourceEtag(etag)
    if form is EtagForm.OTHER:
        return _SourceEtag(etag, unchecked=SourceUncheckedReason.ETAG_NOT_MD5)
    parts = int(etag.rpartition("-")[2])
    try:
        first_part = _head_part(source_fs, source_path, 1)
    except OSError as error:
        if _s3_error_code(error) not in _PART_NUMBER_UNSUPPORTED_CODES:
            raise
        return _SourceEtag(etag, unchecked=SourceUncheckedReason.PART_SIZE_UNAVAILABLE)
    if _is_encrypted_without_md5(first_part):
        return _SourceEtag(etag, unchecked=SourceUncheckedReason.ENCRYPTED)
    part_size = int(first_part.get("ContentLength") or 0)
    if first_part.get("PartsCount") != parts or part_size <= 0:
        # A store that ignores PartNumber answers for the whole object and names no part count.
        return _SourceEtag(etag, unchecked=SourceUncheckedReason.PART_SIZE_UNAVAILABLE)
    if math.ceil(expected_size / part_size) != parts:
        return _SourceEtag(etag, unchecked=SourceUncheckedReason.UNEVEN_PARTS)
    return _SourceEtag(etag, part_size=part_size, parts=parts)


def _source_verification(
    source_fs: AbstractFileSystem,
    source_path: str,
    source_etag: _SourceEtag,
    copied: _CopiedFile,
    *,
    expected_size: int,
) -> SourceVerification:
    """Compare the ETag recomputed from the bytes read with the source's, failing only a proven mismatch."""
    if source_etag.unchecked is not None:
        return SourceVerification(SourceCheck.UNCHECKED, source_etag.unchecked)
    if copied.read_etag == source_etag.etag:
        if source_etag.part_size is None:
            return SOURCE_MATCHED
        return SourceVerification(SourceCheck.MATCHED, part_size=source_etag.part_size, parts=source_etag.parts)
    if source_etag.part_size is None:
        # A single upload's ETag is not an MD5 under some encryption; only the object's HEAD says so.
        if _is_encrypted_without_md5(_head_part(source_fs, source_path, None)):
            return SourceVerification(SourceCheck.UNCHECKED, SourceUncheckedReason.ENCRYPTED)
    else:
        # The first part's size does not prove that every part has it. Fail only when the last part
        # is exactly what even parts leave over.
        last_part = _head_part(source_fs, source_path, source_etag.parts)
        even_remainder = expected_size - (source_etag.parts - 1) * source_etag.part_size
        if int(last_part.get("ContentLength") or 0) != even_remainder:
            return SourceVerification(SourceCheck.UNCHECKED, SourceUncheckedReason.UNEVEN_PARTS)
    raise VerifiedCopyError(
        f"bytes read from {source_path} do not match its ETag: "
        f"read {copied.read_etag}, source reports {source_etag.etag}"
    )


class _S3Api(Protocol):
    """The S3 API passthrough that s3fs filesystems offer."""

    def call_s3(self, method: str, **kwargs: Any) -> dict[str, Any]: ...


def _head_part(source_fs: AbstractFileSystem, source_path: str, part_number: int | None) -> dict[str, Any]:
    """``HeadObject`` for one part of an S3 object, or for the whole object when *part_number* is None."""
    bucket, _, key = source_path.partition("/")
    part = {} if part_number is None else {"PartNumber": part_number}
    return cast(_S3Api, source_fs).call_s3("head_object", Bucket=bucket, Key=key, **part)


def _is_encrypted_without_md5(head: dict[str, Any]) -> bool:
    return head.get("ServerSideEncryption") in _NON_MD5_ENCRYPTION or bool(head.get("SSECustomerAlgorithm"))


def _s3_error_code(error: BaseException) -> str | None:
    """The S3 error code of *error*, which s3fs keeps on the botocore error it wraps."""
    cause = error.__cause__
    if not isinstance(cause, ClientError):
        return None
    return cause.response.get("Error", {}).get("Code")


class _ReadEtag:
    """The source's ETag recomputed from the bytes fed to it, or None when *source_etag* cannot be recomputed.

    The caller keeps feeding *destination_parts* itself; a source with the same part size reads its
    result from there.
    """

    def __init__(self, source_etag: _SourceEtag, destination_parts: _MultipartEtag | None):
        checked = source_etag.unchecked is None
        self._md5 = hashlib.md5(usedforsecurity=False) if checked and source_etag.part_size is None else None
        self._parts: _MultipartEtag | None = None
        self._shares_destination = False
        if checked and source_etag.part_size is not None:
            self._shares_destination = (
                destination_parts is not None and destination_parts.part_size == source_etag.part_size
            )
            self._parts = destination_parts if self._shares_destination else _MultipartEtag(source_etag.part_size)

    def update(self, data: bytes) -> None:
        if self._md5 is not None:
            self._md5.update(data)
        if self._parts is not None and not self._shares_destination:
            self._parts.update(data)

    def etag(self) -> str | None:
        if self._md5 is not None:
            return self._md5.hexdigest()
        if self._parts is not None:
            return self._parts.multipart_etag()
        return None


def _copy_with_hash(
    source_fs: AbstractFileSystem,
    source_path: str,
    destination_fs: AbstractFileSystem,
    destination_path: str,
    source_etag: _SourceEtag,
) -> _CopiedFile:
    parent, separator, _ = destination_path.rpartition("/")
    if separator:
        destination_fs.makedirs(parent, exist_ok=True)
    digest = hashlib.sha256()
    multipart_etag = _MultipartEtag(S3_UPLOAD_PART_BYTES) if _has_fixed_s3_uploads(destination_fs) else None
    read_etag = _ReadEtag(source_etag, multipart_etag)
    copied_size = 0
    is_s3 = _is_s3(destination_fs)
    destination_options: dict[str, int | bool] = {"autocommit": False} if is_s3 else {}
    if multipart_etag is not None:
        destination_options["block_size"] = S3_UPLOAD_PART_BYTES
    with source_fs.open(source_path, "rb") as source:
        destination = destination_fs.open(destination_path, "wb", **destination_options)
        try:
            while chunk := source.read(COPY_CHUNK_BYTES):
                digest.update(chunk)
                if multipart_etag is not None:
                    multipart_etag.update(chunk)
                read_etag.update(chunk)
                destination.write(chunk)
                copied_size += len(chunk)
            destination.close()
            if is_s3:
                destination.commit()
        except BaseException:
            if is_s3:
                # Closing an uncommitted s3fs writer flushes parts but cannot publish them.
                try:
                    destination.close()
                finally:
                    destination.discard()
            else:
                destination.close()
                if destination_fs.exists(destination_path):
                    destination_fs.rm(destination_path)
            raise
    # Uncommitted small S3 writes use a one-part MPU; verify those by content.
    expected_etag = (
        multipart_etag.etag(copied_size) if multipart_etag is not None and copied_size >= S3_UPLOAD_PART_BYTES else None
    )
    return _CopiedFile(digest.hexdigest(), copied_size, expected_etag, read_etag.etag())


def _verify_destination(
    filesystem: AbstractFileSystem,
    path: str,
    *,
    expected_size: int,
    expected_sha256: str,
    expected_etag: str | None,
) -> str:
    filesystem.invalidate_cache(path)
    info = filesystem.info(path)
    if int(info.get("size") or 0) != expected_size:
        raise VerifiedCopyError(f"destination size mismatch for {path}")
    if expected_etag is None:
        if _sha256(filesystem, path) != expected_sha256:
            raise VerifiedCopyError(f"destination hash mismatch for {path}")
        return destination_identity(info) or f"{SHA256_IDENTITY_PREFIX}{expected_sha256}"

    actual_etag = object_etag(info)
    if actual_etag != expected_etag:
        raise VerifiedCopyError(f"destination ETag mismatch for {path}")
    return f"{ETAG_IDENTITY_PREFIX}{actual_etag}"


def _destination_matches_marker(
    filesystem: AbstractFileSystem,
    path: str,
    destination: _DestinationFile,
    marker: _ResumeMarker,
) -> bool:
    if marker.staging_identity.startswith(SHA256_IDENTITY_PREFIX):
        return _sha256(filesystem, path) == marker.staging_identity.removeprefix(SHA256_IDENTITY_PREFIX)
    if destination.identity == marker.staging_identity:
        return True
    if marker.staging_identity.startswith(ETAG_IDENTITY_PREFIX) and marker.staging_identity.rpartition("-")[2].isdigit():
        # UploadPartCopy can change a multipart ETag without changing the bytes.
        return _sha256(filesystem, path) == marker.sha256
    return False


def _sha256(filesystem: AbstractFileSystem, path: str) -> str:
    digest = hashlib.sha256()
    with filesystem.open(path, "rb") as file:
        while chunk := file.read(COPY_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _resume_marker(filesystem: AbstractFileSystem, path: str) -> _ResumeMarker | None:
    if not filesystem.exists(path):
        return None
    try:
        data = _read_json(filesystem, path)
        source = recorded_source_verification(data.get("source_check"), data.get("source_unchecked_reason"))
        return _ResumeMarker(
            source_path=str(data["source_path"]),
            source_identity=str(data["source_identity"]) if data.get("source_identity") is not None else None,
            path=str(data["path"]),
            size=int(data["size"]),
            sha256=str(data["sha256"]),
            staging_identity=str(data["staging_identity"]),
            source_check=source.check,
            source_unchecked_reason=source.reason,
        )
    except (KeyError, TypeError, ValueError, VerifiedCopyError) as error:
        logger.warning("Ignoring invalid verified-copy resume marker %s: %s", path, error)
        return None


def _resolved_location(url: str, upload_policy: S3UploadPolicy) -> TransferLocation:
    filesystem, path = filesystem_for(url, s3_upload_policy=upload_policy)
    location = TransferLocation.from_path(url, filesystem, path)
    if _backend(location) == "file":
        path = os.path.realpath(os.path.abspath(path))
        location = TransferLocation.from_path(path, filesystem, path)
    return location


def _sibling_location(location: TransferLocation, suffix: str) -> TransferLocation:
    if _backend(location) != "file" and "/" not in location.path.rstrip("/"):
        raise VerifiedCopyError("destination must name a prefix inside an object-store bucket")
    return TransferLocation(
        f"{location.url.rstrip('/')}{suffix}",
        location.filesystem,
        f"{location.path.rstrip('/')}{suffix}",
    )


def _validate_disjoint_locations(
    source: TransferLocation,
    destination: TransferLocation,
    status: TransferLocation,
    staging: TransferLocation,
) -> None:
    locations = (("source", source), ("destination", destination), ("status", status), ("staging", staging))
    for index, (left_name, left) in enumerate(locations):
        for right_name, right in locations[index + 1 :]:
            if _same_location(left, right) or _strictly_contains(left, right) or _strictly_contains(right, left):
                raise VerifiedCopyError(f"{left_name} and {right_name} prefixes overlap")


def _write_json_atomic(filesystem: AbstractFileSystem, path: str, value: dict[str, Any]) -> None:
    parent, separator, _ = path.rpartition("/")
    if separator:
        filesystem.makedirs(parent, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    with atomic_rename(path, filesystem=filesystem) as temporary_path:
        with filesystem.open(temporary_path, "wb") as file:
            file.write(payload)


def _read_json(filesystem: AbstractFileSystem, path: str) -> dict[str, Any]:
    try:
        with filesystem.open(path, "rb") as file:
            value = json.load(file)
    except json.JSONDecodeError as error:
        raise VerifiedCopyError(f"invalid JSON at {path}") from error
    if not isinstance(value, dict):
        raise VerifiedCopyError(f"expected JSON object at {path}")
    return value


def _completion_manifest(data: dict[str, Any], source_url: str, destination_url: str) -> _CompletionManifest:
    try:
        files = [
            VerifiedFile(
                path=str(item["path"]),
                size=int(item["size"]),
                sha256=str(item["sha256"]),
                source_identity=str(item["source_identity"]) if item.get("source_identity") is not None else None,
                source_check=(
                    recorded := recorded_source_verification(
                        item.get("source_check"), item.get("source_unchecked_reason")
                    )
                ).check,
                source_unchecked_reason=recorded.reason,
            )
            for item in data["files"]
        ]
        manifest = _CompletionManifest(
            schema_version=int(data["schema_version"]),
            source=str(data["source"]),
            destination=str(data["destination"]),
            total_files=int(data["total_files"]),
            total_bytes=int(data["total_bytes"]),
            files=files,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise VerifiedCopyError("completion manifest has invalid file records") from error
    files.sort()
    if manifest.schema_version != MANIFEST_SCHEMA_VERSION:
        raise VerifiedCopyError("completion manifest has an unsupported schema")
    if manifest.source != source_url or manifest.destination != destination_url:
        raise VerifiedCopyError("completion manifest belongs to a different transfer")
    if manifest.total_files != len(files) or manifest.total_bytes != sum(file.size for file in files):
        raise VerifiedCopyError("completion manifest totals do not match its file records")
    return manifest


def _verified_file(source: _SourceFile, sha256: str, verification: SourceVerification) -> VerifiedFile:
    return VerifiedFile(source.path, source.size, sha256, source.identity, verification.check, verification.reason)


def source_check_summary(checked_files: int, unchecked_files: int) -> str:
    """The line a copy prints to say how many files it compared with the source's ETag."""
    return f"checked against the source ETag: {checked_files} files, not checked: {unchecked_files}"


def recorded_source_verification(check: str | None, reason: str | None) -> SourceVerification:
    """Read a stored source check; a record written before the check existed counts as unchecked."""
    if check is None:
        return SOURCE_RECORDED_BEFORE_CHECK
    return SourceVerification(SourceCheck(check), SourceUncheckedReason(reason) if reason is not None else None)


def _validate_completed_source(
    source_fs: AbstractFileSystem, sources: list[_SourceFile], verified: list[VerifiedFile]
) -> None:
    current_inventory = [(file.path, file.size) for file in sources]
    completed_inventory = [(file.path, file.size) for file in verified]
    if current_inventory != completed_inventory:
        raise VerifiedCopyError("source path or size changed after destination completion")
    for source, completed in zip(sources, verified, strict=True):
        if source.identity is not None:
            if source.identity != completed.source_identity:
                raise VerifiedCopyError(f"source identity changed after destination completion: {source.path}")
            continue
        if _sha256(source_fs, source.source_path) != completed.sha256:
            raise VerifiedCopyError(f"source content changed after destination completion: {source.path}")


def source_identity(info: dict[str, Any], *, matching: str | None = None) -> str | None:
    """A ``key=value`` string naming this version of an object, from the first metadata key it has.

    With *matching*, read only the key that *matching* names, so a later read compares like with like.
    """
    keys: tuple[str, ...] = (
        "generation",
        "version_id",
        "VersionId",
        "md5Hash",
        "crc32c",
        "checksum",
        "ChecksumSHA256",
        "etag",
        "ETag",
        "updated",
        "mtime",
        "LastModified",
    )
    if matching is not None:
        keys = (matching.partition("=")[0],)
    for key in keys:
        value = info.get(key)
        if key in ("version_id", "VersionId") and value in ("", "null"):
            continue
        if value is not None:
            return f"{key}={value!s}"
    return None


def destination_identity(info: Mapping[str, Any]) -> str | None:
    """The identity a copy records for a destination object, from its listing or ``info`` metadata."""
    # Prefer the content-derived digests a store-side copy such as a GCS rewrite
    # preserves across its generation change; S3 listings carry neither, so S3
    # keeps its ETag identity. Version ids are not content identities and S3
    # HEAD can report a constant "null", so they stay behind the ETag.
    for key in ("md5Hash", "crc32c"):
        value = info.get(key)
        if value is not None:
            return f"{key}={value!s}"
    etag = object_etag(info)
    if etag is not None:
        return f"{ETAG_IDENTITY_PREFIX}{etag}"
    for key in ("ChecksumSHA256", "checksum", "version_id", "VersionId"):
        value = info.get(key)
        if value is not None:
            return f"{key}={value!s}"
    return None


def object_etag(info: Mapping[str, Any]) -> str | None:
    """The object's ETag from listing or ``info`` metadata, without quotes."""
    value = info.get("etag") or info.get("ETag")
    if value is None:
        return None
    return str(value).strip('"')


def _has_fixed_s3_uploads(filesystem: AbstractFileSystem) -> bool:
    return _is_s3(filesystem) and bool(getattr(filesystem, "fixed_upload_size", False))


def _is_s3(filesystem: AbstractFileSystem) -> bool:
    protocol = filesystem.protocol
    if isinstance(protocol, str):
        return protocol == "s3"
    return "s3" in protocol


def _result(
    manifest_url: str,
    files: list[VerifiedFile],
    *,
    copied_files: int,
    resumed_files: int,
) -> VerifiedCopyResult:
    return VerifiedCopyResult(
        manifest_url=manifest_url,
        copied_files=copied_files,
        resumed_files=resumed_files,
        total_files=len(files),
        total_bytes=sum(file.size for file in files),
        source_unchecked_files=sum(file.source_check is SourceCheck.UNCHECKED for file in files),
    )
