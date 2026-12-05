#!/usr/bin/env -S uv run
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Copy and verify every object below a CoreWeave prefix to another prefix, as an Iris job.

The destination is a CoreWeave prefix or a Hugging Face bucket prefix
(``hf://buckets/<owner>/<bucket>/<prefix>``).

The operator's machine submits a coordinator job through the ``marin`` federation hub,
which hands it off to the CoreWeave peer cluster in the source's region, or in the
destination's with ``--run-near destination``. The script streams the job's logs.

The coordinator lists the source and packs its files, in key order, into shards of about
``TARGET_SHARD_BYTES``, and splits any shard with more than ``MAX_SHARD_FILES`` files. A
shard's ID hashes each file's key, size, and source ETag. Zephyr
workers copy each shard with ``rigging.fsutil.verified_copy``: an upload in fixed parts
publishes only when complete, and its size and ETag are checked against the streamed
bytes; smaller objects are read back and hashed. Each source ETag is checked again after
its copy. These checks prove that a destination object holds the bytes the worker read. The
bytes read are also compared with the source ETag when it is an MD5 of the content: a single
upload, or a multipart upload whose part size the store reports. A mismatch fails the file.
Every other file is copied and recorded as not checked against the source, with the reason;
the completion record and the last line of output count them. A worker writes the
shard's record under ``<destination>.copy-status/shards/``
only after every file in the shard passes.

Resume is per shard and all-or-nothing. A shard counts as copied when its record exists
and every destination object still has the recorded size and ETag; a rerun copies every
file of every other shard again. A changed source file changes its shard's ID, so that
shard is copied again. After the copy, the coordinator runs the same check on every shard
and writes ``<destination>.copy-status/complete.json`` last.

CoreWeave rejects ``CopyObject`` between buckets in different regions with
``InvalidRegion``, so workers read and rewrite every byte. R2 is not supported yet.
``fsutil verified-copy`` gives the same per-object checks from one process, with a staging
prefix.

A Hugging Face destination has no ETag, so its files are checked by size and Xet hash. A
worker first copies a shard's files to its own disk with the checks above, computes each
file's Xet hash from those bytes, uploads the files the bucket lacks, and then requires the
bucket to list every file with that size and hash. A bucket file with other content is never
replaced: its shard fails. The job always runs near the source, the bucket must already
exist, and the submitter's ``HF_TOKEN`` must be able to write to it.

Usage:
    ./scripts/ops/storage/copy_prefix.py \\
        --from s3://marin-us-east-02a/marin/datakit/cluster/domain/v1/harrier-all-sources-10m \\
        --to s3://marin-us-east-08a/marin/datakit/cluster/domain/v1/harrier-all-sources-10m
    ./scripts/ops/storage/copy_prefix.py --from ... --to ... --dry-run
    ./scripts/ops/storage/copy_prefix.py --from ... --to ... --max-workers 5
    ./scripts/ops/storage/copy_prefix.py --from ... --to ... --run-near destination
    ./scripts/ops/storage/copy_prefix.py --from ... --to hf://buckets/<owner>/<bucket>/<prefix>

Iris refuses CoreWeave jobs without the submitter's object-storage key, so export
``CW_KEY_ID`` and ``CW_KEY_SECRET`` before running. If the connection drops, the job keeps
running; follow it with ``uv run iris --cluster=marin job logs -f <job id>``.
"""

import hashlib
import json
import logging
import math
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import click
from fray.types import ResourceConfig
from huggingface_hub.utils import disable_progress_bars
from iris.cli.connect import open_iris_client
from iris.cluster.config import load_config
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec
from iris.rpc import job_pb2
from rigging.filesystem.buckets import S3UploadPolicy, filesystem_for
from rigging.filesystem.cluster_config import StoreType, data_buckets
from rigging.filesystem.paged_listing import DIRECTORY_TYPE
from rigging.filesystem.storage_path import StoragePath
from rigging.filesystem.transfer import TransferError
from rigging.fsutil.huggingface import (
    XET_IDENTITY_PREFIX,
    bucket_file_info,
    delete_bucket_files,
    parse_bucket_url,
    read_bucket_files,
    upload_verified_bucket_files,
    write_bucket_file,
)
from rigging.fsutil.listing import metadata_listing_pages
from rigging.fsutil.render import format_size
from rigging.fsutil.verified_copy import (
    EtagForm,
    SourceCheck,
    SourceVerification,
    VerifiedObject,
    copy_verified_object,
    destination_identity,
    etag_form,
    recorded_source_verification,
    source_check_summary,
    source_identity,
)
from zephyr import counters
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

REPO_ROOT = Path(__file__).resolve().parents[3]
# CoreWeave Iris clusters are named after their region: US-EAST-02A runs as cw-us-east-02a.
COREWEAVE_CLUSTER_PREFIX = "cw-"
# Jobs go through the federation hub, which hands them off to the named CoreWeave peer.
HUB_CLUSTER = "marin"
HUB_CONFIG = REPO_ROOT / "lib" / "iris" / "config" / f"{HUB_CLUSTER}.yaml"
# Sized to stay inside the CPU node pool so the copy does not spill onto GPU nodes.
DEFAULT_MAX_WORKERS = 50
WORKER_RESOURCES = ResourceConfig(cpu=2, ram="8g", disk="10g")
# A worker copying to Hugging Face holds one whole shard on disk; this is the room left over.
BUCKET_WORKER_SPARE_DISK_GIB = 8
# The Xet upload of a shard pushed 8 GB workers to their limit and got them killed. Over a complete
# copy on 100 workers the peak was 23.8 GB at most and 15.8 GB at the median.
BUCKET_WORKER_RAM = "32g"
# Hugging Face rejects a single file above this size.
BUCKET_MAX_FILE_BYTES = 500 * 10**9
HF_SCHEME = "hf"
COPY_THREADS_PER_WORKER = 8
# One shard is the unit of retry and resume. A byte-packed shard over the file cap is split, so a
# run of tiny files cannot pile into one shard that a single worker copies file by file.
TARGET_SHARD_BYTES = 32 * 1024**3
MAX_SHARD_FILES = 2_000
# The coordinator holds the source listing and the destination listing in memory.
COORDINATOR_RESOURCES = ResourceSpec(cpu=4, memory="16GB", disk="5GB")
RECORD_READ_THREADS = 64
PROGRESS_INTERVAL = 60
STATUS_SUFFIX = ".copy-status"
SHARD_RECORDS = "shards"
SHARD_RECORD_SUFFIX = ".json"
COMPLETION_RECORD = "complete.json"


class Priority(StrEnum):
    """The Iris priority band requested for the copy job; its workers inherit the job's band."""

    INHERIT = "inherit"
    BATCH = "batch"


PRIORITY_BANDS = {
    Priority.INHERIT: job_pb2.PRIORITY_BAND_INHERIT,
    Priority.BATCH: job_pb2.PRIORITY_BAND_BATCH,
}


class RunNear(StrEnum):
    """Which side of the copy the job's cluster shares a region with."""

    SOURCE = "source"
    DESTINATION = "destination"


@dataclass(frozen=True, order=True)
class SourceFile:
    """One source object: its key relative to the source prefix, size, and version identity."""

    path: str
    size: int
    identity: str


@dataclass(frozen=True)
class CopyShard:
    """Files that one Zephyr task copies and verifies together."""

    shard_id: str
    source_url: str
    destination_url: str
    files: tuple[SourceFile, ...]


@dataclass(frozen=True)
class CopiedObject:
    """A verified destination object, as recorded in its shard's record."""

    path: str
    size: int
    source_identity: str
    destination_identity: str
    # SHA-256 of the bytes read from the source; absent from records written before it was added.
    sha256: str | None = None
    # Whether the bytes read matched the source's ETag, and why not when that could not be checked.
    # Absent from records written before the check existed, which count as unchecked.
    source_check: str | None = None
    source_unchecked_reason: str | None = None
    # For a multipart source file whose ETag matched: the part size and count it was uploaded with, so
    # the ETag can be recomputed from any copy of the bytes once the source is gone.
    source_part_size: int | None = None
    source_parts: int | None = None

    @property
    def source_verification(self) -> SourceVerification:
        return recorded_source_verification(self.source_check, self.source_unchecked_reason)


@dataclass(frozen=True)
class CompletionRecord:
    """What a finished copy writes last; its fields, in this order, are the record's JSON."""

    source: str
    destination: str
    total_files: int
    total_bytes: int
    shards: list[str]
    source_checked_files: int
    source_unchecked_files: int
    source_unchecked_reasons: Mapping[str, int]
    completed_at: str


def storage_prefix(url: str) -> str:
    """Return *url* without a trailing slash, or raise if its bucket is not a supported store."""
    parsed = StoragePath(url)
    if parsed.scheme != "s3":
        raise click.BadParameter(f"{url}: only s3:// CoreWeave URLs are supported")
    spec = data_buckets().get(parsed.bucket)
    if spec is None or spec.store != StoreType.COREWEAVE:
        raise click.BadParameter(f"{url}: bucket {parsed.bucket} is not a declared CoreWeave bucket")
    if not parsed.key:
        raise click.BadParameter(f"{url}: copying a whole bucket is not supported; name a prefix")
    # Storage routing parses every URL through StoragePath, which drops empty key segments, so
    # such a prefix would silently address a different one.
    raw_key = url.split("://", 1)[1].partition("/")[2]
    if raw_key.removesuffix("/") != parsed.key:
        raise click.BadParameter(f"{url}: prefixes with empty path segments (//) are not supported")
    return f"s3://{parsed.bucket}/{parsed.key}"


def is_hugging_face_url(url: str) -> bool:
    """Whether *url* names a Hugging Face location."""
    return StoragePath(url).scheme == HF_SCHEME


def destination_prefix(url: str) -> str:
    """Return a CoreWeave or Hugging Face bucket destination without a trailing slash."""
    return _destination_type(url).prefix(url)


def prefixes_overlap(left: str, right: str) -> bool:
    """Whether one storage prefix equals or contains the other."""
    for inner, outer in ((left, right), (right, left)):
        try:
            StoragePath(inner).relative_to(StoragePath(outer))
        except ValueError:
            continue
        return True
    return False


def cluster_for(url: str) -> str:
    """Return the hub peer cluster in the region of *url*'s bucket."""
    spec = data_buckets()[StoragePath(url).bucket]
    cluster = COREWEAVE_CLUSTER_PREFIX + spec.signing_region.lower()
    if cluster not in load_config(HUB_CONFIG).peers:
        raise click.ClickException(f"the {HUB_CLUSTER} hub has no peer {cluster} in the region of {url}")
    return cluster


def status_url(destination_url: str, *names: str) -> str:
    """The URL of the status prefix beside *destination_url*, or of the record at *names* below it."""
    return "/".join([destination_url.removesuffix("/") + STATUS_SUFFIX, *names])


def completion_record_url(destination_url: str) -> str:
    return status_url(destination_url, COMPLETION_RECORD)


def shard_records_url(destination_url: str) -> str:
    return status_url(destination_url, SHARD_RECORDS)


def shard_record_url(destination_url: str, shard_id: str) -> str:
    return status_url(destination_url, SHARD_RECORDS, f"{shard_id}{SHARD_RECORD_SUFFIX}")


@dataclass(frozen=True)
class ListedObject:
    """One object as its store lists it.

    Attributes:
        identity: The destination identity in the form a shard record stores; None when the store
            lists none for this object.
    """

    size: int
    identity: str | None
    modified: datetime | None


class Destination(Protocol):
    """Where a copy writes: the data below a prefix and the status records beside it."""

    url: str
    # Whether an Iris cluster runs in this destination's region, for ``--run-near destination``.
    has_cluster: bool

    @staticmethod
    def prefix(url: str) -> str:
        """Return *url* without a trailing slash, or raise ``click.BadParameter`` if it cannot be a destination."""
        ...

    def objects(self, url: str, paths: Iterable[str]) -> dict[str, ListedObject]:
        """Objects below *url*, keyed by relative key, covering at least those of *paths* that exist."""
        ...

    def read_json_files(self, url: str, names: Sequence[str]) -> dict[str, Any]:
        """The parsed JSON objects *names* below *url*, all of which must exist."""
        ...

    def write_json(self, url: str, value: Any) -> None: ...

    def remove(self, url: str) -> None:
        """Remove the object at *url* if it exists."""
        ...

    def copy_shard(self, shard: "CopyShard") -> list["CopiedObject"]:
        """Copy and verify every file of *shard*."""
        ...

    def refuse_unstorable(self, source_url: str, files: Sequence["SourceFile"]) -> None:
        """Raise ``ValueError`` if this destination cannot hold one of *files*."""
        ...

    def plan_lines(self, pending: Sequence["CopyShard"]) -> list[str]:
        """Lines the plan reports for this destination before any copy."""
        ...

    def worker_resources(self, pending: Sequence["CopyShard"]) -> ResourceConfig:
        """What each worker requests to copy *pending*."""
        ...


class ObjectStoreDestination:
    """A CoreWeave prefix; workers stream each file into it."""

    has_cluster = True

    def __init__(self, url: str):
        self.url = url

    @staticmethod
    def prefix(url: str) -> str:
        return storage_prefix(url)

    def objects(self, url: str, paths: Iterable[str]) -> dict[str, ListedObject]:
        # An object store lists the whole prefix.
        return {
            path: ListedObject(
                size=int(entry["size"]),
                identity=destination_identity(entry),
                modified=entry.get("LastModified"),
            )
            for path, entry in list_objects(url).items()
        }

    def read_json_files(self, url: str, names: Sequence[str]) -> dict[str, Any]:
        filesystem, root = filesystem_for(url)

        def read(name: str) -> Any:
            with filesystem.open(f"{root}/{name}", "r") as file:
                return json.load(file)

        with ThreadPoolExecutor(max_workers=RECORD_READ_THREADS) as pool:
            return dict(zip(names, pool.map(read, names), strict=True))

    def write_json(self, url: str, value: Any) -> None:
        filesystem, path = filesystem_for(url)
        with filesystem.open(path, "w") as file:
            json.dump(value, file)

    def remove(self, url: str) -> None:
        filesystem, path = filesystem_for(url)
        if filesystem.exists(path):
            filesystem.rm(path)

    def copy_shard(self, shard: "CopyShard") -> list["CopiedObject"]:
        return _copy_to_object_store(shard)

    def refuse_unstorable(self, source_url: str, files: Sequence["SourceFile"]) -> None:
        pass

    def plan_lines(self, pending: Sequence["CopyShard"]) -> list[str]:
        return []

    def worker_resources(self, pending: Sequence["CopyShard"]) -> ResourceConfig:
        return WORKER_RESOURCES


class BucketDestination:
    """A prefix in a Hugging Face bucket; workers hold a shard on disk and upload it."""

    has_cluster = False

    def __init__(self, url: str):
        self.url = url

    @staticmethod
    def prefix(url: str) -> str:
        try:
            uri = parse_bucket_url(url)
        except TransferError as error:
            raise click.BadParameter(str(error)) from error
        return f"hf://buckets/{uri.id}/{uri.path_in_repo}"

    def objects(self, url: str, paths: Iterable[str]) -> dict[str, ListedObject]:
        # A bucket is asked for exactly *paths*.
        return {
            path: ListedObject(file.size, f"{XET_IDENTITY_PREFIX}{file.xet_hash}", file.uploaded_at)
            for path, file in bucket_file_info(url, paths).items()
        }

    def read_json_files(self, url: str, names: Sequence[str]) -> dict[str, Any]:
        # One download call per batch: a call per file runs into the Hub's request limit.
        return {name: json.loads(content) for name, content in read_bucket_files(url, names).items()}

    def write_json(self, url: str, value: Any) -> None:
        write_bucket_file(url, json.dumps(value).encode())

    def remove(self, url: str) -> None:
        parent, _, name = url.rpartition("/")
        if bucket_file_info(parent, [name]):
            delete_bucket_files(parent, [name])

    def copy_shard(self, shard: "CopyShard") -> list["CopiedObject"]:
        return _copy_to_bucket(shard)

    def refuse_unstorable(self, source_url: str, files: Sequence["SourceFile"]) -> None:
        largest = max(files, key=lambda file: file.size)
        if largest.size > BUCKET_MAX_FILE_BYTES:
            raise ValueError(
                f"{source_url}/{largest.path} is {format_size(largest.size)}; "
                f"Hugging Face accepts no file above {format_size(BUCKET_MAX_FILE_BYTES)}"
            )

    def plan_lines(self, pending: Sequence["CopyShard"]) -> list[str]:
        """Report the bucket files already at the paths the pending shards would write."""
        sizes = {file.path: file.size for shard in pending for file in shard.files}
        existing = self.objects(self.url, sizes)
        resized = sum(entry.size != sizes[path] for path, entry in existing.items())
        return [
            f"already in the bucket at paths to copy: {len(existing)} files, {resized} with a different size. "
            "A file with other content is never replaced; its shard fails until the file is removed"
        ]

    def worker_resources(self, pending: Sequence["CopyShard"]) -> ResourceConfig:
        """A bucket copy needs disk for its largest pending shard and more memory for the upload."""
        if not pending:
            return WORKER_RESOURCES
        largest_shard = max(_shard_bytes([shard]) for shard in pending)
        disk = f"{math.ceil(largest_shard / 1024**3) + BUCKET_WORKER_SPARE_DISK_GIB}g"
        return replace(WORKER_RESOURCES, ram=BUCKET_WORKER_RAM, disk=disk)


def _destination_type(url: str) -> type[ObjectStoreDestination] | type[BucketDestination]:
    return BucketDestination if is_hugging_face_url(url) else ObjectStoreDestination


def destination_for(url: str) -> Destination:
    """The destination that *url* names: a Hugging Face bucket for an ``hf://`` URL, otherwise an object store."""
    return _destination_type(url)(url)


def list_objects(url: str) -> dict[str, dict[str, Any]]:
    """Map each object below *url* to its listing entry, keyed by its exact key relative to *url*."""
    _, root = filesystem_for(url)
    prefix = f"{root}/"
    objects = {}
    for page in metadata_listing_pages(url):
        for entry in page.entries:
            if entry["type"] == DIRECTORY_TYPE:
                continue
            name = entry["name"]
            if not name.startswith(prefix):
                raise ValueError(f"listing of {url} returned {name}")
            # Object keys are opaque: StoragePath would merge "a//b" into "a/b" and collide distinct keys.
            objects[name[len(prefix) :]] = entry
    return objects


def source_files(url: str) -> list[SourceFile]:
    """List the objects below *url* with the size and identity each copy is checked against."""
    files = []
    for path, entry in list_objects(url).items():
        identity = source_identity(entry)
        if identity is None:
            raise ValueError(f"{url}/{path} has no version identity")
        files.append(SourceFile(path, int(entry["size"]), identity))
    return files


def shard_id(files: Sequence[SourceFile]) -> str:
    """Name a shard by its files' keys, sizes, and identities, so any source change renames it."""
    encoded = json.dumps([[f.path, f.size, f.identity] for f in files]).encode()
    return hashlib.sha256(encoded).hexdigest()[:32]


def pack_shards(files: Sequence[SourceFile], target_bytes: int, max_files: int) -> list[tuple[SourceFile, ...]]:
    """Group files, in key order, into shards of about *target_bytes*, then split any over *max_files*.

    Splitting after byte packing leaves every shard under the cap exactly as byte packing forms it,
    so its ID, and any record of it, does not depend on *max_files*.
    """
    by_bytes: list[list[SourceFile]] = []
    current: list[SourceFile] = []
    current_bytes = 0
    for file in sorted(files):
        current.append(file)
        current_bytes += file.size
        if current_bytes >= target_bytes:
            by_bytes.append(current)
            current, current_bytes = [], 0
    if current:
        by_bytes.append(current)
    return [tuple(group[start : start + max_files]) for group in by_bytes for start in range(0, len(group), max_files)]


def shard_record_objects(destination: Destination, shards: Iterable[CopyShard]) -> dict[str, ListedObject]:
    """The shard records listed below the destination's status prefix, keyed by shard ID."""
    names = [f"{shard.shard_id}{SHARD_RECORD_SUFFIX}" for shard in shards]
    records = destination.objects(shard_records_url(destination.url), names)
    return {
        path.removesuffix(SHARD_RECORD_SUFFIX): entry
        for path, entry in records.items()
        if path.endswith(SHARD_RECORD_SUFFIX)
    }


def _copy_shard(shard: CopyShard) -> int:
    """Zephyr task: copy and verify every file of one shard, then write its record."""
    shard_bytes = sum(file.size for file in shard.files)
    _report(
        f"shard {shard.shard_id}: {len(shard.files)} files, {format_size(shard_bytes)}, "
        f"{shard.source_url} -> {shard.destination_url}"
    )

    destination = destination_for(shard.destination_url)
    copied = destination.copy_shard(shard)
    destination.write_json(shard_record_url(shard.destination_url, shard.shard_id), [asdict(c) for c in copied])
    _report(f"shard {shard.shard_id}: recorded {len(copied)} verified files")
    return len(copied)


def _copy_to_object_store(shard: CopyShard) -> list[CopiedObject]:
    """Stream every file of *shard* to an object-store destination and verify each one."""
    source_fs, source_root = filesystem_for(shard.source_url)
    destination_fs, destination_root = filesystem_for(shard.destination_url, s3_upload_policy=S3UploadPolicy.FIXED_PARTS)

    def copy_one(file: SourceFile) -> CopiedObject:
        started = time.monotonic()
        verified = copy_verified_object(
            source_fs,
            f"{source_root}/{file.path}",
            destination_fs,
            f"{destination_root}/{file.path}",
            expected_size=file.size,
            expected_identity=file.identity,
        )
        elapsed = time.monotonic() - started
        _report(
            f"shard {shard.shard_id}: verified {file.path} ({format_size(file.size)}) "
            f"in {elapsed:.0f}s, {file.size / max(elapsed, 1e-3) / 1e6:.0f} MB/s"
        )
        counters.pipeline.update_counter("files_copied", 1)
        counters.pipeline.update_counter("bytes_copied", file.size)
        return CopiedObject(
            file.path,
            file.size,
            file.identity,
            verified.destination_identity,
            verified.sha256,
            verified.source_verification.check,
            verified.source_verification.reason,
            verified.source_verification.part_size,
            verified.source_verification.parts,
        )

    with ThreadPoolExecutor(max_workers=COPY_THREADS_PER_WORKER) as pool:
        # list() re-raises the first failure, so Zephyr retries the whole shard and no record is written.
        return list(pool.map(copy_one, shard.files))


def _copy_to_bucket(shard: CopyShard) -> list[CopiedObject]:
    """Copy every file of *shard* to this worker's disk, then upload and verify them in the bucket."""
    source_fs, source_root = filesystem_for(shard.source_url)
    with tempfile.TemporaryDirectory(prefix="copy-prefix-") as scratch:
        local_fs, local_root = filesystem_for(scratch)
        # Source keys are opaque, so local files are named by position.
        local_names = {file.path: str(index) for index, file in enumerate(shard.files)}

        def download(file: SourceFile) -> VerifiedObject:
            return copy_verified_object(
                source_fs,
                f"{source_root}/{file.path}",
                local_fs,
                f"{local_root}/{local_names[file.path]}",
                expected_size=file.size,
                expected_identity=file.identity,
            )

        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=COPY_THREADS_PER_WORKER) as pool:
            read = dict(zip(local_names, pool.map(download, shard.files), strict=True))
        _report(f"shard {shard.shard_id}: read {len(shard.files)} files in {time.monotonic() - started:.0f}s")

        started = time.monotonic()
        # The upload draws a stack of tqdm bars on stderr. A worker has no terminal, so each
        # refresh would reach the task log as blank lines and carriage-return fragments.
        disable_progress_bars()
        xet_hashes = upload_verified_bucket_files(
            shard.destination_url, {path: Path(scratch) / name for path, name in local_names.items()}
        )
        _report(f"shard {shard.shard_id}: uploaded and verified in {time.monotonic() - started:.0f}s")
    counters.pipeline.update_counter("files_copied", len(shard.files))
    counters.pipeline.update_counter("bytes_copied", sum(file.size for file in shard.files))
    return [
        CopiedObject(
            file.path,
            file.size,
            file.identity,
            f"{XET_IDENTITY_PREFIX}{xet_hashes[file.path]}",
            read[file.path].sha256,
            read[file.path].source_verification.check,
            read[file.path].source_verification.reason,
            read[file.path].source_verification.part_size,
            read[file.path].source_verification.parts,
        )
        for file in shard.files
    ]


def _report(message: str) -> None:
    # The job's stdout reaches the submitter's terminal; the worker's logging setup filters INFO.
    print(message, flush=True)


def _shard_bytes(shards: Sequence[CopyShard]) -> int:
    return sum(file.size for shard in shards for file in shard.files)


def shard_is_copied(
    shard: CopyShard, record: Sequence[CopiedObject] | None, destination: Mapping[str, ListedObject]
) -> bool:
    """Whether *record* covers every file of *shard* and each destination object still matches it."""
    if record is None:
        return False
    recorded = {item.path: item for item in record}
    for file in shard.files:
        item = recorded.get(file.path)
        entry = destination.get(file.path)
        if (
            item is None
            or entry is None
            or item.source_identity != file.identity
            or entry.size != file.size
            or entry.identity != item.destination_identity
        ):
            return False
    return True


def _shard_records(shards: Sequence[CopyShard], destination: Destination) -> dict[str, list[CopiedObject]]:
    """Read every shard record that exists at the destination, keyed by shard ID."""
    recorded = shard_record_objects(destination, shards)
    names = {f"{shard.shard_id}{SHARD_RECORD_SUFFIX}": shard.shard_id for shard in shards if shard.shard_id in recorded}
    records = destination.read_json_files(shard_records_url(destination.url), list(names))
    return {names[name]: [CopiedObject(**item) for item in record] for name, record in records.items()}


def _unmatched_shards(
    shards: Sequence[CopyShard], records: Mapping[str, Sequence[CopiedObject]], destination: Destination
) -> list[CopyShard]:
    """Shards without a record, or with a destination object that no longer matches it."""
    with_record = [shard for shard in shards if shard.shard_id in records]
    listed = destination.objects(destination.url, (file.path for shard in with_record for file in shard.files))
    return [shard for shard in shards if not shard_is_copied(shard, records.get(shard.shard_id), listed)]


def _pending_shards(shards: Sequence[CopyShard], destination_url: str) -> list[CopyShard]:
    destination = destination_for(destination_url)
    return _unmatched_shards(shards, _shard_records(shards, destination), destination)


@dataclass(frozen=True)
class SourceCheckTotals:
    """How many copied files were compared with the source's ETag, and why the others were not."""

    checked_files: int
    unchecked_reasons: Mapping[str, int]

    @property
    def unchecked_files(self) -> int:
        return sum(self.unchecked_reasons.values())


def source_check_totals(records: Iterable[Sequence[CopiedObject]]) -> SourceCheckTotals:
    """Count the source checks recorded for every copied file."""
    checked = 0
    unchecked: Counter[str] = Counter()
    for record in records:
        for item in record:
            if item.source_verification.check is SourceCheck.MATCHED:
                checked += 1
            else:
                unchecked[str(item.source_verification.reason)] += 1
    return SourceCheckTotals(checked, dict(sorted(unchecked.items())))


def source_check_line(totals: SourceCheckTotals) -> str:
    """One line saying how many files were checked against the source, and why the rest were not."""
    line = source_check_summary(totals.checked_files, totals.unchecked_files)
    if not totals.unchecked_reasons:
        return line
    reasons = ", ".join(f"{reason} {count}" for reason, count in totals.unchecked_reasons.items())
    return f"{line} ({reasons})"


def source_etag_forms_line(files: Sequence[SourceFile]) -> str:
    """Report, before any copy, how many source files can be checked against their ETag."""
    forms = Counter(etag_form(file.identity) for file in files)
    return (
        f"source ETags: {forms[EtagForm.SINGLE]} single upload, {forms[EtagForm.MULTIPART]} multipart, "
        f"{forms[EtagForm.OTHER]} other. Bytes read are checked against a single-upload ETag, and against a "
        "multipart one when the store reports its part size; the rest are copied and counted as not checked"
    )


@dataclass(frozen=True)
class CopyPlan:
    """Every shard of the source, those still to copy, and the records read to tell them apart."""

    shards: list[CopyShard]
    pending: list[CopyShard]
    records: dict[str, list[CopiedObject]]


def _plan(source_url: str, destination_url: str) -> CopyPlan:
    """Shard the source, report progress, and return the plan."""
    files = source_files(source_url)
    if not files:
        raise ValueError(f"{source_url} holds no files")
    largest = max(files, key=lambda file: file.size)
    destination = destination_for(destination_url)
    destination.refuse_unstorable(source_url, files)
    shards = [
        CopyShard(shard_id(group), source_url, destination_url, group)
        for group in pack_shards(files, TARGET_SHARD_BYTES, MAX_SHARD_FILES)
    ]
    records = _shard_records(shards, destination)
    pending = _unmatched_shards(shards, records, destination)
    _report(f"source: {len(files)} files, {format_size(_shard_bytes(shards))} in {len(shards)} shards")
    _report(f"already copied and matching: {len(shards) - len(pending)} shards")
    _report(f"to copy: {len(pending)} shards, {format_size(_shard_bytes(pending))}")
    _report(source_etag_forms_line(files))
    for line in destination.plan_lines(pending):
        _report(line)
    worker_disk = destination.worker_resources(pending).disk
    _report(f"largest file: {format_size(largest.size)}; each worker gets {worker_disk} disk")
    return CopyPlan(shards, pending, records)


@dataclass(frozen=True)
class Progress:
    """Verified totals so far, out of the whole copy."""

    done_bytes: int
    total_bytes: int
    done_files: int
    total_files: int
    done_shards: int
    total_shards: int


def progress_line(progress: Progress, rate: float) -> str:
    """One line of copy progress; *rate* is verified bytes per second during this run."""
    p = progress
    # A source of only empty files has no bytes to take a share of.
    share = f" ({100 * p.done_bytes / p.total_bytes:.1f}%)" if p.total_bytes else ""
    line = (
        f"progress: {format_size(p.done_bytes)} / {format_size(p.total_bytes)}{share}, "
        f"{p.done_files}/{p.total_files} files, {p.done_shards}/{p.total_shards} shards"
    )
    if rate <= 0:
        return line
    eta_minutes = int((p.total_bytes - p.done_bytes) / rate / 60)
    return f"{line}, {format_size(int(rate))}/s, ETA {eta_minutes // 60}h{eta_minutes % 60:02d}m"


@contextmanager
def _progress_reports(shards: Sequence[CopyShard], pending: Sequence[CopyShard], destination_url: str) -> Iterator[None]:
    """Report verified progress every ``PROGRESS_INTERVAL`` seconds while the copy runs.

    A pending shard counts once its record is rewritten during this run; a stale record from an
    earlier run does not count until it is replaced.
    """
    pending_by_id = {shard.shard_id: shard for shard in pending}
    total_bytes = _shard_bytes(shards)
    total_files = sum(len(shard.files) for shard in shards)
    earlier_bytes = total_bytes - _shard_bytes(pending)
    earlier_files = total_files - sum(len(shard.files) for shard in pending)
    destination = destination_for(destination_url)
    records_url = shard_records_url(destination_url)
    started_at = datetime.now(UTC)
    started = time.monotonic()
    stop = threading.Event()

    def report() -> None:
        while not stop.wait(PROGRESS_INTERVAL):
            try:
                records = shard_record_objects(destination, pending)
            except Exception as error:
                # One failed listing must not end progress reports for the rest of a long copy.
                _report(f"progress report skipped: listing {records_url} failed: {error!r}")
                continue
            written = {
                shard_id
                for shard_id, entry in records.items()
                if entry.modified is not None and entry.modified >= started_at
            }
            copied = [shard for shard_id, shard in pending_by_id.items() if shard_id in written]
            copied_bytes = _shard_bytes(copied)
            progress = Progress(
                done_bytes=earlier_bytes + copied_bytes,
                total_bytes=total_bytes,
                done_files=earlier_files + sum(len(shard.files) for shard in copied),
                total_files=total_files,
                done_shards=len(shards) - len(pending) + len(copied),
                total_shards=len(shards),
            )
            _report(progress_line(progress, copied_bytes / (time.monotonic() - started)))

    thread = threading.Thread(target=report, name="copy-progress", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _copy_job(source_url: str, destination_url: str, max_workers: int) -> None:
    """Iris-side entrypoint: plan, copy the pending shards, verify, and write the completion record."""
    # The coordinator has no terminal either: its batched record reads draw the same progress bars
    # that a worker's upload does.
    disable_progress_bars()
    plan = _plan(source_url, destination_url)
    shards, records, remaining = plan.shards, plan.records, plan.pending
    destination = destination_for(destination_url)
    if plan.pending:
        # A completion record left by an earlier run must not vouch for this one.
        destination.remove(completion_record_url(destination_url))
        _report(f"copying {len(plan.pending)} shards on up to {max_workers} workers")
        resources = destination.worker_resources(plan.pending)
        ctx = ZephyrContext(name="copy-prefix", resources=resources, max_workers=max_workers)
        with _progress_reports(shards, plan.pending, destination_url):
            ctx.execute(Dataset.from_list(plan.pending).map(_copy_shard))
        # With nothing to copy, the plan has just read every record and matched every file,
        # so only a run that copied something reads and lists them again.
        records = _shard_records(shards, destination)
        remaining = _unmatched_shards(shards, records, destination)
    if remaining:
        sample = ", ".join(file.path for file in remaining[0].files[:5])
        raise RuntimeError(
            f"{len(remaining)} shards are unrecorded or differ at {destination_url}; rerun to copy them again. "
            f"First shard {remaining[0].shard_id} holds {sample}"
        )
    total_files = sum(len(shard.files) for shard in shards)
    totals = source_check_totals(records.values())
    completion = CompletionRecord(
        source=source_url,
        destination=destination_url,
        total_files=total_files,
        total_bytes=_shard_bytes(shards),
        shards=[shard.shard_id for shard in shards],
        source_checked_files=totals.checked_files,
        source_unchecked_files=totals.unchecked_files,
        source_unchecked_reasons=totals.unchecked_reasons,
        completed_at=datetime.now(UTC).isoformat(),
    )
    destination.write_json(completion_record_url(destination_url), asdict(completion))
    _report(f"verified {total_files} files at {destination_url}")
    _report(source_check_line(totals))


@click.command()
@click.option("--from", "source_url", required=True, help="Source prefix, e.g. s3://marin-us-east-02a/marin/x.")
@click.option("--to", "destination_url", required=True, help="Destination prefix; files keep their relative keys.")
@click.option(
    "--run-near",
    type=click.Choice(list(RunNear), case_sensitive=False),
    default=RunNear.SOURCE,
    show_default=True,
    help="Run on the CoreWeave cluster in the source's or the destination's region; "
    "a Hugging Face copy runs near the source.",
)
@click.option(
    "--max-workers",
    default=DEFAULT_MAX_WORKERS,
    show_default=True,
    type=click.IntRange(min=1),
    help=f"Zephyr workers; each copies {COPY_THREADS_PER_WORKER} files at a time.",
)
@click.option(
    "--priority",
    type=click.Choice(list(Priority), case_sensitive=False),
    default=Priority.INHERIT,
    show_default=True,
    help="Iris priority band. inherit leaves the choice to Iris, which runs a job submitted from "
    "a machine as interactive; batch work is preemptible, and a preempted shard is copied again.",
)
@click.option("--dry-run", is_flag=True, help="List the source and shard records from this machine and report.")
def main(source_url: str, destination_url: str, run_near: str, max_workers: int, priority: str, dry_run: bool) -> None:
    """Copy a CoreWeave prefix to a CoreWeave prefix or a Hugging Face bucket prefix on an Iris cluster."""
    # Iris reports submission progress and streams the job's log lines through logging.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    source = storage_prefix(source_url)
    destination = destination_prefix(destination_url)
    if not destination_for(destination).has_cluster and RunNear(run_near) == RunNear.DESTINATION:
        raise click.BadParameter("a Hugging Face destination has no cluster; the copy runs near the source")
    if prefixes_overlap(source, destination) or prefixes_overlap(source, status_url(destination)):
        raise click.BadParameter("source and destination prefixes overlap")
    if dry_run:
        # Listing is metadata only, so it runs here and avoids Iris dropping a short job's final output.
        _plan(source, destination)
        return
    cluster = cluster_for(source if RunNear(run_near) == RunNear.SOURCE else destination)

    with open_iris_client(cluster_name=HUB_CLUSTER, workspace=REPO_ROOT) as client:
        job = client.submit(
            entrypoint=Entrypoint.from_callable(_copy_job, source, destination, max_workers),
            name=f"copy-prefix-{datetime.now(UTC):%Y%m%d-%H%M%S}",
            resources=COORDINATOR_RESOURCES,
            environment=EnvironmentSpec(env_vars={}),
            priority_band=PRIORITY_BANDS[Priority(priority)],
            constraints=[Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value=cluster)],
        )
        print(f"Submitted {job.job_id} through {HUB_CLUSTER} to {cluster}", file=sys.stderr)
        job.wait(stream_logs=True, timeout=float("inf"))


if __name__ == "__main__":
    main()
