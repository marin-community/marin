# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Snapshot reads over the immutable shards selected by one FineStore manifest."""

from __future__ import annotations

import functools
import io
import itertools
import json
import threading
import time
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass, replace
from typing import BinaryIO, ClassVar, Protocol, TypeVar, cast

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pds
import pyarrow.parquet as pq
import rigging.filesystem.factory as factory
from fsspec.spec import AbstractBufferedFile, AbstractFileSystem
from pyarrow.fs import FileInfo, FileType, FSSpecHandler, PyFileSystem
from rigging import telemetry
from rigging.filesystem.storage_path import StoragePath

from finestore.commit import ArchiveSnapshot, read_snapshot, read_snapshot_at
from finestore.layout import (
    BlobColumns,
    BlobTables,
    CommitInfo,
    CommitToken,
    FineStoreLayout,
    KeyRange,
    SealMarker,
    Shard,
    SystemColumns,
    TableContentVersion,
    TableMetadata,
    TableVersion,
    parse_uri,
)
from finestore.merge import key_values, merge_sorted_runs, newest_indices, sorted_by_key

_SUPPORTED_OPS = frozenset({"==", "!=", "in"})
MAX_DESCRIPTOR_READS = 4
_READ_CACHE_BYTES = 64 * 1024 * 1024
# An ordered read slices each decoded row group into tables of about this many bytes.
_MERGE_BATCH_BYTES = 1024 * 1024
# A shard reads row groups ahead up to this many decoded bytes: one full-width 4 MB group, or many
# groups of a narrow projection, whose small reads would otherwise wait on each other.
_ROW_GROUP_PREFETCH_BYTES = 4 * 1024 * 1024
_ROW_GROUP_PREFETCH_WORKERS = 32
# Fetching a small shard in one request avoids a round trip per projected row group.
_REDUCED_SCAN_BUFFER_BYTES = 32 * 1024 * 1024
_REDUCED_SCAN_BATCH_ROWS = 64
_REDUCED_SCAN_WORKERS = 4


@dataclass
class BlobReadDiagnostics:
    """Cumulative batch-read work; returned bytes exclude storage read amplification."""

    read_calls: int = 0
    requested_names: int = 0
    found_names: int = 0
    descriptor_seconds: float = 0.0
    payload_seconds: float = 0.0
    descriptor_lookups: int = 0
    selected_shards: int = 0
    bytes_returned: int = 0

    def add(self, other: BlobReadDiagnostics) -> None:
        self.read_calls += other.read_calls
        self.requested_names += other.requested_names
        self.found_names += other.found_names
        self.descriptor_seconds += other.descriptor_seconds
        self.payload_seconds += other.payload_seconds
        self.descriptor_lookups += other.descriptor_lookups
        self.selected_shards += other.selected_shards
        self.bytes_returned += other.bytes_returned


_BLOB_READ_CALLS = telemetry.counter("finestore_blob_read_calls", unit="{call}")
_BLOB_REQUESTED_NAMES = telemetry.counter("finestore_blob_requested_names", unit="{name}")
_BLOB_FOUND_NAMES = telemetry.counter("finestore_blob_found_names", unit="{name}")
_BLOB_RETURNED_BYTES = telemetry.counter("finestore_blob_returned_bytes", unit="By")
_BLOB_DESCRIPTOR_LOOKUPS = telemetry.counter("finestore_blob_descriptor_lookups", unit="{lookup}")
_BLOB_DESCRIPTOR_SECONDS = telemetry.histogram("finestore_blob_descriptor_seconds", unit="s")
_BLOB_PAYLOAD_SECONDS = telemetry.histogram("finestore_blob_payload_seconds", unit="s")
_BLOB_SELECTED_SHARDS = telemetry.histogram("finestore_blob_selected_shards", unit="{shard}")


class _ShardHandler(FSSpecHandler):
    """Open manifest shards for Arrow reads, which fetch their own coalesced byte ranges.

    Every shard in a snapshot is immutable and already published, so the HEAD request Arrow
    would send before each open is wasted on object storage. ``sizes`` holds the manifest's
    shard sizes; with them, neither Arrow nor fsspec asks the store for a size. Files open
    without fsspec's read-ahead (50 MiB on S3), which would fetch bytes that no read asked for.
    """

    def __init__(self, fs: AbstractFileSystem, sizes: Mapping[str, int]) -> None:
        super().__init__(fs)
        self._sizes = sizes

    def get_file_info(self, paths: list[str]) -> list[FileInfo]:
        if not all(path in self._sizes for path in paths):
            return super().get_file_info(paths)
        return [FileInfo(path, FileType.File, size=self._sizes[path]) for path in paths]

    def open_input_file(self, path: str) -> pa.PythonFile:
        handle = self.fs.open(path, mode="rb", cache_type="none", size=self._sizes.get(path))
        return pa.PythonFile(handle, mode="r")


class _ReadRangeCache:
    """A byte-bounded LRU shared by all shard handles in one snapshot."""

    def __init__(self, filesystem: AbstractFileSystem, shards: Sequence[Shard], capacity: int) -> None:
        self._filesystem = filesystem
        self._capacity = capacity
        self._bytes = 0
        self._ranges: dict[str, dict[tuple[int, int], bytes]] = {shard.path: {} for shard in shards}
        self._entries: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
        # Fetches under way, so readers of one range share a request while other ranges load concurrently.
        self._fetching: dict[tuple[str, int, int], Future[bytes]] = {}
        self._lock = threading.Lock()

    def read(self, path: str, start: int, end: int) -> bytes:
        key = (path, start, end)
        with self._lock:
            for (cached_start, cached_end), data in self._ranges[path].items():
                if cached_start <= start and end <= cached_end:
                    self._entries.move_to_end((path, cached_start, cached_end))
                    return data[start - cached_start : end - cached_start]
            fetching = self._fetching.get(key)
            if fetching is None:
                self._fetching[key] = Future()
        if fetching is not None:
            return fetching.result()
        try:
            data = self._fetch(path, start, end)
        except BaseException as exc:
            with self._lock:
                self._fetching.pop(key).set_exception(exc)
            raise
        with self._lock:
            self._fetching.pop(key).set_result(data)
        return data

    def _fetch(self, path: str, start: int, end: int) -> bytes:
        data = cast(bytes, self._filesystem.cat_file(path, start=start, end=end))
        if len(data) != end - start:
            raise ValueError(f"shard {path!r}: read {len(data)} of {end - start} bytes at {start}")
        # Oversized caller reads remain transient and do not evict the working set.
        if len(data) > self._capacity:
            return data
        with self._lock:
            while self._bytes + len(data) > self._capacity:
                (old_path, old_start, old_end), old = self._entries.popitem(last=False)
                del self._ranges[old_path][old_start, old_end]
                self._bytes -= len(old)
            self._entries[path, start, end] = data
            self._ranges[path][start, end] = data
            self._bytes += len(data)
        return data


class _CachedReadFile(AbstractBufferedFile):
    def __init__(self, filesystem: AbstractFileSystem, path: str, size: int, cache: _ReadRangeCache) -> None:
        super().__init__(filesystem, path, mode="rb", size=size, cache_type="none")
        self._range_cache = cache

    def _fetch_range(self, start: int, end: int) -> bytes:
        return self._range_cache.read(self.path, start, min(end, self.size))


class _CachedReadHandler(FSSpecHandler):
    def __init__(self, filesystem: AbstractFileSystem, shards: Sequence[Shard], capacity: int) -> None:
        super().__init__(filesystem)
        self._sizes = {shard.path: shard.size_bytes for shard in shards}
        self._cache = _ReadRangeCache(filesystem, shards, capacity)

    def prefetch(self, path: str) -> None:
        """Cache a complete immutable shard for later schema and row reads."""
        self._cache.read(path, 0, self._sizes[path])

    def get_file_info(self, paths: list[str]) -> list[FileInfo]:
        # The pinned manifest already identifies these immutable files and their sizes.
        return [FileInfo(path, FileType.File, size=self._sizes[path]) for path in paths]

    def open_input_file(self, path: str) -> pa.PythonFile:
        return pa.PythonFile(_CachedReadFile(self.fs, path, self._sizes[path], self._cache), mode="r")

    def open_input_stream(self, path: str) -> pa.PythonFile:
        return self.open_input_file(path)


@dataclass(frozen=True)
class _ScanProfile:
    batch_rows: int
    batch_readahead: int
    fragment_readahead: int
    pre_buffer: bool = True


_TABLE_SCAN_PROFILE = _ScanProfile(batch_rows=16_384, batch_readahead=16, fragment_readahead=4)
_BLOB_DESCRIPTOR_SCAN_PROFILE = _ScanProfile(batch_rows=64, batch_readahead=1, fragment_readahead=1, pre_buffer=False)
_ArrowRows = TypeVar("_ArrowRows", pa.Table, pa.RecordBatch)


class BlobCorruptionError(ValueError):
    """A committed blob is missing data or has inconsistent size metadata."""


@dataclass(frozen=True)
class BlobDescriptor:
    """The descriptor fields needed to read an inline or chunked blob."""

    COLUMNS: ClassVar[tuple[BlobColumns, ...]] = (
        BlobColumns.NAME,
        BlobColumns.SIZE,
        BlobColumns.METADATA,
        BlobColumns.DATA,
        BlobColumns.PART_COUNT,
    )

    name: str
    size: int | None
    metadata_json: str | None
    data: bytes | None
    part_count: int | None

    @classmethod
    def from_row(cls, row: Mapping[str, object]) -> BlobDescriptor:
        """Validate and convert one blob descriptor row."""
        name = row.get(BlobColumns.NAME)
        if not isinstance(name, str):
            raise BlobCorruptionError(f"blob descriptor has invalid name {name!r}")
        size = row.get(BlobColumns.SIZE)
        if size is not None and not isinstance(size, int):
            raise BlobCorruptionError(f"blob {name!r} has invalid size {size!r}")
        metadata_json = row.get(BlobColumns.METADATA)
        if metadata_json is not None and not isinstance(metadata_json, str):
            raise BlobCorruptionError(f"blob {name!r} has invalid metadata {metadata_json!r}")
        data = row.get(BlobColumns.DATA)
        if data is not None and not isinstance(data, bytes):
            raise BlobCorruptionError(f"blob {name!r} has invalid inline data")
        part_count = row.get(BlobColumns.PART_COUNT)
        if part_count is not None and not isinstance(part_count, int):
            raise BlobCorruptionError(f"blob {name!r} has invalid part count {part_count!r}")
        return cls(name=name, size=size, metadata_json=metadata_json, data=data, part_count=part_count)


def _validated_blob_parts(descriptor: BlobDescriptor, rows: Iterable[Mapping[str, object]]) -> Iterator[bytes]:
    """Yield a descriptor's bytes while checking its committed part and size metadata."""
    name = descriptor.name
    part_count = descriptor.part_count
    if part_count is None:
        data = descriptor.data
        if data is None:
            raise BlobCorruptionError(f"blob {name!r} has neither inline data nor parts")
        if descriptor.size is not None and len(data) != descriptor.size:
            raise BlobCorruptionError(f"blob {name!r} declares {descriptor.size} bytes but stores {len(data)}")
        yield data
        return
    if part_count <= 0:
        raise BlobCorruptionError(f"blob {name!r} has invalid part count {part_count!r}")
    expected_part = 0
    total_bytes = 0
    for row in rows:
        part = row.get(BlobColumns.PART)
        if not isinstance(part, int):
            raise BlobCorruptionError(f"blob {name!r} has invalid part number {part!r}")
        if part >= part_count:
            break
        if part != expected_part:
            raise BlobCorruptionError(f"blob {name!r} is missing part {expected_part}")
        data = row.get(BlobColumns.DATA)
        if not isinstance(data, bytes):
            raise BlobCorruptionError(f"blob {name!r} part {part} has invalid data")
        total_bytes += len(data)
        expected_part += 1
        yield data
    if expected_part != part_count:
        raise BlobCorruptionError(f"blob {name!r} has {expected_part} of {part_count} parts")
    if descriptor.size is not None and total_bytes != descriptor.size:
        raise BlobCorruptionError(f"blob {name!r} declares {descriptor.size} bytes but stores {total_bytes}")


class _BlobReader(io.RawIOBase):
    """Forward-only file interface over a sequence of bounded blob parts."""

    def __init__(self, parts: Generator[bytes, None, None]) -> None:
        self._parts: Generator[bytes, None, None] | None = parts
        self._current = memoryview(b"")

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed blob")
        target = memoryview(buffer).cast("B")
        written = 0
        while written < len(target):
            if not self._current:
                try:
                    assert self._parts is not None
                    self._current = memoryview(next(self._parts))
                except StopIteration:
                    break
            count = min(len(target) - written, len(self._current))
            target[written : written + count] = self._current[:count]
            self._current = self._current[count:]
            written += count
        return written

    def close(self) -> None:
        if self._parts is not None:
            self._parts.close()
            self._parts = None
        self._current = memoryview(b"")
        super().close()


class _ReadableShard(Protocol):
    """The shard coordinates needed to scan one archive snapshot."""

    @property
    def path(self) -> str: ...

    @property
    def generation(self) -> int: ...

    @property
    def commit_sequence(self) -> int: ...

    @property
    def row_commit_upper_bound(self) -> int: ...

    @property
    def primary_key_sorted(self) -> bool: ...

    @property
    def key_range(self) -> KeyRange | None: ...


_SCHEMA_CACHE_SIZE = 8192


# Shard paths are unique and their contents immutable, so one process-wide cache keyed by path
# alone serves every view and compaction without invalidation; the size bound only limits memory.
# A miss reads the footer through the caller's filesystem so its range cache and transfer
# metering apply.
_schema_cache: OrderedDict[str, pa.Schema] = OrderedDict()
_schema_cache_lock = threading.Lock()


def shard_schema(path: str, filesystem: PyFileSystem) -> pa.Schema:
    """Return the Arrow schema of an immutable shard, served from the process cache when present."""
    with _schema_cache_lock:
        cached = _schema_cache.get(path)
        if cached is not None:
            _schema_cache.move_to_end(path)
            return cached
    schema = pq.read_schema(path, filesystem=filesystem)
    with _schema_cache_lock:
        _schema_cache[path] = schema
        while len(_schema_cache) > _SCHEMA_CACHE_SIZE:
            _schema_cache.popitem(last=False)
    return schema


@dataclass(frozen=True)
class FilterClause:
    """One ``where`` clause, ``column <operator> value``, with ``==``, ``!=``, or ``in``."""

    column: str
    operator: str
    value: object

    @classmethod
    def parse(cls, clause: tuple[str, str, object]) -> FilterClause:
        column, operator, value = clause
        if operator not in _SUPPORTED_OPS:
            raise ValueError(f"unsupported filter op {operator!r}; expected one of {sorted(_SUPPORTED_OPS)}")
        return cls(column, operator, value)

    def expression(self) -> pds.Expression:
        field = pds.field(self.column)
        if self.operator == "in":
            return field.isin(self.value)
        return field == self.value if self.operator == "==" else field != self.value


def shard_may_contain(shard: _ReadableShard, primary_key: tuple[str, ...], clauses: Sequence[FilterClause]) -> bool:
    """Whether ``clauses`` can match a row inside the shard's recorded primary-key range.

    Equality clauses on a prefix of the primary key are compared as a tuple against the
    range, and a membership clause on the first key column is checked value by value. An
    unbounded shard always matches.
    """
    key_range = shard.key_range
    if key_range is None:
        return True
    equalities = {clause.column: clause.value for clause in clauses if clause.operator == "=="}
    prefix = tuple(equalities[column] for column in itertools.takewhile(equalities.__contains__, primary_key))
    if prefix:
        return key_range.may_contain_prefix(prefix)
    for clause in clauses:
        if clause.column == primary_key[0] and clause.operator == "in":
            return key_range.may_contain_first(cast(Iterable[object], clause.value))
    return True


@dataclass(frozen=True)
class _ReadPlan:
    shards: tuple[_ReadableShard, ...]
    primary_key: tuple[str, ...]
    pushdown_where: list[FilterClause]
    post_dedup_where: list[FilterClause]
    filesystem: PyFileSystem
    schema: pa.Schema
    columns: list[str] | None


def _build_filter(clauses: Sequence[FilterClause] | None) -> pds.Expression | None:
    if not clauses:
        return None
    return functools.reduce(lambda expr, clause: expr & clause.expression(), clauses[1:], clauses[0].expression())


def _partition_filter(
    where: list[tuple[str, str, object]] | None, primary_key: tuple[str, ...]
) -> tuple[list[FilterClause], list[FilterClause]]:
    """Split ``where`` into clauses pushed down to shard scans and clauses applied after deduplication."""
    primary_key_columns = set(primary_key)
    pushdown = []
    after_deduplication = []
    for clause in map(FilterClause.parse, where or []):
        target = pushdown if clause.column in primary_key_columns else after_deduplication
        target.append(clause)
    return pushdown, after_deduplication


def iter_shard_row_groups(
    shard: _ReadableShard,
    unified: pa.Schema,
    pa_fs: PyFileSystem,
    prefetch: Executor,
    *,
    columns: Sequence[str] | None = None,
    where: Sequence[FilterClause] | None = None,
) -> Generator[pa.Table, None, None]:
    """Yield one resolved Arrow table per Parquet row group whose statistics may match ``where``.

    Later groups are read on ``prefetch`` while the caller holds the current one, up to
    ``_ROW_GROUP_PREFETCH_BYTES`` judged by the size of the last group read; a group of twice that
    budget or more is followed by no read-ahead.
    """
    dataset = pds.dataset([shard.path], filesystem=pa_fs, format="parquet", schema=unified)
    fragment = next(dataset.get_fragments())
    assert isinstance(fragment, pds.ParquetFileFragment)
    condition = _build_filter(where)

    def read(group: pds.ParquetFileFragment) -> pa.Table:
        return group.scanner(
            schema=unified,
            columns=columns,
            filter=condition,
            use_threads=False,
            fragment_scan_options=pds.ParquetFragmentScanOptions(pre_buffer=True),
        ).to_table()

    groups = iter(fragment.split_by_row_group(condition, schema=unified))
    pending: deque[Future[pa.Table]] = deque()

    def fill(depth: int) -> None:
        while len(pending) < depth and (group := next(groups, None)) is not None:
            pending.append(prefetch.submit(read, group))

    depth = 1
    try:
        while True:
            fill(max(depth, 1))
            if not pending:
                return
            rows = pending.popleft().result()
            # Submit the next reads before handing these rows over, so they overlap the caller. Rounding
            # keeps one group ahead for a full 4 MB group, which decodes slightly above the budget, and
            # none for a group of twice the budget or more, such as one written with the old 100 MB cap.
            depth = round(_ROW_GROUP_PREFETCH_BYTES / max(rows.nbytes, 1))
            fill(depth)
            if rows.num_rows:
                yield _resolved_version_columns(rows, shard.commit_sequence, shard.generation)
    finally:
        for future in pending:
            future.cancel()


def _resolved_version_columns(rows: _ArrowRows, commit_sequence: int, generation: int) -> _ArrowRows:
    """Fill missing version coordinates without changing the Arrow row container type."""
    result: pa.Table | pa.RecordBatch = rows
    for name, value, data_type in (
        (SystemColumns.GENERATION, generation, pa.int32()),
        (SystemColumns.COMMIT, commit_sequence, pa.int64()),
    ):
        index = result.schema.get_field_index(name)
        if index < 0:
            result = result.append_column(name, pa.array([value] * result.num_rows, type=data_type))
        elif result.column(index).null_count:
            result = result.set_column(index, name, pc.fill_null(result.column(index), value))
    return cast(_ArrowRows, result)


def _sorted_shard_run(shard: _ReadableShard, plan: _ReadPlan, prefetch: Executor) -> Generator[pa.Table, None, None]:
    """Yield one shard's matching rows in primary-key order, a slice at a time when the shard is sorted."""
    groups = iter_shard_row_groups(
        shard, plan.schema, plan.filesystem, prefetch, columns=plan.columns, where=plan.pushdown_where
    )
    with closing(groups):
        tables = (piece for group in groups for piece in _byte_slices(group, _MERGE_BATCH_BYTES))
        yield from tables if shard.primary_key_sorted else sorted_by_key(tables, plan.primary_key)


def _byte_slices(rows: pa.Table, max_bytes: int) -> Iterator[pa.Table]:
    """Split rows into zero-copy slices of about ``max_bytes`` each."""
    step = max(1, rows.num_rows * max_bytes // max(rows.nbytes, 1))
    for start in range(0, rows.num_rows, step):
        yield rows.slice(start, step)


def _projected_batches(
    shard: Shard, filesystem: PyFileSystem, columns: Sequence[str]
) -> Generator[pa.RecordBatch, None, None]:
    with ExitStack() as stack:
        source = stack.enter_context(filesystem.open_input_file(shard.path))
        if shard.size_bytes <= _REDUCED_SCAN_BUFFER_BYTES:
            source = stack.enter_context(pa.BufferReader(source.read_buffer(shard.size_bytes)))
        parquet = stack.enter_context(pq.ParquetFile(source))
        yield from parquet.iter_batches(columns=columns, batch_size=_REDUCED_SCAN_BATCH_ROWS, use_threads=False)


def _read_plan(
    filesystem: PyFileSystem,
    shards: tuple[_ReadableShard, ...],
    primary_key: tuple[str, ...],
    columns: Sequence[str] | None,
    where: list[tuple[str, str, object]] | None,
) -> _ReadPlan | None:
    if not shards:
        return None
    pushdown_where, post_dedup_where = _partition_filter(where, primary_key)
    if pushdown_where:
        shards = tuple(shard for shard in shards if shard_may_contain(shard, primary_key, pushdown_where))
        if not shards:
            return None
    schema = pa.unify_schemas(
        [shard_schema(shard.path, filesystem) for shard in shards],
        promote_options="permissive",
    )
    read_columns = None
    if columns is not None:
        filter_columns = {clause.column for clause in post_dedup_where}
        needed = (
            set(columns)
            | set(primary_key)
            | filter_columns
            | {
                SystemColumns.SEQUENCE,
                SystemColumns.COMMIT,
                SystemColumns.GENERATION,
            }
        )
        read_columns = [name for name in schema.names if name in needed]
    return _ReadPlan(
        shards=shards,
        primary_key=primary_key,
        pushdown_where=pushdown_where,
        post_dedup_where=post_dedup_where,
        filesystem=filesystem,
        schema=schema,
        columns=read_columns,
    )


def _merge_visible_rows(parts: Sequence[pa.Table], primary_key: tuple[str, ...], history_floor: int) -> pa.Table:
    rows = parts[0] if len(parts) == 1 else pa.concat_tables(parts, promote_options="permissive")
    if history_floor:
        rows = rows.filter(pc.greater(rows[SystemColumns.COMMIT], history_floor))
    return _deduplicate(rows, primary_key)


def _scan_plan(
    plan: _ReadPlan,
    columns: Sequence[str] | None,
    *,
    scan_profile: _ScanProfile | None = None,
    history_floor: int = 0,
) -> pa.Table:
    by_version: dict[tuple[int, int], list[str]] = defaultdict(list)
    for shard in plan.shards:
        by_version[(shard.commit_sequence, shard.generation)].append(shard.path)

    parts: list[pa.Table] = []
    for (commit_sequence, generation), paths in sorted(by_version.items()):
        dataset = pds.dataset(paths, filesystem=plan.filesystem, format="parquet", schema=plan.schema)
        if scan_profile is None:
            part = dataset.to_table(columns=plan.columns, filter=_build_filter(plan.pushdown_where))
        else:
            # Inline blob values can make a compacted shard gigabytes larger than the
            # requested results. Bound decoding and disable whole-fragment prefetch.
            part = dataset.scanner(
                columns=plan.columns,
                filter=_build_filter(plan.pushdown_where),
                batch_size=scan_profile.batch_rows,
                batch_readahead=scan_profile.batch_readahead,
                fragment_readahead=scan_profile.fragment_readahead,
                fragment_scan_options=pds.ParquetFragmentScanOptions(pre_buffer=scan_profile.pre_buffer),
                use_threads=False,
            ).to_table()
        parts.append(_resolved_version_columns(part, commit_sequence, generation))

    combined = _merge_visible_rows(parts, plan.primary_key, history_floor)
    if plan.post_dedup_where:
        combined = pds.dataset(combined).to_table(filter=_build_filter(plan.post_dedup_where))
    if columns is not None:
        combined = combined.select([name for name in columns if name in combined.column_names])
    return combined


def _lookup_shard(
    shard: _ReadableShard,
    *,
    filesystem: PyFileSystem,
    primary_key: tuple[str, ...],
    where: list[tuple[str, str, object]],
    scan_profile: _ScanProfile,
    history_floor: int,
    columns: Sequence[str] | None,
) -> pa.Table:
    plan = _read_plan(filesystem, (shard,), primary_key, columns, where)
    assert plan is not None
    return _scan_plan(plan, None, scan_profile=scan_profile, history_floor=history_floor)


class _ReadOperations:
    """Read operations shared by manifest and legacy listing snapshots."""

    def __init__(self) -> None:
        self._read_diagnostics = BlobReadDiagnostics()
        self._read_diagnostics_lock = threading.Lock()

    def read_diagnostics(self) -> BlobReadDiagnostics:
        """Return a snapshot of cumulative ``read_blobs`` work on this view."""
        with self._read_diagnostics_lock:
            return replace(self._read_diagnostics)

    def _record_blob_read(self, diagnostics: BlobReadDiagnostics) -> None:
        with self._read_diagnostics_lock:
            self._read_diagnostics.add(diagnostics)
        _BLOB_READ_CALLS.add(diagnostics.read_calls)
        _BLOB_REQUESTED_NAMES.add(diagnostics.requested_names)
        _BLOB_FOUND_NAMES.add(diagnostics.found_names)
        _BLOB_RETURNED_BYTES.add(diagnostics.bytes_returned)
        _BLOB_DESCRIPTOR_LOOKUPS.add(diagnostics.descriptor_lookups)
        _BLOB_DESCRIPTOR_SECONDS.record(diagnostics.descriptor_seconds)
        _BLOB_PAYLOAD_SECONDS.record(diagnostics.payload_seconds)
        _BLOB_SELECTED_SHARDS.record(diagnostics.selected_shards)

    root: str

    @property
    def _history_floor(self) -> int:
        return 0

    def primary_key(self, table: str) -> tuple[str, ...]:
        raise NotImplementedError

    def list_shards(self, table: str) -> Sequence[_ReadableShard]:
        raise NotImplementedError

    def _shard_sizes(self, table: str) -> Mapping[str, int]:
        """Known byte sizes of the table's shard files, keyed by path."""
        return {}

    def _filesystem(self, table: str) -> PyFileSystem:
        fs, _ = factory.url_to_fs(self.root)
        return PyFileSystem(_ShardHandler(fs, self._shard_sizes(table)))

    def _read_plan(
        self,
        table: str,
        columns: Sequence[str] | None,
        where: list[tuple[str, str, object]] | None,
    ) -> _ReadPlan | None:
        shards = tuple(self.list_shards(table))
        if not shards:
            return None
        return _read_plan(self._filesystem(table), shards, self.primary_key(table), columns, where)

    def scan(
        self,
        table: str,
        *,
        columns: Sequence[str] | None = None,
        where: list[tuple[str, str, object]] | None = None,
    ) -> pa.Table | None:
        """Read a deduplicated table, or ``None`` when the table is unknown or has no shards."""
        plan = self._read_plan(table, columns, where)
        if plan is None:
            return None
        return _scan_plan(plan, columns, history_floor=self._history_floor)

    def iter_rows(
        self,
        table: str,
        *,
        columns: Sequence[str] | None = None,
        where: list[tuple[str, str, object]] | None = None,
    ) -> Generator[dict, None, None]:
        """Yield deduplicated rows from this view in primary-key order."""
        plan = self._read_plan(table, columns, where)
        if plan is None:
            return
        with ExitStack() as stack:
            workers = min(len(plan.shards), _ROW_GROUP_PREFETCH_WORKERS)
            prefetch = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
            runs = [stack.enter_context(closing(_sorted_shard_run(shard, plan, prefetch))) for shard in plan.shards]
            for rows in merge_sorted_runs(runs, plan.primary_key):
                if self._history_floor:
                    rows = rows.filter(pc.greater(rows[SystemColumns.COMMIT], self._history_floor))
                if plan.post_dedup_where:
                    rows = rows.filter(_build_filter(plan.post_dedup_where))
                if columns is None:
                    rows = rows.drop_columns([SystemColumns.GENERATION])
                else:
                    rows = rows.select([name for name in columns if name in rows.column_names])
                yield from rows.to_pylist()

    def point(self, table: str, **keys) -> dict | None:
        plan = self._read_plan(table, None, [(key, "==", value) for key, value in keys.items()])
        if plan is None:
            return None
        if set(keys) == set(plan.primary_key):
            result = self._lookup_rows(table, [tuple(keys[column] for column in plan.primary_key)], _TABLE_SCAN_PROFILE)
            if result is not None:
                # Preserve columns from older candidates even when their payloads can be skipped.
                result = pa.concat_tables(
                    [result, pa.Table.from_batches([], schema=plan.schema)], promote_options="permissive"
                )
        else:
            result = _scan_plan(plan, None, history_floor=self._history_floor)
        if result is None or result.num_rows == 0:
            return None
        return result.slice(0, 1).to_pylist()[0]

    def rows_by_key(self, table: str, keys: Iterable[tuple]) -> dict[tuple, dict]:
        """The newest row for each of ``keys`` that ``table`` holds, by primary-key tuple."""
        wanted = {tuple(key) for key in keys}
        if not wanted or self.table_metadata_path(table) is None:
            return {}
        rows = self._lookup_rows(table, list(wanted), _TABLE_SCAN_PROFILE)
        if rows is None:
            return {}
        primary_key = self.primary_key(table)
        found = {}
        for row in rows.to_pylist():
            key = tuple(row[name] for name in primary_key)
            if key in wanted:
                found[key] = row
        return found

    def keys_committed_after(self, table: str, keys: Iterable[tuple], sequence: int) -> list[tuple]:
        """Return, sorted, the ``keys`` whose newest row was committed after ``sequence``."""
        wanted = {tuple(key) for key in keys}
        if not wanted or self.table_metadata_path(table) is None:
            return []
        primary_key = self.primary_key(table)
        # Read only the key and version columns; the check needs no row values.
        rows = self._lookup_rows(table, list(wanted), _TABLE_SCAN_PROFILE, committed_after=sequence, columns=primary_key)
        if rows is None:
            return []
        commits = rows[SystemColumns.COMMIT].to_pylist()
        changed = {key_values(rows, index, primary_key) for index, commit in enumerate(commits) if commit > sequence}
        return sorted(changed & wanted)

    def _lookup_rows(
        self,
        table: str,
        keys: Sequence[tuple],
        scan_profile: _ScanProfile,
        diagnostics: BlobReadDiagnostics | None = None,
        *,
        committed_after: int | None = None,
        columns: Sequence[str] | None = None,
    ) -> pa.Table | None:
        shards = self.list_shards(table)
        if committed_after is not None:
            # A key changed after ``committed_after`` has its newest row in a shard committed later.
            shards = [shard for shard in shards if shard.row_commit_upper_bound > committed_after]
        shards = sorted(shards, key=lambda shard: shard.row_commit_upper_bound, reverse=True)
        if not shards:
            return None
        primary_key = self.primary_key(table)
        filesystem = self._filesystem(table)
        winners: pa.Table | None = None
        versions: dict[tuple, int] = {}
        for upper_bound, candidates in itertools.groupby(shards, key=lambda shard: shard.row_commit_upper_bound):
            # Equality is insufficient: another shard can hold a later sequence in the same commit.
            unresolved = [key for key in keys if key not in versions or versions[key] <= upper_bound]
            if not unresolved:
                break
            where: list[tuple[str, str, object]] = (
                [(column, "==", unresolved[0][index]) for index, column in enumerate(primary_key)]
                if len(unresolved) == 1
                else [(primary_key[0], "in", [key[0] for key in unresolved])]
            )
            clauses = [FilterClause.parse(clause) for clause in where]
            selected = [shard for shard in candidates if shard_may_contain(shard, primary_key, clauses)]
            if not selected:
                continue
            if diagnostics is not None:
                diagnostics.selected_shards += len(selected)

            read = functools.partial(
                _lookup_shard,
                filesystem=filesystem,
                primary_key=primary_key,
                where=where,
                scan_profile=scan_profile,
                history_floor=self._history_floor,
                columns=columns,
            )
            with ThreadPoolExecutor(max_workers=min(MAX_DESCRIPTOR_READS, len(selected))) as executor:
                parts = list(executor.map(read, selected))
            if winners is not None:
                parts.append(winners)
            winners = _deduplicate(pa.concat_tables(parts, promote_options="permissive"), primary_key)
            versions = {
                key_values(winners, index, primary_key): int(winners[SystemColumns.COMMIT][index].as_py())
                for index in range(winners.num_rows)
            }
        return winners

    def keys(self, table: str) -> set[tuple]:
        if not self.list_shards(table):
            return set()
        primary_key = self.primary_key(table)
        result = self.scan(table, columns=list(primary_key))
        if result is None:
            return set()
        values = [result.column(name).to_pylist() for name in primary_key]
        return set(zip(*values, strict=True))

    def read_blob(self, name: str) -> bytes | None:
        """Return a named blob, or ``None`` when it is absent."""
        return self.read_blobs((name,)).get(name)

    def blob_metadata(self, name: str) -> dict[str, object] | None:
        """Return a blob's metadata from this pinned snapshot, or ``None`` if absent."""
        rows = self._blob_descriptors((name,))
        if rows is None or rows.num_rows == 0:
            return None
        descriptor = BlobDescriptor.from_row(rows.slice(0, 1).to_pylist()[0])
        return json.loads(descriptor.metadata_json) if descriptor.metadata_json is not None else {}

    def read_blobs(self, names: Sequence[str]) -> dict[str, bytes]:
        """Read named blobs, omitting absent names."""
        diagnostics = BlobReadDiagnostics(read_calls=1, requested_names=len(set(names)))
        values: dict[str, bytes] = {}
        try:
            if not names:
                return {}
            rows = self._blob_descriptors(names, diagnostics=diagnostics)
            if rows is None:
                return {}
            started = time.monotonic()
            chunked: dict[str, BlobDescriptor] = {}
            try:
                for row in rows.to_pylist():
                    descriptor = BlobDescriptor.from_row(row)
                    if descriptor.part_count is None:
                        values[descriptor.name] = b"".join(_validated_blob_parts(descriptor, ()))
                    else:
                        chunked[descriptor.name] = descriptor
                if chunked:
                    with closing(
                        self.iter_rows(
                            BlobTables.PARTS,
                            columns=[BlobColumns.NAME, BlobColumns.PART, BlobColumns.DATA],
                            where=[(BlobColumns.NAME, "in", list(chunked))],
                        )
                    ) as part_rows:
                        for name, group in itertools.groupby(part_rows, key=lambda row: row[BlobColumns.NAME]):
                            values[name] = b"".join(_validated_blob_parts(chunked[name], group))
                    for name, descriptor in chunked.items():
                        if name not in values:
                            values[name] = b"".join(_validated_blob_parts(descriptor, ()))
            finally:
                diagnostics.payload_seconds += time.monotonic() - started
            diagnostics.found_names = len(values)
            diagnostics.bytes_returned = sum(len(value) for value in values.values())
            return values
        finally:
            self._record_blob_read(diagnostics)

    def _blob_descriptors(
        self, names: Sequence[str], *, diagnostics: BlobReadDiagnostics | None = None
    ) -> pa.Table | None:
        started = time.monotonic()
        if diagnostics is not None:
            diagnostics.descriptor_lookups += 1
        try:
            return self._lookup_rows(
                BlobTables.DESCRIPTORS,
                [(name,) for name in dict.fromkeys(names)],
                _BLOB_DESCRIPTOR_SCAN_PROFILE,
                diagnostics,
            )
        finally:
            if diagnostics is not None:
                diagnostics.descriptor_seconds += time.monotonic() - started

    def open_blob(self, name: str) -> BinaryIO | None:
        """Open a named blob as a forward-only stream, or return ``None`` when absent.

        Chunk and size validation completes when the caller reads through EOF.
        """
        rows = self._blob_descriptors((name,))
        if rows is None or rows.num_rows == 0:
            return None
        row = rows.slice(0, 1).to_pylist()[0]
        return io.BufferedReader(_BlobReader(self.blob_parts(BlobDescriptor.from_row(row))))

    def blob_parts(self, descriptor: BlobDescriptor) -> Generator[bytes, None, None]:
        """Yield a pinned descriptor's inline value or ordered chunked parts."""
        if descriptor.part_count is None:
            yield from _validated_blob_parts(descriptor, ())
            return
        with closing(
            self.iter_rows(
                BlobTables.PARTS,
                columns=[BlobColumns.PART, BlobColumns.DATA],
                where=[(BlobColumns.NAME, "==", descriptor.name)],
            )
        ) as part_rows:
            yield from _validated_blob_parts(descriptor, part_rows)

    def resolve(self, uri: str) -> bytes | None:
        """Resolve a blob URI, returning ``None`` when absent and rejecting unsupported references."""
        ref = parse_uri(uri)
        if ref is None:
            raise ValueError(f"not a finestore:// reference: {uri!r}")
        if ref.table != BlobTables.DESCRIPTORS:
            raise ValueError(f"finestore:// resolution supports the blobs table only, got {ref.table!r}")
        return self.read_blob(ref.key)


class ReadView(_ReadOperations):
    """A read-only archive view pinned to one commit token."""

    def __init__(
        self, root: str, snapshot: ArchiveSnapshot | None = None, *, cache_bytes: int = _READ_CACHE_BYTES
    ) -> None:
        super().__init__()
        if cache_bytes < 0:
            raise ValueError("cache_bytes must be nonnegative")
        self.root = root
        self._layout = FineStoreLayout(self.root)
        self._snapshot = snapshot or read_snapshot(self._layout)
        self._meta_cache: dict[str, TableMetadata] = {}
        self._read_filesystem: PyFileSystem | None = None
        self._cache_bytes = cache_bytes
        self._filesystem_lock = threading.Lock()

    def scan_reduced(
        self,
        table: str,
        *,
        columns: Sequence[str],
        reduce: Callable[[pa.RecordBatch], pa.RecordBatch],
    ) -> pa.Table | None:
        """Transform projected batches, then return the latest result for each key.

        ``columns`` accepts Parquet paths, including nested fields. Each batch
        contains the requested fields present in its shard.

        ``reduce`` runs concurrently on stored rows, including superseded versions.
        Map each row independently, keep input order, and return one compact row
        per input row. Use the same output schema for every batch, with names
        distinct from keys and version columns.

        Returns:
            A table of keys and reduced values, or ``None`` if no batches are read.
        """
        shards = self.list_shards(table)
        if not shards:
            return None
        primary_key = self.primary_key(table)
        version_columns = (SystemColumns.SEQUENCE, SystemColumns.COMMIT, SystemColumns.GENERATION)
        identity_columns = (*primary_key, *version_columns)
        read_columns = list(dict.fromkeys((*identity_columns, *columns)))
        implicit_columns = set(identity_columns).difference(columns)
        filesystem = self._filesystem(table)

        def read_shard(shard: Shard) -> pa.Table | None:
            parts = []
            with closing(_projected_batches(shard, filesystem, read_columns)) as batches:
                for rows in batches:
                    values = reduce(rows.select([name for name in rows.column_names if name not in implicit_columns]))
                    if values.num_rows != rows.num_rows or set(identity_columns).intersection(values.column_names):
                        raise ValueError("Reduced values must preserve row count and use distinct columns.")
                    keys = rows.select([name for name in identity_columns if name in rows.column_names])
                    keys = _resolved_version_columns(keys, shard.commit_sequence, shard.generation)
                    parts.append(
                        pa.record_batch(
                            [*keys.columns, *values.columns], names=[*keys.column_names, *values.column_names]
                        )
                    )
            return pa.Table.from_batches(parts) if parts else None

        with ThreadPoolExecutor(max_workers=min(len(shards), _REDUCED_SCAN_WORKERS)) as prefetch:
            parts = [part for part in prefetch.map(read_shard, shards) if part is not None]
        if not parts:
            return None
        schemas = (pa.schema([field for field in part.schema if field.name not in identity_columns]) for part in parts)
        output_schema = next(schemas)
        if any(not output_schema.equals(schema) for schema in schemas):
            raise ValueError("Reduced values must have the same schema across batches.")
        rows = _merge_visible_rows(parts, primary_key, self._history_floor)
        return rows.drop_columns([name for name in version_columns if name in rows.column_names])

    def _shard_sizes(self, table: str) -> Mapping[str, int]:
        return {shard.path: shard.size_bytes for shard in self.list_shards(table)}

    def _filesystem(self, table: str) -> PyFileSystem:
        if not self._cache_bytes:
            return super()._filesystem(table)
        with self._filesystem_lock:
            if self._read_filesystem is None:
                fs, _ = factory.url_to_fs(self.root)
                shards = [shard for state in self._snapshot.manifest.tables.values() for shard in state.shards]
                self._read_filesystem = PyFileSystem(_CachedReadHandler(fs, shards, self._cache_bytes))
            return self._read_filesystem

    @classmethod
    def at(cls, root: str, commit_id: str, *, cache_bytes: int = _READ_CACHE_BYTES) -> ReadView:
        """Pin the snapshot stored in the manifest named by ``commit_id``."""
        return cls(root, read_snapshot_at(FineStoreLayout(root), commit_id), cache_bytes=cache_bytes)

    @property
    def token(self) -> CommitToken | None:
        """The commit this view reads, or ``None`` for an empty archive.

        A view from ``ReadView.at`` carries ``HISTORICAL_VERSION`` in place of a HEAD version.
        """
        return self._snapshot.token

    @property
    def commit_info(self) -> CommitInfo | None:
        """Who published this view's commit and why, or ``None`` when that commit recorded neither."""
        manifest = self._snapshot.manifest
        info = manifest.commit_info
        return info if info is not None and info.sequence == manifest.sequence else None

    def primary_key(self, table: str) -> tuple[str, ...]:
        return self._meta(table).primary_key

    @property
    def _history_floor(self) -> int:
        return self._snapshot.manifest.cache_history_floor

    def table_metadata(self, table: str) -> TableMetadata:
        """Return the logical metadata pinned for ``table`` in this view."""
        return self._meta(table)

    def table_metadata_path(self, table: str) -> str | None:
        """Return the immutable metadata path selected for ``table``."""
        state = self._snapshot.manifest.tables.get(table)
        return None if state is None else state.metadata_path

    def table_names(self) -> tuple[str, ...]:
        """Return the table names selected by this view's manifest."""
        return tuple(sorted(self._snapshot.manifest.tables))

    def table_version(self, table: str) -> TableVersion:
        """Capture the exact table state, including physical shard paths."""
        return self._snapshot.manifest.table_version(table)

    def table_content_version(self, table: str) -> TableContentVersion:
        """Capture table contents for a guard that permits compaction."""
        return self._snapshot.manifest.table_content_version(table)

    def schema_version(self, table: str) -> int | None:
        """Return the published table schema version, or ``None`` when the table is absent."""
        if table not in self._snapshot.manifest.tables:
            return None
        return self._meta(table).schema_version

    def _meta(self, table: str) -> TableMetadata:
        cached = self._meta_cache.get(table)
        if cached is not None:
            return cached
        state = self._snapshot.manifest.tables.get(table)
        if state is None:
            raise KeyError(f"table {table!r} is not present in commit {self._snapshot.manifest.commit_id}")
        metadata = TableMetadata.model_validate_json(StoragePath(state.metadata_path).read_bytes())
        self._meta_cache[table] = metadata
        return metadata

    def is_sealed(self) -> bool:
        return self._snapshot.manifest.sealed is not None

    def seal_marker(self) -> SealMarker | None:
        """Return the committed seal metadata, if this view is sealed."""
        return self._snapshot.manifest.sealed

    def max_seq(self, table: str) -> int:
        """Return the greatest sequence in active shards, or ``-1`` when there are none."""
        shards = self.list_shards(table)
        return max((shard.max_seq for shard in shards), default=-1)

    def list_shards(self, table: str) -> list[Shard]:
        state = self._snapshot.manifest.tables.get(table)
        if state is None:
            return []
        return [
            shard
            for shard in state.shards
            if not self._history_floor or shard.row_commit_upper_bound > self._history_floor
        ]


def _deduplicate(table: pa.Table, primary_key: tuple[str, ...]) -> pa.Table:
    """Keep the latest committed row per primary key, in the table's existing row order."""
    winners = newest_indices(table, primary_key)
    return table if len(winners) == table.num_rows else table.take(winners.sort())
