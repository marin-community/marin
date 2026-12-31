# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Writers for common output formats."""

import functools
import itertools
import logging
import os
import queue
import threading
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from typing import Any, NoReturn

import fsspec.config
import msgspec
import pyarrow as pa
import pyarrow.parquet as pq
import vortex
import zstandard as zstd
from pyarrow import fs as pa_fs
from rigging.filesystem.atomic import atomic_rename
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.s3_compat import S3_RETRY_MAX_ATTEMPTS
from rigging.filesystem.storage_path import StoragePath

from zephyr import counters

logger = logging.getLogger(__name__)

# 64 MB write blocks — controls S3 multipart upload part size.
_WRITE_BLOCK_SIZE = 64 * 1024 * 1024
_PARQUET_COMPRESSION = "zstd"
_PARQUET_COMPRESSION_LEVEL = 3
_PARQUET_WRITE_PAGE_INDEX = True
_PARQUET_MAX_ROWS_PER_PAGE = 256

# Default target buffer size for writer batching. Writers accumulate
# micro-batches until accumulated nbytes reaches this threshold, then yield
# a single concatenated table.
DEFAULT_TARGET_BUFFER_BYTES = 64 * 1024 * 1024  # 64 MB

# Number of records converted to PyArrow at a time. Small enough that
# ``pa.Table.from_pylist`` is fast; large enough to amortise per-call overhead.
_MICRO_BATCH_SIZE = 8

# Number of items per intermediate pickle chunk between non-scatter stages.
# Used by ``_write_pickle_chunks`` in stage_io.py.
INTERMEDIATE_CHUNK_SIZE = 100_000


def ensure_parent_dir(path: str) -> None:
    """Create directories for `path` if necessary."""
    # Use os.path.dirname for local paths, otherwise use fsspec
    if "://" in path:
        output_dir = path.rsplit("/", 1)[0]
        # mkdirs(exist_ok=True) handles the already-exists case internally;
        # a separate fs.exists() check would add a redundant network round-trip.
        StoragePath(output_dir).mkdirs()
    else:
        output_dir = os.path.dirname(path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)


@contextmanager
def _open_write_stream(fs, resolved_path: str, output_path: str):
    """Open a binary write stream with compression inferred from ``output_path``."""
    if output_path.endswith((".zst", ".zstd")):
        cctx = zstd.ZstdCompressor(level=2, threads=1)
        with fs.open(resolved_path, "wb", block_size=_WRITE_BLOCK_SIZE) as raw_f:
            with cctx.stream_writer(raw_f) as f:
                yield f
    elif output_path.endswith(".gz"):
        with fs.open(resolved_path, "wb", block_size=_WRITE_BLOCK_SIZE, compression="gzip") as f:
            yield f
    elif output_path.endswith(".xz"):
        with fs.open(resolved_path, "wb", block_size=_WRITE_BLOCK_SIZE, compression="xz") as f:
            yield f
    else:
        with fs.open(resolved_path, "wb", block_size=_WRITE_BLOCK_SIZE) as f:
            yield f


def write_jsonl_file(records: Iterable, output_path: str) -> dict:
    """Write records to a JSONL file with automatic compression."""
    ensure_parent_dir(output_path)

    count = 0
    encoder = msgspec.json.Encoder()

    with atomic_rename(output_path) as temp_path:
        fs, resolved_temp = url_to_fs(temp_path)
        with _open_write_stream(fs, resolved_temp, output_path) as f:
            for record in records:
                f.write(encoder.encode(record) + b"\n")
                count += 1
                counters.pipeline.update_counter(counters.RECORDS_OUT, 1)

    return {"path": output_path, "count": count}


def infer_arrow_schema(records: list[dict[str, Any]]) -> pa.Schema:
    """Infer a PyArrow schema from every field in a batch of record dicts."""
    if not records:
        return pa.schema([])
    schema = pa.schema(pa.array(records).type)
    order = list(dict.fromkeys(key for record in records for key in record))
    return pa.schema([schema.field(name) for name in order])


def _utc_type(data_type: pa.DataType) -> pa.DataType:
    """Replace every non-UTC timezone in *data_type* with ``UTC``."""
    if pa.types.is_timestamp(data_type):
        if data_type.tz and data_type.tz != "UTC":
            return pa.timestamp(data_type.unit, "UTC")
        return data_type
    if pa.types.is_struct(data_type):
        return pa.struct([field.with_type(_utc_type(field.type)) for field in data_type])
    if pa.types.is_list(data_type):
        return pa.list_(data_type.value_field.with_type(_utc_type(data_type.value_type)))
    if pa.types.is_large_list(data_type):
        return pa.large_list(data_type.value_field.with_type(_utc_type(data_type.value_type)))
    if pa.types.is_fixed_size_list(data_type):
        return pa.list_(data_type.value_field.with_type(_utc_type(data_type.value_type)), data_type.list_size)
    if pa.types.is_map(data_type):
        return pa.map_(_utc_type(data_type.key_type), _utc_type(data_type.item_type))
    return data_type


def _utc_schema(schema: pa.Schema) -> pa.Schema:
    """Return *schema* with all non-UTC timezone-aware timestamps normalized to ``UTC``."""
    normalized = pa.schema([field.with_type(_utc_type(field.type)) for field in schema])
    return schema if normalized.equals(schema) else normalized


def _rows_to_table(dicts: list[dict[str, Any]]) -> pa.Table:
    """Convert row dicts to a Table in one Arrow pass, keeping all top-level and nested keys."""
    return pa.Table.from_batches([pa.RecordBatch.from_struct_array(pa.array(dicts))])


def _build_explicit_table(dicts: list[dict[str, Any]], schema: pa.Schema) -> pa.Table:
    """Convert *dicts* under an explicit caller *schema*, rejecting mismatches and extra top-level keys."""

    def _raise_mismatch(reason: object, cause: Exception | None = None) -> NoReturn:
        actual_schema = infer_arrow_schema(dicts)
        raise pa.ArrowInvalid(
            f"Schema mismatch converting batch to Arrow: {reason}\n"
            f"Expected schema (explicitly provided by caller):\n{schema}\n"
            f"Got schema:\n{actual_schema}"
        ) from cause

    try:
        table = pa.Table.from_pylist(dicts, schema=schema)
    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError) as e:
        _raise_mismatch(e, cause=e)
    extra_keys = {k for d in dicts for k in d.keys()} - set(schema.names)
    if extra_keys:
        _raise_mismatch(f"extra top-level keys not in schema: {sorted(extra_keys)}")
    return table


def _reconcile_inferred_chunks(
    chunks: list[pa.Table],
    fixed_schema: pa.Schema | None,
    column_order: list[str] | None = None,
) -> pa.Table:
    """Unify schema-free chunks into one table, enforcing *fixed_schema* once the file schema is locked."""
    utc_schemas: dict[pa.Schema, pa.Schema] = {}
    normalized: list[pa.Table] = []
    for chunk in chunks:
        target = utc_schemas.get(chunk.schema)
        if target is None:
            target = _utc_schema(chunk.schema)
            utc_schemas[chunk.schema] = target
        normalized.append(chunk if target is chunk.schema else chunk.cast(target))

    tables = [fixed_schema.empty_table(), *normalized] if fixed_schema is not None else normalized
    try:
        table = pa.concat_tables(tables, promote_options="default")
    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError) as e:
        if fixed_schema is not None:
            raise pa.ArrowInvalid(
                f"Schema mismatch after first flush (file schema is already fixed): {e}\n"
                f"Expected schema (inferred from first flush):\n{fixed_schema}"
            ) from e
        raise

    if fixed_schema is not None and not table.schema.equals(fixed_schema):
        raise pa.ArrowInvalid(
            "Schema widened after first flush (file schema is already fixed).\n"
            f"Expected schema (inferred from first flush):\n{fixed_schema}\n"
            f"Got schema:\n{table.schema}"
        )
    if fixed_schema is None and column_order is not None:
        table = table.select(column_order)
    return table


def batchify(batch: Iterable, n: int = 1024) -> Iterable:
    iterator = iter(batch)
    while batch := tuple(itertools.islice(iterator, n)):
        yield batch


def _accumulate_row_tables(
    records: Iterable,
    *,
    schema: pa.Schema | None = None,
    target_bytes: int = DEFAULT_TARGET_BUFFER_BYTES,
) -> Iterable[pa.Table]:
    """Yield PyArrow tables of approximately ``target_bytes`` each.

    With an explicit ``schema``, mismatches and unexpected top-level keys raise
    :class:`pa.ArrowInvalid`.

    With ``schema=None``, the schema is inferred across all rows buffered before
    the first flush — merging late top-level and nested struct keys, widening
    ``null`` columns, normalizing timezone-aware timestamps to ``UTC``, and
    rejecting cross-batch type mismatches. Flush 1 locks the file schema; later
    flushes fill missing optional fields against it and raise
    :class:`pa.ArrowInvalid` on any widening or conflict.
    """
    chunks: list[pa.Table] = []
    bytesize = 0
    convert: Callable | None = None
    fixed_schema: pa.Schema | None = None
    seen_columns: dict[str, None] = {}

    def _flush() -> pa.Table:
        nonlocal fixed_schema
        if schema is not None:
            return pa.concat_tables(chunks)
        column_order = list(seen_columns) if fixed_schema is None else None
        table = _reconcile_inferred_chunks(chunks, fixed_schema, column_order=column_order)
        if fixed_schema is None:
            fixed_schema = table.schema
            seen_columns.clear()
        return table

    for micro_batch in batchify(records, n=_MICRO_BATCH_SIZE):
        if any(isinstance(record, pa.RecordBatch) for record in micro_batch):
            raise TypeError("A writer input stream cannot mix row records and pyarrow.RecordBatch objects")
        if convert is None:
            convert = asdict if is_dataclass(micro_batch[0]) else (lambda x: x)
        dicts = [convert(r) for r in micro_batch]
        if schema is not None:
            table = _build_explicit_table(dicts, schema)
        else:
            if fixed_schema is None:
                for record in dicts:
                    seen_columns.update(dict.fromkeys(record))
            table = _rows_to_table(dicts)
        chunks.append(table)
        bytesize += table.nbytes
        if bytesize >= target_bytes:
            yield _flush()
            chunks = []
            bytesize = 0

    if chunks:
        yield _flush()


def _accumulate_record_batch_tables(
    batches: Iterable,
    *,
    schema: pa.Schema | None,
    target_bytes: int,
) -> Iterable[pa.Table]:
    """Yield tables from a schema-stable stream of RecordBatches."""
    expected_schema = schema
    schema_origin = "explicitly provided by caller" if schema is not None else "inferred from first RecordBatch"
    chunks: list[pa.RecordBatch] = []
    bytesize = 0

    for batch in batches:
        if not isinstance(batch, pa.RecordBatch):
            raise TypeError("A writer input stream cannot mix pyarrow.RecordBatch objects and row records")
        if expected_schema is None:
            expected_schema = batch.schema
        elif not expected_schema.equals(batch.schema, check_metadata=True):
            raise pa.ArrowInvalid(
                "RecordBatch schema mismatch writing Arrow batches:\n"
                f"Expected schema ({schema_origin}):\n{expected_schema}\n"
                f"Got schema:\n{batch.schema}"
            )

        chunks.append(batch)
        bytesize += batch.nbytes
        if bytesize >= target_bytes:
            assert expected_schema is not None
            yield pa.Table.from_batches(chunks, schema=expected_schema)
            chunks = []
            bytesize = 0

    if chunks:
        assert expected_schema is not None
        yield pa.Table.from_batches(chunks, schema=expected_schema)


def _accumulate_tables(
    records: Iterable,
    *,
    schema: pa.Schema | None = None,
    target_bytes: int = DEFAULT_TARGET_BUFFER_BYTES,
) -> Iterable[pa.Table]:
    """Accumulate either row records or RecordBatches without mixing representations."""
    iterator = iter(records)
    try:
        first = next(iterator)
    except StopIteration:
        return

    records_with_first = itertools.chain((first,), iterator)
    if isinstance(first, pa.RecordBatch):
        yield from _accumulate_record_batch_tables(records_with_first, schema=schema, target_bytes=target_bytes)
        return
    yield from _accumulate_row_tables(records_with_first, schema=schema, target_bytes=target_bytes)


# Finite network timeouts for the native S3FileSystem, matching the bounds
# rigging's fsspec factory injects: an unbounded dead socket wedges a shard's
# upload forever instead of failing it into a retry.
_S3_NATIVE_CONNECT_TIMEOUT = 30
_S3_NATIVE_REQUEST_TIMEOUT = 120


def _s3_filesystem_kwargs() -> dict[str, str | bool | int]:
    """Translate the ambient fsspec S3 config into pyarrow S3FileSystem kwargs.

    Iris exports the store's connection settings for s3fs via ``FSSPEC_S3``
    (see ``configure_client_s3``): ``endpoint_url``, a signing region of
    ``auto`` for non-AWS endpoints, and ``addressing_style: virtual`` where
    the endpoint rejects path-style requests (CoreWeave object storage).
    Credentials come from pyarrow's own AWS credential chain, which reads
    the ``credential_process`` profile Iris names in ``AWS_CONFIG_FILE``.
    """
    conf = fsspec.config.conf.get("s3") or {}
    client_kwargs = conf.get("client_kwargs") or {}
    kwargs: dict[str, str | bool | int] = {
        "connect_timeout": _S3_NATIVE_CONNECT_TIMEOUT,
        "request_timeout": _S3_NATIVE_REQUEST_TIMEOUT,
    }
    endpoint = conf.get("endpoint_url") or client_kwargs.get("endpoint_url") or os.environ.get("AWS_ENDPOINT_URL")
    if endpoint:
        kwargs["endpoint_override"] = endpoint
    region = client_kwargs.get("region_name") or os.environ.get("AWS_REGION")
    if region:
        kwargs["region"] = region
    addressing = ((conf.get("config_kwargs") or {}).get("s3") or {}).get("addressing_style")
    if addressing == "virtual":
        kwargs["force_virtual_addressing"] = True
    return kwargs


@functools.cache
def _native_s3_filesystem(kwargs: tuple[tuple[str, str | bool | int], ...]) -> pa_fs.S3FileSystem:
    """One S3 filesystem per configuration, held for the life of the process.

    Each filesystem owns a connection pool that dies with it, so one per file
    exhausts the pod's ephemeral ports via ``TIME_WAIT`` (#8402). The retry
    strategy is explicit because pyarrow otherwise uses the AWS C++ SDK
    default.
    """
    return pa_fs.S3FileSystem(
        retry_strategy=pa_fs.AwsStandardS3RetryStrategy(max_attempts=S3_RETRY_MAX_ATTEMPTS),
        **dict(kwargs),
    )


@functools.cache
def _native_gcs_filesystem() -> pa_fs.GcsFileSystem:
    return pa_fs.GcsFileSystem()


@functools.cache
def _native_local_filesystem() -> pa_fs.LocalFileSystem:
    return pa_fs.LocalFileSystem()


def _pyarrow_filesystem(path: str) -> tuple[pa_fs.FileSystem, str] | None:
    """Resolve ``path`` to a native pyarrow ``(filesystem, path)``, or ``None``.

    Native filesystems stream writes with flat memory. Any Python file-object
    sink instead materializes each write as a ``bytes`` (one full copy of the
    largest parquet page) and buffers it whole in fsspec's ``BytesIO`` — on
    mega-document shards that transient tips workers over their memory limit.
    Returns ``None`` for protocols pyarrow cannot address (e.g. ``memory://``
    in tests); those fall back to an fsspec handle.
    """
    if "://" not in path:
        return _native_local_filesystem(), path
    if path.startswith("file://"):
        return _native_local_filesystem(), path[len("file://") :]
    if path.startswith("gs://"):
        return _native_gcs_filesystem(), path[len("gs://") :]
    if path.startswith("s3://"):
        return _native_s3_filesystem(tuple(sorted(_s3_filesystem_kwargs().items()))), path[len("s3://") :]
    return None


@contextmanager
def parquet_sink(temp_path: str):
    """Yield ``(where_fd, native_fs)`` for ``pq.ParquetWriter``/``pq.write_table``.

    Prefers a native pyarrow filesystem for flat-memory streaming; falls back
    to a buffered fsspec handle (``filesystem=None``) for protocols pyarrow
    cannot address. The native filesystem carries the S3-compatible endpoint's
    virtual-host addressing (``force_virtual_addressing``), which pyarrow cannot
    infer from a bare ``s3://`` URI — required for CoreWeave object storage.
    """
    native = _pyarrow_filesystem(temp_path)
    if native is not None:
        yield native[1], native[0]
        return
    fs, resolved_temp = url_to_fs(temp_path)
    with fs.open(resolved_temp, "wb", block_size=_WRITE_BLOCK_SIZE) as f:
        yield f, None


def write_parquet_file(
    records: Iterable,
    output_path: str,
    *,
    schema: pa.Schema | None = None,
    target_buffer_bytes: int = DEFAULT_TARGET_BUFFER_BYTES,
) -> dict:
    """Write records to a Parquet file.

    Args:
        records: Row records or ``pyarrow.RecordBatch`` objects to write. One
            stream cannot mix the two representations.
        output_path: Path to output file
        schema: PyArrow schema. If None, it is inferred from the records
            buffered before the first flush; a field or type change that
            appears after that flush raises, since the file schema is fixed.
        target_buffer_bytes: Target buffer size in bytes for accumulating records
            before flushing to the writer.

    Returns:
        Dict with metadata: {"path": output_path, "count": num_records}
    """
    ensure_parent_dir(output_path)
    count = 0

    with atomic_rename(output_path) as temp_path:
        with parquet_sink(temp_path) as (where_fd, native_fs):
            writer: pq.ParquetWriter | None = None
            try:
                for table in _accumulate_tables(records, schema=schema, target_bytes=target_buffer_bytes):
                    if writer is None:
                        writer = pq.ParquetWriter(
                            where_fd,
                            table.schema,
                            filesystem=native_fs,
                            compression=_PARQUET_COMPRESSION,
                            compression_level=_PARQUET_COMPRESSION_LEVEL,
                            write_page_index=_PARQUET_WRITE_PAGE_INDEX,
                            max_rows_per_page=_PARQUET_MAX_ROWS_PER_PAGE,
                        )
                    writer.write_table(table)
                    count += len(table)
                    counters.pipeline.update_counter(counters.RECORDS_OUT, len(table))
            finally:
                if writer is not None:
                    writer.close()

            if writer is None:
                actual_schema = schema or pa.schema([])
                pq.write_table(
                    pa.Table.from_pylist([], schema=actual_schema),
                    where_fd,
                    filesystem=native_fs,
                    compression=_PARQUET_COMPRESSION,
                    compression_level=_PARQUET_COMPRESSION_LEVEL,
                    write_page_index=_PARQUET_WRITE_PAGE_INDEX,
                    max_rows_per_page=_PARQUET_MAX_ROWS_PER_PAGE,
                )

    return {"path": output_path, "count": count}


def write_vortex_file(
    records: Iterable,
    output_path: str,
    *,
    schema: pa.Schema | None = None,
    target_buffer_bytes: int = DEFAULT_TARGET_BUFFER_BYTES,
) -> dict:
    """Write records to a Vortex file using streaming writes.

    Args:
        records: Row records or ``pyarrow.RecordBatch`` objects to write. One
            stream cannot mix the two representations.
        output_path: Path to output .vortex file
        schema: PyArrow schema. If None, it is inferred from the records
            buffered before the first flush; a field or type change that
            appears after that flush raises, since the file schema is fixed.
        target_buffer_bytes: Target buffer size in bytes for accumulating records
            before flushing to the writer.

    Returns:
        Dict with metadata: {"path": output_path, "count": num_records}
    """
    ensure_parent_dir(output_path)

    table_iter = _accumulate_tables(records, schema=schema, target_bytes=target_buffer_bytes)
    first_table = next(table_iter, None)

    if first_table is None:
        actual_schema = schema or pa.schema([])
        empty_table = pa.Table.from_pylist([], schema=actual_schema)
        with atomic_rename(output_path) as temp_path:
            vortex.io.write(empty_table, temp_path)
        return {"path": output_path, "count": 0}

    actual_schema = first_table.schema
    dtype = vortex.DType.from_arrow(actual_schema, non_nullable=True)
    count = 0

    def _array_batches():
        nonlocal count
        count += len(first_table)
        counters.pipeline.update_counter(counters.RECORDS_OUT, len(first_table))
        yield vortex.Array.from_arrow(first_table)
        for table in table_iter:
            count += len(table)
            counters.pipeline.update_counter(counters.RECORDS_OUT, len(table))
            yield vortex.Array.from_arrow(table)

    array_iter = vortex.ArrayIterator.from_iter(dtype, _array_batches())

    with atomic_rename(output_path) as temp_path:
        vortex.io.write(array_iter, temp_path)

    return {"path": output_path, "count": count}


_SENTINEL = object()


class WriterAbortedError(Exception):
    """Raised into a ``ThreadedBatchWriter`` write function when the producer failed."""


def _queue_iterable(q: queue.Queue, aborted: threading.Event) -> Iterable:
    """Yield items from a bounded queue until the sentinel is received.

    Designed for use with ``ThreadedBatchWriter``: the background thread passes
    this iterable to a writer function so the writer can consume items naturally
    as they arrive through the queue. Once ``aborted`` is set, the next read raises
    instead of ending the stream, so the writer function does not finalize (for
    example, commit an ``atomic_rename``) a partial output.
    """
    while True:
        item = q.get()
        if aborted.is_set():
            raise WriterAbortedError("producer failed; partial output discarded")
        if item is _SENTINEL:
            return
        yield item


class ThreadedBatchWriter:
    """Offloads batch writes to a background thread so the producer isn't blocked on IO.

    Uses a bounded queue for backpressure: the producer blocks when the writer
    falls behind, preventing unbounded memory growth.

    The ``write_fn`` receives an iterable that yields submitted items from the
    internal queue, allowing the writer to consume items as a natural stream
    rather than via per-item callbacks.

    When the ``with`` block raises, the stream is aborted: ``write_fn``'s next read
    raises :class:`WriterAbortedError`, so a write function such as
    :func:`write_parquet_file` discards its temporary file instead of committing
    a partial output.
    """

    def __init__(self, write_fn: Callable[[Iterable], None], maxsize: int = 128):
        self._write_fn = write_fn
        self._queue_maxsize = maxsize
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._error: BaseException | None = None
        self._aborted = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="ZephyrWriter")
        self._thread.start()

    def _run(self) -> None:
        try:
            self._write_fn(_queue_iterable(self._queue, self._aborted))
        except Exception as e:
            self._error = e

    def submit(self, batch: Any) -> None:
        """Enqueue *batch* for writing. Raises if the background thread failed."""
        # Poll so we detect background-thread failures even when the queue is
        # full (a plain ``put`` would block forever if the consumer died).
        while True:
            if self._error is not None:
                raise self._error
            try:
                self._queue.put(batch, timeout=1.0)
                return
            except queue.Full:
                logger.warning(f"ThreadedBatchWriter queue is full (size={self._queue_maxsize}), waiting ...")
                continue

    def close(self) -> None:
        """Wait for all pending writes and propagate any error."""
        # Poll like ``submit``: a plain ``put`` blocks forever when the queue is
        # full and the writer thread has already exited.
        while self._thread.is_alive():
            try:
                self._queue.put(_SENTINEL, timeout=1.0)
                break
            except queue.Full:
                continue
        self._thread.join()
        if self._error is not None:
            raise self._error

    def __enter__(self) -> "ThreadedBatchWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if exc_type is not None:
            # Abort, not end, the stream: the write function must not finalize a
            # partial output. The sentinel only wakes a thread blocked on an empty
            # queue; a full queue gives the thread an item to read, so it sees the
            # abort without it. Do not block the caller on the thread.
            self._aborted.set()
            try:
                self._queue.put_nowait(_SENTINEL)
            except queue.Full:
                pass
            self._thread.join(timeout=5.0)
            return False
        self.close()
        return False


def write_binary_file(records: Iterable[bytes], output_path: str) -> dict:
    """Write binary records to a file."""
    ensure_parent_dir(output_path)

    count = 0
    with atomic_rename(output_path) as temp_path:
        # url_to_fs + fs.open so block_size reaches the file opener (AbstractBufferedFile),
        # not the S3 filesystem constructor (which rejects it) — see readers.open_file.
        fs, resolved_temp = url_to_fs(temp_path)
        with fs.open(resolved_temp, "wb", block_size=_WRITE_BLOCK_SIZE) as f:
            for record in records:
                f.write(record)
                count += 1
                counters.pipeline.update_counter(counters.RECORDS_OUT, 1)

    return {"path": output_path, "count": count}
