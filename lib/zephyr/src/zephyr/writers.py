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
from typing import Any

import fsspec
import msgspec
import pyarrow as pa
import pyarrow.parquet as pq
import vortex
import zstandard as zstd
from pyarrow import fs as pa_fs
from rigging.filesystem.atomic import atomic_rename
from rigging.filesystem.factory import open_url, url_to_fs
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

# Fixed batch size for Levanter cache writes (2^14).
_LEVANTER_BATCH_SIZE = 16384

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
    fields = dict.fromkeys(key for record in records for key in record)
    rows = [{key: record.get(key) for key in fields} for record in records]
    return pa.Table.from_pylist(rows).schema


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

    Converts records to PyArrow in micro-batches of ``_MICRO_BATCH_SIZE``,
    tracks byte size incrementally, and yields a single ``concat_tables``
    result each time the threshold is reached.

    When the caller did not pass an explicit schema, the schema is inferred
    from the first micro-batch. If a later micro-batch doesn't fit that
    schema — e.g. early rows pinned a column as ``null`` and a later row
    supplies a concrete value, or a new top-level column appears — the
    schemas are unified via :func:`pa.unify_schemas` and the batch is
    rebuilt against the widened schema. On yield, prior chunks whose
    schemas differ are reconciled via ``concat_tables(promote_options=
    "permissive")``. Genuinely incompatible schemas (e.g. ``int`` vs
    ``string`` for the same field) still raise, with both schemas shown.

    An explicit caller-provided schema is treated as a contract: mismatches
    raise without silent widening.
    """
    chunks: list[pa.Table] = []
    bytesize = 0
    convert: Callable | None = None
    schema_inferred = schema is None

    def _raise_schema_mismatch(e: Exception, dicts: list[dict[str, Any]]) -> None:
        actual_schema = infer_arrow_schema(dicts)
        origin = (
            f"inferred from first {_MICRO_BATCH_SIZE} records (no explicit schema passed)"
            if schema_inferred
            else "explicitly provided by caller"
        )
        raise pa.ArrowInvalid(
            f"Schema mismatch converting batch to Arrow: {e}\n"
            f"Expected schema ({origin}):\n{schema}\n"
            f"Got schema:\n{actual_schema}"
        ) from e

    def _build_table(dicts: list[dict[str, Any]], schema: pa.Schema) -> tuple[pa.Table, pa.Schema]:
        """Convert *dicts* to a table under *schema*, widening via ``pa.unify_schemas`` when needed.

        Returns ``(table, schema)`` where ``schema`` may be wider than the
        input. Handles two kinds of divergence: (1) ``from_pylist`` raises
        because a field's type doesn't fit, (2) ``from_pylist`` would
        silently drop extra top-level keys (new fields appearing only in
        later batches). Raises (via :func:`_raise_schema_mismatch`) when
        *schema* was explicitly provided by the caller, or when the
        divergence isn't representable as a widening (e.g. ``int`` vs
        ``string``).
        """
        mismatch_error: Exception | None = None
        try:
            table = pa.Table.from_pylist(dicts, schema=schema)
        except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError) as e:
            mismatch_error = e

        if mismatch_error is None:
            extra_keys = {k for d in dicts for k in d.keys()} - set(schema.names)
            if not extra_keys:
                return table, schema
            mismatch_error = pa.ArrowInvalid(f"extra top-level keys not in schema: {sorted(extra_keys)}")

        if not schema_inferred:
            _raise_schema_mismatch(mismatch_error, dicts)
        new_schema = infer_arrow_schema(dicts)
        try:
            widened = pa.unify_schemas([schema, new_schema])
        except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
            _raise_schema_mismatch(mismatch_error, dicts)
        return pa.Table.from_pylist(dicts, schema=widened), widened

    for micro_batch in batchify(records, n=_MICRO_BATCH_SIZE):
        if any(isinstance(record, pa.RecordBatch) for record in micro_batch):
            raise TypeError("A writer input stream cannot mix row records and pyarrow.RecordBatch objects")
        if convert is None:
            convert = asdict if is_dataclass(micro_batch[0]) else (lambda x: x)
        dicts = [convert(r) for r in micro_batch]
        if schema is None:
            # NOTE: _MICRO_BATCH_SIZE is small; if the initial schema turns
            # out to be narrower than the stream's true schema, we widen
            # below on the first mismatching batch.
            schema = infer_arrow_schema(dicts)

        table, schema = _build_table(dicts, schema)
        chunks.append(table)
        bytesize += table.nbytes
        if bytesize >= target_bytes:
            # ``promote_options="permissive"`` reconciles chunks whose schemas
            # widened mid-stream (e.g. a later chunk introduced a new column
            # or widened ``null`` → concrete type).
            yield pa.concat_tables(chunks, promote_options="permissive")
            chunks = []
            bytesize = 0

    if chunks:
        yield pa.concat_tables(chunks, promote_options="permissive")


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
        schema: PyArrow schema (optional, will be inferred from first batch if None)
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
        schema: PyArrow schema (optional, will be inferred from first batch if None)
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


def _get_existing_row_count(tmp_path: str, exemplar: dict[str, Any]) -> int:
    """Read the number of rows already written in a partial .tmp cache directory.

    Returns 0 if the path doesn't exist, has no data, or can't be read.
    """
    fs = fsspec.core.url_to_fs(tmp_path)[0]
    if not fs.exists(tmp_path):
        return 0
    try:
        from levanter.store.tree_store import TreeStore  # noqa: PLC0415  # optional Levanter cache reader

        store = TreeStore.open(exemplar, tmp_path, mode="r", cache_metadata=False)
        return len(store)
    except Exception:
        logger.debug("Could not read existing rows from %s, starting fresh", tmp_path, exc_info=True)
        return 0


def _promote_tmp_cache(fs, tmp_path: str, output_path: str) -> None:
    """Promote a temporary cache directory to the final output path.

    If a previous output exists, move it aside first and restore it on failure.
    """
    backup_path = None
    if fs.exists(output_path):
        backup_path = f"{output_path}.bak"
        if fs.exists(backup_path):
            fs.rm(backup_path, recursive=True)
        fs.mv(output_path, backup_path, recursive=True)

    try:
        fs.mv(tmp_path, output_path, recursive=True)
    except Exception:
        if backup_path is not None and fs.exists(backup_path):
            try:
                fs.mv(backup_path, output_path, recursive=True)
            except Exception as restore_exc:
                raise RuntimeError(
                    f"Failed to promote {tmp_path} to {output_path} and failed to restore {backup_path}"
                ) from restore_exc
        raise
    else:
        if backup_path is not None and fs.exists(backup_path):
            fs.rm(backup_path, recursive=True)


def write_levanter_cache(
    records: Iterable[dict[str, Any]],
    output_path: str,
    *,
    metadata: dict[str, Any],
    batch_size: int = _LEVANTER_BATCH_SIZE,
) -> dict:
    """Write tokenized records to Levanter cache format.

    Uses a fixed ``.tmp`` suffix (not UUID) so that partial data from a previous
    preempted write can be detected and resumed instead of starting over.

    Args:
        records: Tokenized records (iterable of dicts with array values)
        output_path: Path to output cache directory
        metadata: Metadata for the cache
        batch_size: Number of records to accumulate before flushing to disk.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    from levanter.store.cache import CacheMetadata, SerialCacheWriter  # noqa: PLC0415  # optional Levanter writer

    ensure_parent_dir(output_path)
    record_iter = iter(records)
    tmp_path = f"{output_path}.tmp"
    fs = fsspec.core.url_to_fs(output_path)[0]

    if fs.exists(output_path) and fs.exists(tmp_path):
        logger.info("Removing stale temporary cache %s because %s already exists", tmp_path, output_path)
        fs.rm(tmp_path, recursive=True)

    try:
        exemplar = next(record_iter)
    except StopIteration:
        return {"path": output_path, "count": 0}

    logger.info("write_levanter_cache: starting write to %s (batch_size=%d)", output_path, batch_size)

    existing_rows = 0 if fs.exists(output_path) else _get_existing_row_count(tmp_path, exemplar)

    count = existing_rows
    if existing_rows > 0:
        logger.info("Resuming write to %s from %d existing rows", output_path, existing_rows)
        rows_to_skip = existing_rows - 1
        skipped_rows = 0
        for _record in itertools.islice(record_iter, rows_to_skip):
            skipped_rows += 1
        if skipped_rows != rows_to_skip:
            raise ValueError(
                f"Temporary cache at {tmp_path} has {existing_rows} rows, but input has only {skipped_rows + 1} rows"
            )
        mode = "a"
        write_exemplar = False
    else:
        mode = "w"
        write_exemplar = True

    with SerialCacheWriter(
        tmp_path, exemplar, shard_name=output_path, metadata=CacheMetadata(metadata), mode=mode
    ) as writer:

        def _drain_batches(batches: Iterable) -> None:
            for batch in batches:
                writer.write_batch(batch)

        with ThreadedBatchWriter(_drain_batches) as threaded:
            if write_exemplar:
                threaded.submit([exemplar])
                count += 1
                counters.pipeline.update_counter(counters.RECORDS_OUT, 1)
            for batch in batchify(record_iter, n=batch_size):
                threaded.submit(batch)
                count += len(batch)
                counters.pipeline.update_counter(counters.RECORDS_OUT, len(batch))
                logger.info("write_levanter_cache: %s — %d records so far", output_path, count)

    logger.info("write_levanter_cache: finished %s — %d records", output_path, count)

    _promote_tmp_cache(fs, tmp_path, output_path)

    # write success sentinel
    with open_url(f"{output_path}/.success", "w") as f:
        f.write("")

    return {"path": output_path, "count": count}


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
