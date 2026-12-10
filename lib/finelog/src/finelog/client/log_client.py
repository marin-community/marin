# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import io
import logging
import sys
import threading
import time
import types
import typing
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, TypeVar

import pyarrow as pa
import pyarrow.ipc as paipc
from connectrpc.code import Code
from connectrpc.compression.gzip import GzipCompression
from connectrpc.compression.zstd import ZstdCompression
from connectrpc.errors import ConnectError
from connectrpc.interceptor import Interceptor
from pyqwest import SyncClient
from rigging.log_setup import LOG_DATEFMT, LOG_FORMAT, LevelPrefixFormatter
from rigging.timing import ExponentialBackoff, RateLimiter

from finelog.errors import (
    InvalidNamespaceError,
    NamespaceNotFoundError,
    QueryResultTooLargeError,
    SchemaConflictError,
    SchemaValidationError,
    StatsError,
)
from finelog.policy import StoragePolicy
from finelog.rpc import finelog_stats_pb2 as stats_pb2
from finelog.rpc import logging_pb2
from finelog.rpc.finelog_stats_connect import StatsServiceClientSync
from finelog.rpc.logging_connect import LogServiceClientSync
from finelog.schema import (
    IMPLICIT_SEQ_COLUMN,
    LOG_REGISTERED_SCHEMA,
    Column,
    ColumnTypeValue,
    Schema,
    schema_from_proto,
    schema_to_arrow,
    schema_to_proto,
)
from finelog.table_spec import TableSpec, TableStatus, table_status_from_proto
from finelog.types import is_retryable_error

# The identity a Table registers under; registration re-runs when it changes.
RegistrationKey = tuple[Schema, StoragePolicy, "TableSpec | None"]


class _QuietStreamHandler(logging.StreamHandler):
    # The flush thread is a daemon that outlives pytest's stderr capture (and
    # interpreter shutdown). Swallow emit failures so teardown does not
    # cascade "--- Logging error ---" tracebacks.

    def handleError(self, record: logging.LogRecord) -> None:
        pass


logger = logging.getLogger(__name__)
# RemoteLogHandler lives on the root logger and writes through this Table;
# propagating to root would re-enter the same buffer during failure storms.
logger.propagate = False
if not logger.handlers:
    _stderr_handler = _QuietStreamHandler(sys.stderr)
    _stderr_handler.setFormatter(LevelPrefixFormatter(fmt=LOG_FORMAT, datefmt=LOG_DATEFMT))
    logger.addHandler(_stderr_handler)
    if logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)


LOG_NAMESPACE = "log"
DEFAULT_FLUSH_INTERVAL = 1.0
DEFAULT_BATCH_ROWS = 10_000
# Per-Table queue cap in bytes.
DEFAULT_MAX_BUFFER_BYTES = 16 * 1024 * 1024
# Bounds of one WriteRows request. The server refuses a body above 160 MiB or 1,000,000 rows, so the client
# sends at most MAX_REQUEST_BYTES of encoded rows in a request and drops a single row above that.
MAX_REQUEST_BYTES = 128 * 1024 * 1024
MAX_REQUEST_ROWS = 1_000_000
# The flush thread takes the rows of one request by their estimated size, which counts one byte for each
# character of a string and 8 bytes for any other value. The server acknowledges a request below its 100 MiB
# segment size about once each second for a table, so a table sends about this much each second. A larger
# target sends faster, and the producer then holds a larger encoded copy of the rows for each request.
SEND_TARGET_BYTES = 32 * 1024 * 1024

_FINELOG_ZSTD_LEVEL = 1
_SEND_COMPRESSION = ZstdCompression(level=_FINELOG_ZSTD_LEVEL)
_ACCEPT_COMPRESSIONS = (_SEND_COMPRESSION, GzipCompression())

_BACKOFF_INITIAL = 0.5
_BACKOFF_MAX = 30.0
_OVERFLOW_LOG_INTERVAL = 5.0


class FlushResult(StrEnum):
    """Whether the rows a flush waited on reached the server.

    Only ``SUCCEEDED`` means they were recorded. ``DROPPED`` means the server
    refused a batch or the client buffer overflowed, and those rows are gone.
    ``TIMEOUT`` leaves it open: the queue had not drained yet and the flush
    thread may still deliver them.
    """

    SUCCEEDED = "succeeded"
    TIMEOUT = "timeout"
    DROPPED = "dropped"


@dataclass(frozen=True)
class NamespaceInfo:
    """Registered namespace schema and current storage statistics."""

    namespace: str
    schema: Schema
    row_count: int
    byte_size: int
    min_seq: int
    max_seq: int
    segment_count: int
    storage_policy: StoragePolicy
    # Segments at each compaction level, index 0 being L0. Empty from a server
    # that predates the field.
    segment_count_by_level: tuple[int, ...] = ()


def _format_exc_summary(exc: BaseException) -> str:
    if isinstance(exc, ConnectError):
        # The server detail (e.g. "column \"ts\": nullable mismatch
        # registered=true requested=false") is the whole point of the log —
        # without it a FAILED_PRECONDITION is undiagnosable. Keep the code too
        # so the retryable classification stays legible.
        detail = exc.message.strip()
        if detail:
            return f"{type(exc).__name__}({exc.code.name}: {detail})"
        return f"{type(exc).__name__}({exc.code.name})"
    return f"{type(exc).__name__}: {exc}"


_PRIMITIVE_TYPE_MAP: dict[Any, ColumnTypeValue] = {
    str: stats_pb2.COLUMN_TYPE_STRING,
    int: stats_pb2.COLUMN_TYPE_INT64,
    float: stats_pb2.COLUMN_TYPE_FLOAT64,
    bool: stats_pb2.COLUMN_TYPE_BOOL,
    bytes: stats_pb2.COLUMN_TYPE_BYTES,
    datetime: stats_pb2.COLUMN_TYPE_TIMESTAMP_MS,
}

# Human-readable list of the dataclass field types finelog can infer a column
# from, for the unsupported-type error message.
_SUPPORTED_FIELD_TYPES = "str, int, float, bool, bytes, datetime, dict[str, str], list[float], list[int]"


def _column_type_for_annotation(inner: Any) -> ColumnTypeValue | None:
    """Resolve a non-``Optional`` field annotation to a ``ColumnType``.

    Returns ``None`` for an unsupported annotation. ``dict[str, str]`` infers to
    ``COLUMN_TYPE_MAP`` (a native ``Map<Utf8,Utf8>`` column); every other
    supported field is a bare primitive class in ``_PRIMITIVE_TYPE_MAP``.
    """
    primitive = _PRIMITIVE_TYPE_MAP.get(inner)
    if primitive is not None:
        return primitive
    if typing.get_origin(inner) is dict and typing.get_args(inner) == (str, str):
        return stats_pb2.COLUMN_TYPE_MAP
    if typing.get_origin(inner) is list:
        element_type = typing.get_args(inner)
        if element_type == (float,):
            return stats_pb2.COLUMN_TYPE_FLOAT64_LIST
        if element_type == (int,):
            return stats_pb2.COLUMN_TYPE_INT64_LIST
    return None


def _strip_optional(annotation: Any) -> tuple[Any, bool]:
    """Return ``(inner, nullable)`` for ``T | None`` annotations.

    Multi-arm unions other than ``T | None`` are not supported.
    """
    origin = typing.get_origin(annotation)
    if origin is typing.Union or _is_pep604_union(annotation):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        nullable = len(args) != len(typing.get_args(annotation))
        if nullable and len(args) == 1:
            return args[0], True
        if not nullable:
            return annotation, False
        raise SchemaValidationError(f"unsupported union annotation: {annotation!r}")
    return annotation, False


def _is_pep604_union(annotation: Any) -> bool:
    return isinstance(annotation, types.UnionType)


def schema_from_dataclass(cls: type) -> Schema:
    """Infer a :class:`Schema` from a dataclass class.

    The inferred ``key_column`` is taken from a ``ClassVar[str]`` named
    ``key_column`` if present, otherwise empty (the server falls back to the
    implicit ``timestamp_ms`` rule).
    """
    if not dataclasses.is_dataclass(cls):
        raise SchemaValidationError(f"{cls!r} is not a dataclass")
    columns: list[Column] = []
    type_hints = typing.get_type_hints(cls, include_extras=False)
    for field in dataclasses.fields(cls):
        if field.name == IMPLICIT_SEQ_COLUMN:
            raise SchemaValidationError(
                f"dataclass {cls.__name__}: field {field.name!r} is reserved " f"(server-assigned implicit column)"
            )
        annotation = type_hints.get(field.name, field.type)
        # Every column is registered nullable regardless of whether the field is
        # declared Optional. Finelog adopts compacted segments as all-nullable
        # (DuckDB's COPY drops Arrow non-nullability), so a column registered
        # non-nullable would conflict with its own adopted schema after a catalog
        # rebuild and wedge all writes. _strip_optional still runs to unwrap the
        # inner type of ``T | None`` fields and to reject unsupported unions.
        inner, _nullable = _strip_optional(annotation)
        col_type = _column_type_for_annotation(inner)
        if col_type is None:
            raise SchemaValidationError(
                f"dataclass {cls.__name__}: field {field.name!r} has unsupported "
                f"type {annotation!r} (supported: {_SUPPORTED_FIELD_TYPES})"
            )
        columns.append(Column(name=field.name, type=col_type, nullable=True))
    key_column = getattr(cls, "key_column", "")
    if not isinstance(key_column, str):
        raise SchemaValidationError(
            f"dataclass {cls.__name__}: key_column ClassVar must be a str, got {type(key_column).__name__}"
        )
    return Schema(columns=tuple(columns), key_column=key_column)


@dataclass(slots=True)
class _PendingItem:
    seq: int
    payload: Any
    size_bytes: int


class Table:
    """Handle to a registered namespace.

    Owns a bounded in-memory queue (oldest-drop on overflow), a background
    flush thread, and retry/backoff with resolver invalidation on transient
    server failures. Created via :meth:`LogClient.get_table`; closing the
    LogClient drains every Table.

    Registration is deferred to the flush thread: if a ``registrar`` is given,
    it is invoked before the first send and again when the requested
    registration changes or a write reports that the namespace no longer
    exists (the same batch is retained while the table registers again). A
    failing registration is treated like any other flush failure (retried with
    backoff, or the batch dropped on a non-retryable error) and never blocks
    the caller that created the Table.
    """

    def __init__(
        self,
        *,
        namespace: str,
        schema: Schema,
        flusher: Callable[[str, pa.RecordBatch], None],
        querier: Callable[[str], pa.Table] | None = None,
        registrar: Callable[[], Schema] | None = None,
        registration_key: RegistrationKey | None = None,
        flush_interval: float = DEFAULT_FLUSH_INTERVAL,
        batch_rows: int = DEFAULT_BATCH_ROWS,
        max_buffer_bytes: int | None = None,
        max_buffer_rows: int | None = None,
        thread_name: str | None = None,
    ) -> None:
        self._namespace = namespace
        self._schema = schema
        self._arrow_schema = schema_to_arrow(schema)
        self._flusher = flusher
        self._querier = querier
        # When set, the flush thread registers before sending and repeats the
        # registration after the requested schema, policy, or TableSpec changes
        # or after WriteRows reports a missing namespace. The returned effective
        # schema controls Arrow encoding. ``None`` means the namespace is
        # already registered server-side (e.g. ``log``).
        self._registrar = registrar
        self._registration_key = registration_key
        self._registration_generation = 0
        self._registered_generation = 0 if registrar is None else -1
        self._flush_interval = flush_interval
        self._batch_rows = batch_rows
        # ``None`` is a bound that no caller set; it uses the default until a later ``get_table`` call sets it.
        self._requested_buffer_rows = max_buffer_rows
        self._requested_buffer_bytes = max_buffer_bytes
        self._max_buffer_rows = DEFAULT_BATCH_ROWS if max_buffer_rows is None else max_buffer_rows
        self._max_buffer_bytes = DEFAULT_MAX_BUFFER_BYTES if max_buffer_bytes is None else max_buffer_bytes

        self._cond = threading.Condition()
        self._queue: deque[_PendingItem] = deque()
        self._queue_bytes = 0
        self._closing = False
        self._closed = False

        self._pushed_seq = 0
        self._processed_seq = 0
        # Rows discarded without reaching the server since the last flush.
        self._dropped_since_flush = 0

        self._overflow_dropped_pending = 0
        self._overflow_log_limiter = RateLimiter(interval_seconds=_OVERFLOW_LOG_INTERVAL)
        self._backoff = ExponentialBackoff(initial=_BACKOFF_INITIAL, maximum=_BACKOFF_MAX, factor=2.0)

        self._thread = threading.Thread(
            target=self._run,
            name=thread_name or f"finelog-table-{namespace}",
            daemon=True,
        )
        self._thread.start()

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def schema(self) -> Schema:
        return self._schema

    def write(self, rows: Iterable[Any]) -> None:
        """Buffer ``rows`` for write. Never blocks the caller.

        Caller-side cost is a cheap byte estimate per row plus an enqueue —
        Arrow construction is deferred to the bg flush thread so a single
        producer batch is encoded once instead of once per row.
        """
        rows_list = list(rows)
        if not rows_list:
            return
        sizes = [_estimate_row_size(row, self._schema.columns) for row in rows_list]
        with self._cond:
            if self._closing or self._closed:
                raise RuntimeError(f"Table({self._namespace}) is closed")
            for row, size in zip(rows_list, sizes, strict=True):
                self._pushed_seq += 1
                self._queue.append(_PendingItem(self._pushed_seq, row, size))
                self._queue_bytes += size
            self._trim_oldest_locked()
            if len(self._queue) >= self._batch_rows or self._queue_bytes >= self._max_buffer_bytes:
                self._cond.notify_all()

    def query(self, sql: str, *, max_rows: int = 100_000) -> pa.Table:
        """Run Postgres-flavored SQL against the stats service.

        Reference namespaces by name in the FROM clause (e.g.
        ``FROM "iris.worker"``). Raises :class:`QueryResultTooLargeError`
        if the row count exceeds ``max_rows``.
        """
        if self._querier is None:
            raise StatsError(f"Table({self._namespace}) has no query path (log namespace?)")
        result = self._querier(sql)
        if result.num_rows > max_rows:
            raise QueryResultTooLargeError(
                f"query returned {result.num_rows} rows, exceeds max_rows={max_rows} "
                f"(add a LIMIT or pass a higher max_rows)"
            )
        return result

    def flush(self, timeout: float | None = None) -> FlushResult:
        """Block until rows enqueued before this call have been handled.

        Reports ``DROPPED`` when any row written since the previous flush was
        discarded instead of sent, and clears that state so the next flush
        answers for its own rows.
        """
        with self._cond:
            target = self._pushed_seq
            if target == 0 or self._processed_seq >= target:
                return self._settle_locked()
            self._cond.notify_all()
            deadline = (time.monotonic() + timeout) if timeout is not None else None
            while self._processed_seq < target:
                if self._closed:
                    return self._settle_locked() if self._processed_seq >= target else FlushResult.TIMEOUT
                if deadline is None:
                    self._cond.wait(timeout=1.0)
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return FlushResult.TIMEOUT
                    self._cond.wait(timeout=remaining)
            return self._settle_locked()

    def _settle_locked(self) -> FlushResult:
        """The verdict for a drained queue, consuming the drop count."""
        if self._dropped_since_flush == 0:
            return FlushResult.SUCCEEDED
        self._dropped_since_flush = 0
        return FlushResult.DROPPED

    def close(self) -> None:
        """Stop the flush thread after one best-effort drain."""
        with self._cond:
            if self._closed:
                return
            self._closing = True
            self._cond.notify_all()
        self._thread.join(timeout=max(self._flush_interval * 2, 10.0))
        with self._cond:
            if self._processed_seq < self._pushed_seq:
                logger.warning(
                    "Table(%s) close() timed out before draining %d pending row(s); they were not sent",
                    self._namespace,
                    self._pushed_seq - self._processed_seq,
                )
            self._closed = True
            self._cond.notify_all()

    def _trim_oldest_locked(self) -> None:
        dropped = 0
        max_dropped_seq = 0
        while len(self._queue) > self._max_buffer_rows or self._queue_bytes > self._max_buffer_bytes:
            if not self._queue:
                break
            item = self._queue.popleft()
            self._queue_bytes -= item.size_bytes
            if item.seq > max_dropped_seq:
                max_dropped_seq = item.seq
            dropped += 1
        if dropped:
            self._dropped_since_flush += dropped
            self._overflow_dropped_pending += dropped
            if self._overflow_log_limiter.should_run():
                logger.warning(
                    "Table(%s) buffer overflow: dropped %d oldest rows (rows=%d/%d, bytes=%d/%d)",
                    self._namespace,
                    self._overflow_dropped_pending,
                    len(self._queue),
                    self._max_buffer_rows,
                    self._queue_bytes,
                    self._max_buffer_bytes,
                )
                self._overflow_dropped_pending = 0
            if max_dropped_seq > self._processed_seq:
                self._processed_seq = max_dropped_seq
                self._cond.notify_all()

    def _take_request_locked(self) -> list[_PendingItem]:
        """Take the rows of the next request from the head of the queue.

        The rows that stay keep their place under the buffer bounds and count as pending in ``flush`` and
        ``close``.
        """
        items: list[_PendingItem] = []
        size = 0
        while self._queue and len(items) < MAX_REQUEST_ROWS:
            item = self._queue[0]
            # A row above the target goes out alone.
            if items and size + item.size_bytes > SEND_TARGET_BYTES:
                break
            items.append(self._queue.popleft())
            size += item.size_bytes
        self._queue_bytes -= size
        return items

    def _rebuffer_at_head_locked(self, items: list[_PendingItem]) -> None:
        for item in reversed(items):
            self._queue.appendleft(item)
            self._queue_bytes += item.size_bytes
        self._trim_oldest_locked()

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._closing and not self._queue:
                    self._cond.wait(timeout=self._flush_interval)
                # After ``close`` gave up on the drain, the caller can close the transport of the requests.
                if not self._queue or self._closed:
                    return
                items = self._take_request_locked()

            sent_max_seq, unsent, dropped = self._send(items)
            with self._cond:
                self._dropped_since_flush += dropped
                if sent_max_seq > self._processed_seq:
                    self._processed_seq = sent_max_seq
                    self._cond.notify_all()
            if not unsent:
                self._backoff.reset()
                continue

            with self._cond:
                if self._closing:
                    if unsent[-1].seq > self._processed_seq:
                        self._processed_seq = unsent[-1].seq
                        self._cond.notify_all()
                    return
                self._rebuffer_at_head_locked(unsent)
            deadline = time.monotonic() + self._backoff.next_interval()
            with self._cond:
                while not self._closing:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(timeout=remaining)

    def _send(self, items: list[_PendingItem]) -> tuple[int, list[_PendingItem], int]:
        """Send ``items`` in one request via the flusher. Returns ``(max_sent_seq, unsent, dropped)``.

        Builds the request's RecordBatch in one pass on the bg thread, amortizing Arrow construction across
        the rows rather than per-row at write time.
        """
        try:
            self._ensure_registered()
            batch = _rows_to_record_batch([item.payload for item in items], self._arrow_schema, self._schema)
            if batch.nbytes > MAX_REQUEST_BYTES:
                # The estimate counted too little for these rows, as it does for bytes, list and map values.
                return self._send_halves(items, batch.nbytes)
            self._flusher(self._namespace, batch)
        except Exception as exc:
            namespace_missing = self._registrar is not None and (
                isinstance(exc, NamespaceNotFoundError) or (isinstance(exc, ConnectError) and exc.code == Code.NOT_FOUND)
            )
            if namespace_missing:
                # Force _ensure_registered to run again before the retry.
                with self._cond:
                    self._registered_generation = -1
            retryable = (
                namespace_missing or is_retryable_error(exc) or isinstance(exc, (ConnectionError, OSError, TimeoutError))
            )
            summary = _format_exc_summary(exc)
            logger.warning(
                "Table(%s) send failure (%d rows, retryable=%s): %s",
                self._namespace,
                len(items),
                retryable,
                summary,
            )
            if not retryable:
                # Non-retryable failures drop the batch; rebuffering would
                # back up the queue indefinitely.
                return items[-1].seq, [], len(items)
            return 0, items, 0
        return items[-1].seq, [], 0

    def _send_halves(self, items: list[_PendingItem], encoded_bytes: int) -> tuple[int, list[_PendingItem], int]:
        """Send rows that encode above ``MAX_REQUEST_BYTES`` as two requests, each halved again if needed."""
        if len(items) == 1:
            # The server refuses this row, or fails it with a retryable error that would hold the rows behind it.
            logger.warning(
                "Table(%s) dropped a row of %d encoded bytes, above the request bound", self._namespace, encoded_bytes
            )
            return items[0].seq, [], 1
        middle = len(items) // 2
        sent_seq, unsent, dropped = self._send(items[:middle])
        if unsent:
            return sent_seq, unsent + items[middle:], dropped
        later_seq, unsent, later_dropped = self._send(items[middle:])
        return max(sent_seq, later_seq), unsent, dropped + later_dropped

    def _update_buffer_bounds(self, max_buffer_rows: int | None, max_buffer_bytes: int | None) -> None:
        """Apply the bounds of another ``get_table`` call: ``None`` keeps a bound, and a bound set twice must agree."""
        with self._cond:
            rows = _agreed_bound(self._namespace, "max_buffer_rows", self._requested_buffer_rows, max_buffer_rows)
            size = _agreed_bound(self._namespace, "max_buffer_bytes", self._requested_buffer_bytes, max_buffer_bytes)
            self._requested_buffer_rows = rows
            self._requested_buffer_bytes = size
            self._max_buffer_rows = DEFAULT_BATCH_ROWS if rows is None else rows
            self._max_buffer_bytes = DEFAULT_MAX_BUFFER_BYTES if size is None else size
            self._trim_oldest_locked()

    def _update_registration(self, registration_key: RegistrationKey, registrar: Callable[[], Schema]) -> None:
        """Schedule a changed registration before this handle's next send."""
        with self._cond:
            if self._closing or self._closed:
                raise RuntimeError(f"Table({self._namespace}) is closed")
            if registration_key == self._registration_key:
                return
            self._registration_key = registration_key
            self._registrar = registrar
            self._registration_generation += 1
            self._cond.notify_all()

    def _ensure_registered(self) -> None:
        """Register the namespace whenever the registration generation has
        advanced past the last registered one, adopting its effective schema.

        Runs on the flush thread only, so the (re)assignment of ``_schema`` /
        ``_arrow_schema`` does not race the Arrow encode that follows. A raised
        exception propagates to :meth:`_send`, which treats it as a flush
        failure.
        """
        while True:
            with self._cond:
                generation = self._registration_generation
                if self._registered_generation == generation:
                    return
                registrar = self._registrar
            assert registrar is not None
            effective = registrar()
            with self._cond:
                if generation != self._registration_generation:
                    continue
                self._schema = effective
                self._arrow_schema = schema_to_arrow(effective)
                self._registered_generation = generation
                return


_ClientT = TypeVar("_ClientT")
_ResponseT = TypeVar("_ResponseT")


class LogClient:
    """Domain client for the finelog process.

    Construct with :meth:`connect`. ``close()`` drains every open Table and
    closes the underlying RPC connections; subsequent writes raise.
    """

    def __init__(
        self,
        *,
        server_url: str,
        resolver: Callable[[str], str] | None = None,
        timeout_ms: int = 10_000,
        interceptors: Iterable[Interceptor] = (),
        http_client_factory: Callable[[str], SyncClient | None] | None = None,
    ) -> None:
        self._server_url = server_url
        self._resolver: Callable[[str], str] = resolver if resolver is not None else (lambda url: url)
        self._timeout_ms = timeout_ms
        self._interceptors = tuple(interceptors)
        self._http_client_factory = http_client_factory

        self._lock = threading.Lock()
        self._closed = False
        self._stats_client: StatsServiceClientSync | None = None
        self._log_service_client: LogServiceClientSync | None = None

        # The log namespace's Table is constructed lazily on first
        # write_batch/fetch_logs so connect() does not pay the resolver cost
        # when a caller only needs stats.
        self._tables: dict[str, Table] = {}

    @staticmethod
    def connect(
        endpoint: str | tuple[str, int],
        *,
        resolver: Callable[[str], str] | None = None,
        timeout_ms: int = 10_000,
        interceptors: Iterable[Interceptor] = (),
        http_client_factory: Callable[[str], SyncClient | None] | None = None,
    ) -> "LogClient":
        """Construct a LogClient against ``endpoint``.

        ``endpoint`` is either an HTTP URL string or a ``(host, port)``
        tuple. The optional ``resolver`` is invoked on each re-resolve so
        callers who advertise their endpoint via a registry (e.g. iris's
        ``/system/log-server``) can plug that lookup in here.
        """
        if isinstance(endpoint, tuple):
            host, port = endpoint
            server_url = f"http://{host}:{port}"
        else:
            server_url = endpoint
        return LogClient(
            server_url=server_url,
            resolver=resolver,
            timeout_ms=timeout_ms,
            interceptors=interceptors,
            http_client_factory=http_client_factory,
        )

    def close(self) -> None:
        """Drain and join every open Table, then close the RPC clients.

        Tables are drained before the client is marked closed so the bg
        flush threads can complete one final send.
        """
        with self._lock:
            if self._closed:
                return
            tables = list(self._tables.values())
            self._tables.clear()
        for tbl in tables:
            tbl.close()
        with self._lock:
            self._closed = True
            stats_client = self._stats_client
            log_service_client = self._log_service_client
            self._stats_client = None
            self._log_service_client = None
        if stats_client is not None:
            stats_client.close()
        if log_service_client is not None:
            log_service_client.close()

    def write_batch(self, key: str, messages: Sequence[logging_pb2.LogEntry]) -> None:
        """Append ``messages`` to the ``log`` namespace under ``key``."""
        if not messages:
            return
        table = self._get_log_table()
        table.write(_log_entries_to_rows(key, messages))

    def fetch_logs(self, request: logging_pb2.FetchLogsRequest) -> logging_pb2.FetchLogsResponse:
        """Read from the ``log`` namespace via ``LogService.FetchLogs``.

        Uses the purpose-built log read path (warm cached DuckDB connection,
        single-namespace scan, tail-aware short-circuit) instead of the
        general SQL ``StatsService.Query`` surface.
        """
        client = self._get_log_service_client()
        try:
            return client.fetch_logs(request)
        except ConnectError as exc:
            if is_retryable_error(exc):
                self._invalidate(_format_exc_summary(exc))
            raise _translate_connect_error(exc) from exc
        except (ConnectionError, OSError, TimeoutError) as exc:
            self._invalidate(_format_exc_summary(exc))
            raise

    def query(
        self,
        sql: str,
        *,
        max_rows: int = 100_000,
    ) -> pa.Table:
        """Run SQL through the server.

        Unlike :meth:`Table.query`, this does not require a local Table
        handle. Raises :class:`QueryResultTooLargeError` if the row count
        exceeds ``max_rows``.
        """
        result = self._stats_query(sql)
        if result.num_rows > max_rows:
            raise QueryResultTooLargeError(
                f"query returned {result.num_rows} rows, exceeds max_rows={max_rows} "
                f"(add a LIMIT or pass a higher max_rows)"
            )
        return result

    def list_namespaces(self) -> list[NamespaceInfo]:
        """Return every queryable namespace with its schema and storage statistics."""
        response = self._stats_rpc(lambda client: client.list_namespaces(stats_pb2.ListNamespacesRequest()))
        return [
            NamespaceInfo(
                namespace=info.namespace,
                schema=schema_from_proto(info.schema),
                row_count=info.row_count,
                byte_size=info.byte_size,
                min_seq=info.min_seq,
                max_seq=info.max_seq,
                segment_count=info.segment_count,
                storage_policy=StoragePolicy.from_proto(info.storage_policy),
                segment_count_by_level=tuple(info.segment_count_by_level),
            )
            for info in response.namespaces
        ]

    def get_table_schema(self, namespace: str) -> Schema:
        """Return the registered schema for ``namespace`` without creating a Table handle."""
        response = self._stats_rpc(
            lambda client: client.get_table_schema(stats_pb2.GetTableSchemaRequest(namespace=namespace))
        )
        return schema_from_proto(response.schema)

    def get_table_status(self, namespace: str) -> TableStatus:
        """Return the active and desired table-spec versions."""
        response = self._stats_rpc(
            lambda client: client.get_table_status(stats_pb2.GetTableStatusRequest(namespace=namespace))
        )
        return table_status_from_proto(response)

    def abort_table_migration(self, namespace: str) -> TableStatus:
        """Abort the current migration and restore its source version."""
        self._stats_rpc(
            lambda client: client.abort_table_migration(stats_pb2.AbortTableMigrationRequest(namespace=namespace))
        )
        return self.get_table_status(namespace)

    def flush(self, timeout: float | None = None) -> FlushResult:
        """Flush the ``log`` namespace's Table, if any. Tables from
        :meth:`get_table` are flushed through their own handles."""
        table = self._tables.get(LOG_NAMESPACE)
        if table is None:
            return FlushResult.SUCCEEDED
        return table.flush(timeout=timeout)

    def get_table(
        self,
        namespace: str,
        schema: type | Schema,
        *,
        storage_policy: StoragePolicy = StoragePolicy(),
        table_spec: TableSpec | None = None,
        max_buffer_rows: int | None = None,
        max_buffer_bytes: int | None = None,
    ) -> Table:
        """Return a Table handle for ``namespace``, registering it lazily.

        The handle is returned immediately without contacting the server: the
        ``register_table`` RPC is deferred to the Table's flush thread. It runs
        before the first send and again after the requested schema, policy, or
        TableSpec changes. A connectivity or schema failure there is handled as
        a normal flush failure (retried with backoff, or the batch dropped) and
        never propagates to this caller, so enqueueing rows does not wait for an
        unavailable finelog server.

        ``storage_policy`` is a per-namespace retention override; an
        empty policy inherits the server defaults. A non-empty policy
        on a re-register replaces the namespace's current policy
        (last-write-wins).

        ``table_spec`` opts the namespace into versioned layout management.
        The server accepts only the current version or ``current + 1``; a new
        version that changes source layout is migrated in the background.

        ``max_buffer_rows`` and ``max_buffer_bytes`` bound the rows that wait in
        the queue; past either bound the oldest rows are dropped. The rows of the
        request in flight are not counted. A producer that writes bursts larger
        than the defaults raises them. A queue larger than one request goes out
        in several requests. ``Table.close`` waits about 10 seconds for the
        queue, so such a producer calls ``Table.flush`` with its own timeout
        before it closes. ``None`` keeps the bound that an earlier call set for
        the namespace, or the default; a call that sets another value than an
        earlier call raises ``ValueError``.
        """
        if namespace == LOG_NAMESPACE:
            raise InvalidNamespaceError("use write_batch/query for the privileged 'log' namespace")
        if isinstance(schema, Schema):
            requested = schema
        elif isinstance(schema, type):
            requested = schema_from_dataclass(schema)
        else:
            raise SchemaValidationError(f"schema must be a Schema or a dataclass class, got {type(schema).__name__}")

        with self._lock:
            if self._closed:
                raise RuntimeError("LogClient is closed")
            existing = self._tables.get(namespace)
            registration_key = (requested, storage_policy, table_spec)
            if existing is not None:
                existing._update_buffer_bounds(max_buffer_rows, max_buffer_bytes)
                existing._update_registration(
                    registration_key,
                    lambda: self._register_table(namespace, requested, storage_policy, table_spec),
                )
                return existing
            table = Table(
                namespace=namespace,
                schema=requested,
                flusher=self._stats_flush,
                querier=self._stats_query,
                registrar=lambda: self._register_table(namespace, requested, storage_policy, table_spec),
                registration_key=registration_key,
                max_buffer_rows=max_buffer_rows,
                max_buffer_bytes=max_buffer_bytes,
            )
            self._tables[namespace] = table
            return table

    def _register_table(
        self,
        namespace: str,
        requested: Schema,
        storage_policy: StoragePolicy,
        table_spec: TableSpec | None,
    ) -> Schema:
        """Run the ``register_table`` RPC and return the effective schema.

        Called from a Table's flush thread. Raises the underlying transport
        error (not a translated domain error) so the caller's retryability
        check sees the original ConnectError code.
        """
        client = self._get_stats_client()
        try:
            request = stats_pb2.RegisterTableRequest(
                namespace=namespace,
                schema=schema_to_proto(requested),
                storage_policy=storage_policy.to_proto(),
            )
            if table_spec is not None:
                request.table_spec.CopyFrom(table_spec.to_proto(requested, storage_policy))
            response = client.register_table(request)
        except ConnectError as exc:
            if is_retryable_error(exc):
                self._invalidate(_format_exc_summary(exc))
            raise
        except (ConnectionError, OSError, TimeoutError) as exc:
            self._invalidate(_format_exc_summary(exc))
            raise
        return schema_from_proto(response.effective_schema)

    def drop_table(self, namespace: str) -> None:
        """Remove ``namespace`` from query visibility and delete its local data."""
        if namespace == LOG_NAMESPACE:
            raise InvalidNamespaceError("cannot drop the privileged 'log' namespace")
        # Close the local Table first so in-flight rows do not race the
        # registry deletion.
        with self._lock:
            tbl = self._tables.pop(namespace, None)
        if tbl is not None:
            tbl.close()
        client = self._get_stats_client()
        try:
            client.drop_table(stats_pb2.DropTableRequest(namespace=namespace))
        except ConnectError as exc:
            translated = _translate_connect_error(exc)
            if isinstance(translated, NamespaceNotFoundError):
                return
            raise translated from exc

    def _get_log_table(self) -> Table:
        with self._lock:
            tbl = self._tables.get(LOG_NAMESPACE)
            if tbl is not None:
                return tbl
            if self._closed:
                raise RuntimeError("LogClient is closed")
            # ``log`` is auto-registered server-side; skip register_table.
            tbl = Table(
                namespace=LOG_NAMESPACE,
                schema=LOG_REGISTERED_SCHEMA,
                flusher=self._stats_flush,
                thread_name="finelog-log-client",
            )
            self._tables[LOG_NAMESPACE] = tbl
            return tbl

    def _get_or_resolve_client(
        self,
        cached: Callable[[], _ClientT | None],
        create: Callable[[str], _ClientT],
        label: str,
    ) -> _ClientT:
        """Return the cached RPC client, resolving and building it once if absent.

        ``create`` builds the client and installs it in its cache slot; it runs
        under the lock so the install is atomic with the ``cached`` re-check.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("LogClient is closed")
            if (client := cached()) is not None:
                return client
        # Resolve outside the lock: the resolver may block on a network RPC (iris
        # resolves the endpoint via the controller), and holding _lock across it
        # stalls every other caller — notably a shutdown-path log emit parked on
        # the same lock in _get_log_table, which deadlocks teardown. Re-check
        # under the lock afterward so a caller that loses the resolve race reuses
        # the winner's client instead of building a second one.
        address = self._resolve()
        with self._lock:
            if self._closed:
                raise RuntimeError("LogClient is closed")
            if (client := cached()) is not None:
                return client
            client = create(address)
            logger.info("LogClient resolved %s -> %s (%s)", self._server_url, address, label)
            return client

    def _get_stats_client(self) -> StatsServiceClientSync:
        def create(address: str) -> StatsServiceClientSync:
            http_client = self._http_client_factory(address) if self._http_client_factory is not None else None
            if http_client is not None:
                self._stats_client = StatsServiceClientSync(
                    address=address,
                    timeout_ms=self._timeout_ms,
                    interceptors=self._interceptors,
                    send_compression=_SEND_COMPRESSION,
                    accept_compression=_ACCEPT_COMPRESSIONS,
                    http_client=http_client,
                )
            else:
                self._stats_client = StatsServiceClientSync(
                    address=address,
                    timeout_ms=self._timeout_ms,
                    interceptors=self._interceptors,
                    send_compression=_SEND_COMPRESSION,
                    accept_compression=_ACCEPT_COMPRESSIONS,
                )
            return self._stats_client

        return self._get_or_resolve_client(lambda: self._stats_client, create, "stats")

    def _get_log_service_client(self) -> LogServiceClientSync:
        def create(address: str) -> LogServiceClientSync:
            http_client = self._http_client_factory(address) if self._http_client_factory is not None else None
            if http_client is not None:
                self._log_service_client = LogServiceClientSync(
                    address=address,
                    timeout_ms=self._timeout_ms,
                    interceptors=self._interceptors,
                    send_compression=_SEND_COMPRESSION,
                    accept_compression=_ACCEPT_COMPRESSIONS,
                    http_client=http_client,
                )
            else:
                self._log_service_client = LogServiceClientSync(
                    address=address,
                    timeout_ms=self._timeout_ms,
                    interceptors=self._interceptors,
                    send_compression=_SEND_COMPRESSION,
                    accept_compression=_ACCEPT_COMPRESSIONS,
                )
            return self._log_service_client

        return self._get_or_resolve_client(lambda: self._log_service_client, create, "log")

    def _resolve(self) -> str:
        address = self._resolver(self._server_url)
        if not address:
            raise ConnectionError(f"LogClient resolver returned empty address for {self._server_url!r}")
        return address

    def _invalidate(self, reason: str) -> None:
        with self._lock:
            stats_client = self._stats_client
            log_service_client = self._log_service_client
            self._stats_client = None
            self._log_service_client = None
        if stats_client is None and log_service_client is None:
            return
        logger.info("LogClient: invalidating cached endpoint for %s (%s)", self._server_url, reason)
        if stats_client is not None:
            stats_client.close()
        if log_service_client is not None:
            log_service_client.close()

    def _stats_query(self, sql: str) -> pa.Table:
        response = self._stats_rpc(lambda client: client.query(stats_pb2.QueryRequest(sql=sql)))
        reader = paipc.open_stream(pa.BufferReader(bytes(response.arrow_ipc)))
        return reader.read_all()

    def _stats_rpc(self, call: Callable[[StatsServiceClientSync], _ResponseT]) -> _ResponseT:
        client = self._get_stats_client()
        try:
            return call(client)
        except ConnectError as exc:
            if is_retryable_error(exc):
                self._invalidate(_format_exc_summary(exc))
            raise _translate_connect_error(exc) from exc
        except (ConnectionError, OSError, TimeoutError) as exc:
            self._invalidate(_format_exc_summary(exc))
            raise

    def _stats_flush(self, namespace: str, batch: pa.RecordBatch) -> None:
        sink = io.BytesIO()
        with paipc.new_stream(sink, batch.schema) as writer:
            writer.write_batch(batch)
        batch_bytes = sink.getvalue()
        client = self._get_stats_client()
        try:
            client.write_rows(stats_pb2.WriteRowsRequest(namespace=namespace, arrow_ipc=batch_bytes))
        except ConnectError as exc:
            if is_retryable_error(exc):
                self._invalidate(_format_exc_summary(exc))
            raise
        except (ConnectionError, OSError, TimeoutError) as exc:
            self._invalidate(_format_exc_summary(exc))
            raise


# ---------------------------------------------------------------------------
# Row → Arrow conversion for stats Tables.
# ---------------------------------------------------------------------------


def _rows_to_record_batch(rows: list[Any], arrow_schema: pa.Schema, schema: Schema) -> pa.RecordBatch:
    """Build a single RecordBatch from ``rows``.

    Builds one Arrow array per column for the entire batch — much cheaper
    than constructing a 1-row RecordBatch per row and concatenating later.

    Missing or None values for non-nullable columns raise
    :class:`SchemaValidationError`; nullable columns become NULL.
    """
    n = len(rows)
    columns: list[pa.Array] = []
    for col, field in zip(schema.columns, arrow_schema, strict=True):
        values: list[Any] = [None] * n
        if col.nullable:
            for i, row in enumerate(rows):
                values[i] = getattr(row, col.name, None)
        else:
            for i, row in enumerate(rows):
                v = getattr(row, col.name, None)
                if v is None:
                    raise SchemaValidationError(f"row missing required (non-nullable) column {col.name!r}")
                values[i] = v
        try:
            arr = pa.array(values, type=field.type, from_pandas=False)
        except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError) as exc:
            raise SchemaValidationError(
                f"column {col.name!r}: failed to encode batch as " f"{stats_pb2.ColumnType.Name(col.type)}: {exc}"
            ) from exc
        columns.append(arr)
    return pa.RecordBatch.from_arrays(columns, schema=arrow_schema)


def _estimate_row_size(row: Any, columns: tuple[Column, ...]) -> int:
    """Cheap byte estimate for buffer-cap accounting.

    Strings count their length; everything else is treated as 8 bytes. This
    is rough on purpose — the buffer cap only needs an order-of-magnitude
    estimate, and the real Arrow encode runs once per batch on the flush
    thread.
    """
    total = 0
    for col in columns:
        v = getattr(row, col.name, None)
        if isinstance(v, str):
            total += len(v)
        else:
            total += 8
    return total


def _agreed_bound(namespace: str, name: str, current: int | None, requested: int | None) -> int | None:
    """Return the buffer bound after a ``get_table`` call asks for ``requested``; ``None`` sets no value."""
    if requested is None:
        return current
    if current is not None and current != requested:
        raise ValueError(f"Table({namespace}) already has {name}={current}, not {requested}")
    return requested


def _log_entries_to_rows(key: str, messages: Sequence[logging_pb2.LogEntry]) -> list[Any]:
    rows: list[Any] = []
    for entry in messages:
        rows.append(
            types.SimpleNamespace(
                key=key,
                source=entry.source,
                data=entry.data,
                epoch_ms=entry.timestamp.epoch_ms,
                level=int(entry.level),
            )
        )
    return rows


def _translate_connect_error(exc: ConnectError) -> Exception:
    msg = str(exc)
    if exc.code == Code.NOT_FOUND:
        return NamespaceNotFoundError(msg)
    if exc.code == Code.INVALID_ARGUMENT:
        # Connect codes can't distinguish SchemaValidation from InvalidNamespace;
        # match on the message text. Both subclass StatsError.
        if "namespace" in msg.lower() and "name" in msg.lower():
            return InvalidNamespaceError(msg)
        return SchemaValidationError(msg)
    if exc.code == Code.FAILED_PRECONDITION:
        return SchemaConflictError(msg)
    return StatsError(msg)
