# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Split write-through content-addressed EffectCache and write-only TraceSink."""

import asyncio
import errno
import functools
import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Protocol, cast, override, runtime_checkable

from pydantic import ConfigDict, TypeAdapter
from rigging.filesystem.atomic import atomic_rename
from rigging.filesystem.conditional_object import ConditionalObject, ConditionalWriteError, conditional_object
from rigging.filesystem.factory import open_url, url_to_fs
from rigging.filesystem.s3_errors import OBJECT_STORE_ERRORS, is_transient_s3_error_code, storage_error_status
from rigging.filesystem.storage_path import prefix_join
from rigging.timing import ExponentialBackoff, retry_with_backoff
from rolloutengine.models import Rollout

from taskforge.effects.events import Billing
from taskforge.effects.issues import CorruptState, LogFailure, PublicationFailed
from taskforge.models import Completion, Exit

STORAGE_ATTEMPTS = 6
STORAGE_BACKOFF = ExponentialBackoff(initial=5.0, maximum=120.0, factor=2.0, jitter=0.25)

_RETRIED_REFUSALS = frozenset({408, 429})
_REFUSED_ERRNOS = frozenset(
    {
        errno.EACCES,
        errno.EPERM,
        errno.ENOENT,
        errno.ENOTDIR,
        errno.EISDIR,
        errno.EEXIST,
        errno.ENOSPC,
        errno.EDQUOT,
        errno.EROFS,
        errno.ENAMETOOLONG,
    }
)
_REFUSED_PATHS = (PermissionError, FileNotFoundError, FileExistsError, IsADirectoryError, NotADirectoryError)


def is_transient_storage_error(error: BaseException) -> bool:
    """Return whether a storage error is transient (every storage error except explicit refusals)."""
    if not isinstance(error, OBJECT_STORE_ERRORS):
        return False
    for cause in (error, error.__cause__):
        if isinstance(response := getattr(cause, "response", None), dict):
            if is_transient_s3_error_code(response.get("Error", {}).get("Code")):
                return True
    if isinstance(error, _REFUSED_PATHS) or (isinstance(error, OSError) and error.errno in _REFUSED_ERRNOS):
        return False
    status = storage_error_status(error)
    return status is None or status in _RETRIED_REFUSALS or not 400 <= status < 500


def retry_storage[T](call: Callable[[], T], operation: str, attempts: int = STORAGE_ATTEMPTS) -> T:
    return retry_with_backoff(
        call, retryable=is_transient_storage_error, max_attempts=attempts, backoff=STORAGE_BACKOFF, operation=operation
    )


def cas_write(
    target: ConditionalObject, data: bytes, expected: str | None, other: Callable[[bytes], LogFailure | None]
) -> str:
    """Write ``data`` over ``expected`` (None: create); resolve inconclusive answers by re-reading."""
    try:
        return target.write(data, expected_version=expected)
    except (ConditionalWriteError, *OBJECT_STORE_ERRORS) as error:
        if not isinstance(error, ConditionalWriteError) and not is_transient_storage_error(error):
            raise
        current = target.read()
        if current is not None and current.data == data:
            return current.version
        if current is not None and current.version != expected and (failure := other(current.data)) is not None:
            raise failure from error
        raise OSError(errno.EAGAIN, f"{target.path} is still at version {expected} after {error!r}") from None


def put_immutable(directory: str, suffix: str, data: bytes) -> str:
    """Write ``data`` under its SHA-256 name in ``directory`` idempotently; return the filename."""
    name = hashlib.sha256(data).hexdigest() + suffix
    path = prefix_join(directory, name)
    corrupt = CorruptState(f"{path} holds bytes its name does not digest")
    retry_storage(lambda: cas_write(conditional_object(path), data, None, lambda _: corrupt), f"put {path}")
    return name


# ---------------------------------------------------------------------------
# Pydantic JSON codec (preserves floats and NaN/Inf; never uses content_hash)
# ---------------------------------------------------------------------------


_CACHE_CONFIG = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")


@functools.cache
def _adapter(tp: object) -> TypeAdapter[Any]:
    # Wrap in a 1-tuple so ConfigDict applies to dataclasses and external types (e.g. Rollout.outputs bytes).
    return TypeAdapter(tuple[cast(Any, tp)], config=_CACHE_CONFIG)


def _find_exit_subclass(qualname: str) -> type[Exit]:
    stack = list(Exit.__subclasses__())
    while stack:
        cls = stack.pop()
        if f"{cls.__module__}.{cls.__qualname__}" == qualname:
            return cls
        stack.extend(cls.__subclasses__())
    raise ValueError(f"Unknown Exit subclass: {qualname!r}")


def dump_cached(value: object, result_type: object) -> bytes:
    """Serialize a cached effect value via Pydantic JSON (preserving floats, NaN/Inf, and arbitrary bytes)."""
    if result_type is Exit:
        cls = type(value)
        payload = _adapter(cls).dump_python((value,), mode="json")[0]
        return json.dumps({"exit": f"{cls.__module__}.{cls.__qualname__}", "payload": payload}, allow_nan=True).encode()
    return json.dumps(_adapter(result_type).dump_python((value,), mode="json")[0], allow_nan=True).encode()


def load_cached[T](data: bytes, result_type: type[T] | object) -> T:
    """Deserialize a cached effect value produced by ``dump_cached``."""
    if result_type is Exit:
        envelope = json.loads(data)
        if not isinstance(envelope, dict) or not isinstance(envelope.get("exit"), str) or "payload" not in envelope:
            raise ValueError("Invalid polymorphic Exit cache envelope")
        encoded = json.dumps([envelope["payload"]], allow_nan=True).encode()
        return cast(T, _adapter(_find_exit_subclass(envelope["exit"])).validate_json(encoded)[0])
    return cast(T, _adapter(result_type).validate_json(b"[" + data + b"]")[0])


def _encode_entry(label: str, value: object, result_type: object) -> bytes:
    try:
        return dump_cached(value, result_type)
    except (TypeError, ValueError) as error:
        raise LogFailure(f"Cannot serialize cache entry {label}: {error}") from error


def _decode_entry[T](label: str, raw: bytes, result_type: type[T] | object) -> T:
    try:
        return load_cached(raw, result_type)
    except ValueError as error:
        raise CorruptState(f"Cache entry {label} failed to decode: {error}") from error


# ---------------------------------------------------------------------------
# EffectCache: content-addressed write-through cache
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Missing:
    """A cache miss, distinct from a cached ``None``."""


MISSING = Missing()


@dataclass(frozen=True, slots=True)
class CacheKey:
    """Content-addressed cache key mapped to ``<root>/cache/<kind>/<digest>.json``."""

    kind: str
    digest: str

    @property
    def wire(self) -> str:
        return f"{self.kind}/{self.digest}"


class EffectCache(Protocol):
    async def get[T](self, key: CacheKey, result_type: type[T] | object) -> T | Missing: ...
    async def put(self, key: CacheKey, value: object, result_type: object) -> None: ...
    async def delete(self, key: CacheKey) -> None: ...


class NullCache:
    async def get[T](self, key: CacheKey, result_type: type[T] | object) -> T | Missing:
        return MISSING

    async def put(self, key: CacheKey, value: object, result_type: object) -> None:
        return None

    async def delete(self, key: CacheKey) -> None:
        return None


class MemoryCache:
    """In-memory cache exercising the exact Pydantic JSON codec used on object storage."""

    def __init__(self) -> None:
        self._entries: dict[CacheKey, bytes] = {}

    def __len__(self) -> int:
        return len(self._entries)

    async def get[T](self, key: CacheKey, result_type: type[T] | object) -> T | Missing:
        if (raw := self._entries.get(key)) is None:
            return MISSING
        return _decode_entry(key.wire, raw, result_type)

    async def put(self, key: CacheKey, value: object, result_type: object) -> None:
        self._entries[key] = _encode_entry(key.wire, value, result_type)

    async def delete(self, key: CacheKey) -> None:
        self._entries.pop(key, None)


class ObjectEffectCache:
    """Write-through Pydantic JSON cache at ``<root>/cache/<kind>/<sha256>.json``."""

    def __init__(self, root: str, *, attempts: int = STORAGE_ATTEMPTS) -> None:
        self.root, self._attempts = root, attempts

    def path_for(self, key: CacheKey) -> str:
        return prefix_join(self.root, f"cache/{key.kind}/{key.digest}.json")

    def _io[T](self, op: str, path: str, fn: Callable[[], T]) -> T:
        try:
            return retry_storage(fn, f"cache {op} {path}", self._attempts)
        except OBJECT_STORE_ERRORS as error:
            raise PublicationFailed(f"Cannot {op} cache entry {path}: {error!r}") from error

    def _write_sync(self, path: str, data: bytes) -> None:
        fs, stripped = url_to_fs(path)
        if getattr(fs, "local_file", False):
            os.makedirs(os.path.dirname(stripped) or ".", exist_ok=True)
            with atomic_rename(path, filesystem=fs) as temp, open_url(temp, "wb") as target:
                target.write(data)
        else:
            with open_url(path, "wb") as target:
                target.write(data)

    async def get[T](self, key: CacheKey, result_type: type[T] | object) -> T | Missing:
        path = self.path_for(key)

        def read() -> bytes | None:
            try:
                with open_url(path, "rb") as source:
                    return source.read()
            except FileNotFoundError:
                return None

        raw = await asyncio.to_thread(self._io, "read", path, read)
        if raw is None:
            return MISSING
        return _decode_entry(path, raw, result_type)

    async def put(self, key: CacheKey, value: object, result_type: object) -> None:
        data = _encode_entry(key.wire, value, result_type)
        path = self.path_for(key)
        await asyncio.to_thread(self._io, "write", path, lambda: self._write_sync(path, data))

    async def delete(self, key: CacheKey) -> None:
        path = self.path_for(key)

        def remove() -> None:
            fs, stripped = url_to_fs(path)
            try:
                fs.rm(stripped)
            except FileNotFoundError:
                return

        await asyncio.to_thread(self._io, "delete", path, remove)


# ---------------------------------------------------------------------------
# TraceSink: write-only telemetry buffered in memory and flushed per stage
# ---------------------------------------------------------------------------


TRACE_DIR = "trace"


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Prompt, cached, and completion token counts extracted from an effect result."""

    prompt: int = 0
    cached: int = 0
    completion: int = 0


@dataclass(frozen=True, slots=True)
class TraceRow:
    """One append-only telemetry row for ``report.py`` (never read on replay)."""

    sequence: int
    wall_time: float
    kind: str
    billed: Billing | None = None
    replayed: bool = False
    duration: float | None = None
    name: str | None = None
    failed: bool | None = None
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    detail: str | None = None


TRACE_ROW = TypeAdapter(TraceRow)


@runtime_checkable
class BilledRollout(Protocol):
    """Cached value whose underlying rollout carries the LLM usage to bill once."""

    def usage_rollout(self) -> Rollout: ...


def extract_usage(value: object) -> TokenUsage:
    """Extract token counts from an LLM completion or ``BilledRollout``."""
    if isinstance(value, Completion):
        return TokenUsage(value.usage.prompt_tokens, value.usage.cached_tokens, value.usage.completion_tokens)
    rollout = value.usage_rollout() if isinstance(value, BilledRollout) else value
    if isinstance(rollout, Rollout):
        prompt = cached = completion = 0
        for conversation in rollout.conversations:
            for step in conversation.steps:
                usage = step.turn.metadata.get("usage")
                if not isinstance(usage, dict):
                    usage = asdict(step.turn.usage) if step.turn.usage else {}
                prompt += int(usage.get("prompt_tokens", 0) or 0)
                cached += int(usage.get("cached_tokens", 0) or 0)
                completion += int(usage.get("completion_tokens", 0) or 0)
        return TokenUsage(prompt, cached, completion)
    return TokenUsage()


class TraceSink(Protocol):
    def record(self, row: TraceRow) -> None: ...
    async def flush(self) -> str | None: ...


class NullTraceSink:
    def record(self, row: TraceRow) -> None:
        return None

    async def flush(self) -> str | None:
        return None


class MemoryTraceSink:
    def __init__(self) -> None:
        self.rows: list[TraceRow] = []

    def record(self, row: TraceRow) -> None:
        self.rows.append(row)

    async def flush(self) -> str | None:
        return None


class ObjectTraceSink(TraceSink):
    """Buffer telemetry rows in memory and flush immutable chunks to ``<root>/trace/<sha256>.jsonl``."""

    def __init__(self, root: str) -> None:
        self.root = root
        self._buffer: list[TraceRow] = []

    @override
    def record(self, row: TraceRow) -> None:
        self._buffer.append(row)

    @override
    async def flush(self) -> str | None:
        if not self._buffer:
            return None
        batch = tuple(self._buffer)
        payload = b"".join(
            (json.dumps(TRACE_ROW.dump_python(row, mode="json"), allow_nan=True) + "\n").encode() for row in batch
        )
        try:
            name = await asyncio.to_thread(put_immutable, prefix_join(self.root, TRACE_DIR), ".jsonl", payload)
        except OBJECT_STORE_ERRORS as error:
            raise PublicationFailed(f"Cannot flush trace chunk to {self.root}: {error!r}") from error
        del self._buffer[: len(batch)]
        return name
