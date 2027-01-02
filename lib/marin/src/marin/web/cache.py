# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SQLite byte-bounded cache, single-flight deduplication, token buckets, and normalization."""

import asyncio
import hashlib
import sqlite3
import threading
import time
import unicodedata
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

DEFAULT_USER_AGENT = "MarinResearchBot/1.0 (+https://marin.community)"
T = TypeVar("T")

_TRACKING_PARAMS = frozenset(
    {
        "fbclid",
        "gclid",
        "dclid",
        "msclkid",
        "yclid",
        "mc_cid",
        "mc_eid",
        "spm",
        "from",
        "ref",
        "ref_src",
        "ref_url",
        "igshid",
        "si",
    }
)


def normalize_query(query: str) -> str:
    """Normalize a search query while preserving CJK and non-Latin Unicode characters."""
    normalized = unicodedata.normalize("NFKC", query).strip()
    collapsed = " ".join(normalized.split())
    return "".join(ch.lower() if "A" <= ch <= "Z" else ch for ch in collapsed)


def relax_query(query: str) -> str:
    """Strip quotes and ASCII/CJK punctuation from a normalized query for related-cache fallback."""
    normalized = normalize_query(query)
    chars = [ch if (ch.isalnum() or ch.isspace()) else " " for ch in normalized]
    return " ".join("".join(chars).split())


def normalize_url(url: str) -> str:
    """Canonicalize a URL for deduplication: strip fragment, tracking params, and trailing slash."""
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    if scheme == "http" and netloc.endswith(":80"):
        netloc = netloc[:-3]
    elif scheme == "https" and netloc.endswith(":443"):
        netloc = netloc[:-4]
    path = parts.path.rstrip("/") or "/"
    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
    ]
    filtered_query.sort()
    return urlunsplit((scheme, netloc, path, urlencode(filtered_query), ""))


def cache_key(*parts: str) -> str:
    """Hash a sequence of strings into a stable SHA-256 cache key."""
    hasher = hashlib.sha256()
    for part in parts:
        encoded = part.encode("utf-8")
        hasher.update(len(encoded).to_bytes(8, "big"))
        hasher.update(encoded)
    return hasher.hexdigest()


class SqliteByteCache:
    """Persistent SQLite WAL cache with per-entry TTL and byte-budget LRU eviction."""

    def __init__(self, path: Path, max_bytes: int) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.path = path
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS entries (
                key TEXT PRIMARY KEY,
                value BLOB NOT NULL,
                size_bytes INTEGER NOT NULL,
                expires_at REAL NOT NULL,
                accessed_at REAL NOT NULL
            )
            """
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_entries_accessed ON entries(accessed_at)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_entries_expires ON entries(expires_at)")
        self._conn.commit()

    def get(self, key: str, *, now: float | None = None) -> bytes | None:
        ts = time.time() if now is None else now
        with self._lock:
            row = self._conn.execute(
                "SELECT value, expires_at, accessed_at FROM entries WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                self.misses += 1
                return None
            value, expires_at, accessed_at = row
            if expires_at <= ts:
                self._conn.execute("DELETE FROM entries WHERE key = ?", (key,))
                self._conn.commit()
                self.misses += 1
                return None
            # Throttle LRU timestamp writes to avoid a disk commit on every cache hit.
            if ts - accessed_at >= 60.0:
                self._conn.execute("UPDATE entries SET accessed_at = ? WHERE key = ?", (ts, key))
                self._conn.commit()
            self.hits += 1
            return bytes(value)

    async def aget(self, key: str, *, now: float | None = None) -> bytes | None:
        return await asyncio.to_thread(self.get, key, now=now)

    async def aput(self, key: str, value: bytes, *, ttl_seconds: float, now: float | None = None) -> None:
        await asyncio.to_thread(self.put, key, value, ttl_seconds=ttl_seconds, now=now)

    def put(self, key: str, value: bytes, *, ttl_seconds: float, now: float | None = None) -> None:
        if ttl_seconds <= 0 or len(value) > self.max_bytes:
            return
        ts = time.time() if now is None else now
        size = len(value)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO entries (key, value, size_bytes, expires_at, accessed_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    size_bytes = excluded.size_bytes,
                    expires_at = excluded.expires_at,
                    accessed_at = excluded.accessed_at
                """,
                (key, value, size, ts + ttl_seconds, ts),
            )
            self._evict_locked(ts)
            self._conn.commit()

    def _evict_locked(self, now: float) -> None:
        self._conn.execute("DELETE FROM entries WHERE expires_at <= ?", (now,))
        total = self._conn.execute("SELECT COALESCE(SUM(size_bytes), 0) FROM entries").fetchone()[0]
        if total <= self.max_bytes:
            return
        excess = total - self.max_bytes
        while excess > 0:
            rows = self._conn.execute(
                "SELECT key, size_bytes FROM entries ORDER BY accessed_at ASC LIMIT 256"
            ).fetchall()
            if not rows:
                break
            to_delete: list[tuple[str]] = []
            freed = 0
            for key, size in rows:
                to_delete.append((key,))
                freed += size
                if freed >= excess:
                    break
            self._conn.executemany("DELETE FROM entries WHERE key = ?", to_delete)
            excess -= freed

    def total_bytes(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COALESCE(SUM(size_bytes), 0) FROM entries").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class SingleFlight:
    """Coalesce concurrent in-flight async calls sharing the same key."""

    def __init__(self) -> None:
        self._inflight: dict[str, asyncio.Future[object]] = {}

    async def do(self, key: str, fn: Callable[[], Awaitable[T]]) -> tuple[T, bool]:
        """Run ``fn`` once per concurrent ``key``; returns ``(result, coalesced)``."""
        existing = self._inflight.get(key)
        if existing is not None:
            result = await asyncio.shield(existing)
            return result, True  # type: ignore[return-value]
        loop = asyncio.get_running_loop()
        future: asyncio.Future[object] = loop.create_future()
        self._inflight[key] = future
        try:
            result = await fn()
        except BaseException as exc:
            if not future.done():
                future.set_exception(exc)
                # Mark exception retrieved so asyncio does not warn when there are no coalesced waiters.
                future.exception()
            raise
        else:
            if not future.done():
                future.set_result(result)
            return result, False
        finally:
            self._inflight.pop(key, None)


class TokenBucket:
    """Async token bucket paired with a bounded in-flight semaphore."""

    def __init__(self, rate: float, burst: int, max_inflight: int) -> None:
        if rate <= 0 or burst <= 0 or max_inflight <= 0:
            raise ValueError("rate, burst, and max_inflight must be positive")
        self.rate = rate
        self.burst = float(burst)
        self._tokens = float(burst)
        self._updated = time.monotonic()
        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(max_inflight)
        self.inflight = 0

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self._updated)
        self._tokens = min(self.burst, self._tokens + elapsed * self.rate)
        self._updated = now

    async def acquire(self, max_wait: float) -> bool:
        """Acquire one token and one in-flight slot within ``max_wait`` seconds."""
        deadline = time.monotonic() + max_wait
        while True:
            async with self._lock:
                now = time.monotonic()
                self._refill(now)
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    break
                needed = (1.0 - self._tokens) / self.rate
            remaining = deadline - time.monotonic()
            if remaining <= 0 or needed > remaining:
                return False
            await asyncio.sleep(min(needed, remaining))

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            async with self._lock:
                self._tokens = min(self.burst, self._tokens + 1.0)
            return False
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=remaining)
        except TimeoutError:
            async with self._lock:
                self._tokens = min(self.burst, self._tokens + 1.0)
            return False
        self.inflight += 1
        return True

    def release(self) -> None:
        self.inflight = max(0, self.inflight - 1)
        self._semaphore.release()


@dataclass(frozen=True, slots=True)
class BudgetDecision:
    allowed: bool
    remaining: int
    retry_after_ms: int


class CallerBudget:
    """Sliding-window hourly quota keyed by caller id (``X-Caller`` header)."""

    def __init__(self, max_per_hour: int, window_seconds: float = 3600.0) -> None:
        self.max_per_hour = max_per_hour
        self.window_seconds = window_seconds
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def consume(self, caller: str, *, now: float | None = None) -> BudgetDecision:
        """Consume one unit for ``caller`` and return the budget decision."""
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_seconds
        with self._lock:
            bucket = self._events.setdefault(caller, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_per_hour:
                retry_ms = max(1000, int((bucket[0] + self.window_seconds - ts) * 1000))
                return BudgetDecision(allowed=False, remaining=0, retry_after_ms=retry_ms)
            bucket.append(ts)
            return BudgetDecision(allowed=True, remaining=self.max_per_hour - len(bucket), retry_after_ms=0)
