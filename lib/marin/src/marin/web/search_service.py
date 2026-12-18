# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keyless web search gateway backed by self-hosted SearXNG + Wikimedia fallback."""

import asyncio
import base64
import json
import logging
import re
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

import httpx

from marin.web.cache import (
    SingleFlight,
    SqliteByteCache,
    TokenBucket,
    cache_key,
    normalize_query,
    normalize_url,
    relax_query,
)

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = "MarinResearchBot/1.0 (+https://marin.community)"
SEARCH_SCHEMA_VERSION = "v1"
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SNIPPET_MAX_CHARS = 512
_RRF_K = 60.0
_BASE_COOLDOWN_SECONDS = 120.0
_MAX_COOLDOWN_SECONDS = 1800.0


class EngineOutcome(StrEnum):
    OK = "ok"
    EMPTY = "empty"
    RATE_LIMITED = "rate_limited"
    CAPTCHA = "captcha"
    BLOCKED = "blocked"
    DNS_REFUSED = "dns_refused"
    TIMEOUT = "timeout"
    COOLDOWN = "cooldown"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class EngineSpec:
    name: str
    rate_per_sec: float
    burst: int
    max_inflight: int
    weight: float = 1.0


DEFAULT_ENGINE_SPECS: dict[str, EngineSpec] = {
    "bing": EngineSpec("bing", rate_per_sec=0.5, burst=2, max_inflight=2, weight=1.2),
    "quark": EngineSpec("quark", rate_per_sec=0.5, burst=2, max_inflight=2, weight=1.2),
    "mwmbl": EngineSpec("mwmbl", rate_per_sec=1.0, burst=2, max_inflight=2, weight=0.9),
    "wikipedia": EngineSpec("wikipedia", rate_per_sec=2.0, burst=5, max_inflight=4, weight=1.0),
    "wikidata": EngineSpec("wikidata", rate_per_sec=5.0, burst=10, max_inflight=4, weight=0.7),
    "duckduckgo": EngineSpec("duckduckgo", rate_per_sec=0.33, burst=2, max_inflight=1, weight=1.0),
    "baidu": EngineSpec("baidu", rate_per_sec=0.2, burst=1, max_inflight=1, weight=1.0),
    "sogou": EngineSpec("sogou", rate_per_sec=0.2, burst=1, max_inflight=1, weight=0.9),
    "360search": EngineSpec("360search", rate_per_sec=0.2, burst=1, max_inflight=1, weight=0.9),
    "mojeek": EngineSpec("mojeek", rate_per_sec=0.5, burst=2, max_inflight=1, weight=0.8),
}

# Primary default engine sets calibrated from live liveness checks.
PRIMARY_ENGLISH_ENGINES: tuple[str, ...] = ("bing", "mwmbl", "wikipedia")
FALLBACK_ENGLISH_ENGINES: tuple[str, ...] = ("duckduckgo", "wikidata", "mojeek")
PRIMARY_CHINESE_ENGINES: tuple[str, ...] = ("quark", "bing", "wikipedia")
FALLBACK_CHINESE_ENGINES: tuple[str, ...] = ("baidu", "sogou", "360search")

# Exact ALLOWLIST egress rules for the cw-rno2a web-search Iris job (<= 64 rules).
SEARCH_EGRESS_ALLOWLIST: tuple[str, ...] = (
    # Bing
    "www.bing.com:443",
    "cn.bing.com:443",
    # Quark / Shenma (zh)
    "quark.sm.cn:443",
    "cdn.sm.cn:443",
    # Mwmbl
    "api.mwmbl.org:443",
    # Wikipedia / Wikimedia / Wikidata
    "en.wikipedia.org:443",
    "zh.wikipedia.org:443",
    "*.wikipedia.org:443",
    "*.wikimedia.org:443",
    "www.wikidata.org:443",
    # DuckDuckGo
    "duckduckgo.com:443",
    "html.duckduckgo.com:443",
    "lite.duckduckgo.com:443",
    # Baidu + captcha hosts (so blocks classify as captcha, not dns_refused)
    "www.baidu.com:443",
    "wappass.baidu.com:443",
    "seccaptcha-gs.baidu.com:443",
    "seccaptcha-1.baidu.com:443",
    "bioc-static.cdn.bcebos.com:443",
    # Sogou + captcha host
    "www.sogou.com:443",
    "captcha.sogou.com:443",
    # 360 Search
    "www.so.com:443",
    # Mojeek
    "www.mojeek.com:443",
    # Hugging Face container registry CDN for pinned SearXNG image pulls
    "*.cr.hf.co:443",
)


def has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text))


def unwrap_bing_redirect(url: str) -> str:
    """Decode ``bing.com/ck/a?...&u=a1<base64>`` click-tracking URLs to their target URL."""
    parts = urlsplit(url)
    if parts.netloc.lower() not in {"www.bing.com", "bing.com", "cn.bing.com"} or not parts.path.startswith("/ck/a"):
        return url
    params = parse_qs(parts.query)
    raw_u = params.get("u", [None])[0]
    if not raw_u or not raw_u.startswith("a1"):
        return url
    encoded = raw_u[2:]
    padded = encoded + "=" * ((4 - len(encoded) % 4) % 4)
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
    except Exception:
        return url
    return decoded if decoded.startswith(("http://", "https://")) else url


class SearchError(Exception):
    """Typed search error mapped directly to an HTTP response by the gateway."""

    def __init__(self, status_code: int, code: str, message: str, *, retry_after_ms: int = 0) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retry_after_ms = retry_after_ms


@dataclass(frozen=True, slots=True)
class SearchResultItem:
    title: str
    url: str
    snippet: str
    engine: str
    published: str | None = None


@dataclass
class _EngineHealthRecord:
    cooldown_until: float = 0.0
    consecutive_failures: int = 0
    last_outcome: str = EngineOutcome.OK.value
    last_error: str = ""


class EngineHealthStore:
    """In-memory per-engine health with SQLite persistence only on state transitions."""

    def __init__(self, path: Path) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, _EngineHealthRecord] = {}
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS engine_health (
                engine TEXT PRIMARY KEY,
                cooldown_until REAL NOT NULL,
                consecutive_failures INTEGER NOT NULL,
                last_outcome TEXT NOT NULL,
                last_error TEXT NOT NULL
            )
            """
        )
        self._conn.commit()
        rows = self._conn.execute(
            "SELECT engine, cooldown_until, consecutive_failures, last_outcome, last_error FROM engine_health"
        ).fetchall()
        for engine, cooldown_until, failures, outcome, err in rows:
            self._records[str(engine)] = _EngineHealthRecord(
                cooldown_until=float(cooldown_until),
                consecutive_failures=int(failures),
                last_outcome=str(outcome),
                last_error=str(err),
            )

    def _persist(self, engine: str, rec: _EngineHealthRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO engine_health (engine, cooldown_until, consecutive_failures, last_outcome, last_error)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(engine) DO UPDATE SET
                    cooldown_until = excluded.cooldown_until,
                    consecutive_failures = excluded.consecutive_failures,
                    last_outcome = excluded.last_outcome,
                    last_error = excluded.last_error
                """,
                (engine, rec.cooldown_until, rec.consecutive_failures, rec.last_outcome, rec.last_error),
            )
            self._conn.commit()

    def is_in_cooldown(self, engine: str, *, now: float | None = None) -> tuple[bool, float]:
        ts = time.time() if now is None else now
        rec = self._records.get(engine)
        if rec is None or rec.cooldown_until <= ts:
            return False, 0.0
        return True, rec.cooldown_until - ts

    def record_success(self, engine: str) -> bool:
        """Reset failure state; returns True if a transition occurred that should be persisted."""
        prev = self._records.get(engine)
        if prev is not None and prev.consecutive_failures == 0 and prev.cooldown_until == 0.0:
            return False
        rec = _EngineHealthRecord(0.0, 0, EngineOutcome.OK.value, "")
        self._records[engine] = rec
        self._persist(engine, rec)
        return True

    def record_failure(
        self,
        engine: str,
        outcome: EngineOutcome,
        error: str,
        *,
        retry_after_seconds: float | None = None,
        now: float | None = None,
    ) -> float:
        ts = time.time() if now is None else now
        prev = self._records.get(engine)
        failures = (prev.consecutive_failures if prev else 0) + 1
        if outcome in {EngineOutcome.CAPTCHA, EngineOutcome.BLOCKED, EngineOutcome.RATE_LIMITED}:
            computed = min(_BASE_COOLDOWN_SECONDS * (2 ** (failures - 1)), _MAX_COOLDOWN_SECONDS)
            cooldown = max(computed, retry_after_seconds or 0.0)
        elif outcome in {EngineOutcome.DNS_REFUSED, EngineOutcome.TIMEOUT, EngineOutcome.ERROR}:
            cooldown = min(30.0 * (2 ** (failures - 1)), 300.0)
        else:
            cooldown = 0.0
        rec = _EngineHealthRecord(ts + cooldown, failures, outcome.value, error[:300])
        self._records[engine] = rec
        self._persist(engine, rec)
        return cooldown

    def snapshot(self, engines: tuple[str, ...], *, now: float | None = None) -> dict[str, dict[str, Any]]:
        ts = time.time() if now is None else now
        out: dict[str, dict[str, Any]] = {}
        for name in engines:
            rec = self._records.get(name)
            if rec is None:
                out[name] = {"state": "healthy", "cooldown_remaining_s": 0.0, "consecutive_failures": 0}
                continue
            rem = max(0.0, rec.cooldown_until - ts)
            out[name] = {
                "state": "cooldown" if rem > 0 else "healthy",
                "cooldown_remaining_s": round(rem, 1),
                "consecutive_failures": rec.consecutive_failures,
                "last_outcome": rec.last_outcome,
            }
        return out

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def classify_unresponsive_reason(reason: str) -> EngineOutcome:
    """Map SearXNG unresponsive_engines reason text to a structured EngineOutcome."""
    lowered = reason.lower()
    if "captcha" in lowered or "seccaptcha" in lowered or "antispider" in lowered:
        return EngineOutcome.CAPTCHA
    if "429" in lowered or "too many requests" in lowered or "rate" in lowered:
        return EngineOutcome.RATE_LIMITED
    if "403" in lowered or "access denied" in lowered or "forbidden" in lowered or "suspended" in lowered:
        return EngineOutcome.BLOCKED
    if (
        "name or service not known" in lowered
        or "temporary failure in name resolution" in lowered
        or "refused" in lowered
    ):
        return EngineOutcome.DNS_REFUSED
    if "timeout" in lowered or "timed out" in lowered:
        return EngineOutcome.TIMEOUT
    return EngineOutcome.ERROR


def rrf_fuse(
    engine_results: dict[str, list[SearchResultItem]],
    *,
    weights: dict[str, float],
    limit: int,
) -> list[dict[str, Any]]:
    """Deduplicate by canonical URL and fuse across engines using weighted Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    chosen: dict[str, SearchResultItem] = {}
    for engine, items in engine_results.items():
        weight = weights.get(engine, 1.0)
        seen_in_engine: set[str] = set()
        for rank_idx, item in enumerate(items, start=1):
            clean_url = unwrap_bing_redirect(item.url)
            canonical = normalize_url(clean_url)
            if canonical in seen_in_engine:
                continue
            seen_in_engine.add(canonical)
            scores[canonical] = scores.get(canonical, 0.0) + weight / (_RRF_K + rank_idx)
            if canonical not in chosen:
                chosen[canonical] = SearchResultItem(
                    title=item.title,
                    url=clean_url,
                    snippet=item.snippet[:_SNIPPET_MAX_CHARS],
                    engine=item.engine,
                    published=item.published,
                )

    ranked_urls = sorted(scores, key=lambda u: scores[u], reverse=True)[:limit]
    return [
        {
            "rank": idx,
            "title": chosen[u].title,
            "url": chosen[u].url,
            "snippet": chosen[u].snippet,
            "engine": chosen[u].engine,
            "published": chosen[u].published,
        }
        for idx, u in enumerate(ranked_urls, start=1)
    ]


@dataclass(frozen=True, slots=True)
class SearchConfig:
    searxng_url: str
    cache_path: Path
    health_db_path: Path
    max_cache_bytes: int = 1024 * 1024 * 1024
    cache_ttl: float = 3600.0
    negative_cache_ttl: float = 300.0
    engine_timeout: float = 20.0
    max_total_timeout: float = 25.0
    global_max_inflight: int = 64
    queue_max_wait: float = 2.0
    default_limit: int = 8
    max_limit: int = 20
    user_agent: str = DEFAULT_USER_AGENT


class WebSearcher:
    """Keyless search gateway with caching, single-flight, rate limiting, and degradation ladder."""

    def __init__(
        self,
        config: SearchConfig,
        *,
        engine_specs: dict[str, EngineSpec] | None = None,
        http_client: httpx.AsyncClient | None = None,
        wikimedia_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self.engine_specs = dict(engine_specs or DEFAULT_ENGINE_SPECS)
        self.cache = SqliteByteCache(config.cache_path, config.max_cache_bytes)
        self.health = EngineHealthStore(config.health_db_path)
        self._single_flight = SingleFlight()
        self._buckets = {
            name: TokenBucket(spec.rate_per_sec, spec.burst, spec.max_inflight)
            for name, spec in self.engine_specs.items()
        }
        self._global_semaphore = asyncio.Semaphore(config.global_max_inflight)
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.AsyncClient(
                base_url=config.searxng_url.rstrip("/"),
                timeout=httpx.Timeout(config.engine_timeout),
                trust_env=False,
            )
        )
        self._owns_wiki_client = wikimedia_client is None
        self._wiki_client = (
            wikimedia_client
            if wikimedia_client is not None
            else httpx.AsyncClient(
                timeout=httpx.Timeout(config.engine_timeout),
                trust_env=False,
                headers={"User-Agent": config.user_agent},
            )
        )
        self.engine_requests: Counter[tuple[str, str]] = Counter()
        self.request_outcomes: Counter[str] = Counter()
        self.no_engine_available_total = 0
        self.engine_latency_sum: defaultdict[str, float] = defaultdict(float)
        self.engine_latency_count: Counter[str] = Counter()
        self.queue_wait_sum = 0.0
        self.queue_wait_count = 0

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
        if self._owns_wiki_client:
            await self._wiki_client.aclose()
        self.cache.close()
        self.health.close()

    def _select_engines(
        self,
        query: str,
        *,
        lang: str,
        requested_engines: list[str] | None,
    ) -> tuple[str, list[str], list[str]]:
        is_zh = lang.lower().startswith("zh") or (lang == "auto" and has_cjk(query))
        effective_lang = "zh-CN" if is_zh else (lang if lang != "auto" else "en-US")
        if requested_engines is not None:
            unknown = [e for e in requested_engines if e not in self.engine_specs]
            if unknown:
                raise SearchError(422, "bad_request", f"Unknown engine(s): {', '.join(unknown)}")
            return effective_lang, list(dict.fromkeys(requested_engines)), []
        if is_zh:
            return effective_lang, list(PRIMARY_CHINESE_ENGINES), list(FALLBACK_CHINESE_ENGINES)
        return effective_lang, list(PRIMARY_ENGLISH_ENGINES), list(FALLBACK_ENGLISH_ENGINES)

    async def _query_one_engine(
        self,
        engine: str,
        query: str,
        *,
        lang: str,
        freshness: str | None,
    ) -> tuple[EngineOutcome, list[SearchResultItem]]:
        in_cooldown, _ = self.health.is_in_cooldown(engine)
        if in_cooldown:
            self.engine_requests[(engine, EngineOutcome.COOLDOWN.value)] += 1
            return EngineOutcome.COOLDOWN, []

        bucket = self._buckets[engine]
        wait_start = time.monotonic()
        acquired_bucket = await bucket.acquire(self.config.queue_max_wait)
        waited = time.monotonic() - wait_start
        self.queue_wait_sum += waited
        self.queue_wait_count += 1
        if not acquired_bucket:
            self.engine_requests[(engine, EngineOutcome.RATE_LIMITED.value)] += 1
            return EngineOutcome.RATE_LIMITED, []

        try:
            try:
                await asyncio.wait_for(self._global_semaphore.acquire(), timeout=self.config.queue_max_wait)
            except TimeoutError:
                self.engine_requests[(engine, EngineOutcome.RATE_LIMITED.value)] += 1
                return EngineOutcome.RATE_LIMITED, []
            try:
                t0 = time.monotonic()
                params: dict[str, str] = {
                    "q": query,
                    "format": "json",
                    "engines": engine,
                    "language": lang,
                }
                if freshness:
                    params["time_range"] = freshness
                try:
                    response = await self._client.get("/search", params=params, timeout=self.config.engine_timeout)
                except httpx.TimeoutException:
                    self.health.record_failure(engine, EngineOutcome.TIMEOUT, "searxng request timed out")
                    self.engine_requests[(engine, EngineOutcome.TIMEOUT.value)] += 1
                    return EngineOutcome.TIMEOUT, []
                except httpx.HTTPError as exc:
                    self.health.record_failure(engine, EngineOutcome.ERROR, type(exc).__name__)
                    self.engine_requests[(engine, EngineOutcome.ERROR.value)] += 1
                    return EngineOutcome.ERROR, []
                finally:
                    dt = time.monotonic() - t0
                    self.engine_latency_sum[engine] += dt
                    self.engine_latency_count[engine] += 1

                if response.status_code == 429:
                    retry_after = response.headers.get("retry-after")
                    retry_sec = float(retry_after) if retry_after and retry_after.isdigit() else None
                    self.health.record_failure(
                        engine, EngineOutcome.RATE_LIMITED, "HTTP 429", retry_after_seconds=retry_sec
                    )
                    self.engine_requests[(engine, EngineOutcome.RATE_LIMITED.value)] += 1
                    return EngineOutcome.RATE_LIMITED, []
                if response.status_code >= 500:
                    self.health.record_failure(engine, EngineOutcome.ERROR, f"HTTP {response.status_code}")
                    self.engine_requests[(engine, EngineOutcome.ERROR.value)] += 1
                    return EngineOutcome.ERROR, []

                try:
                    data = response.json()
                except Exception as exc:
                    self.health.record_failure(engine, EngineOutcome.ERROR, f"non-json response: {type(exc).__name__}")
                    self.engine_requests[(engine, EngineOutcome.ERROR.value)] += 1
                    return EngineOutcome.ERROR, []
                if not isinstance(data, dict):
                    self.health.record_failure(engine, EngineOutcome.ERROR, "unexpected JSON root")
                    self.engine_requests[(engine, EngineOutcome.ERROR.value)] += 1
                    return EngineOutcome.ERROR, []
                unresponsive = data.get("unresponsive_engines") or []
                for entry in unresponsive:
                    if isinstance(entry, list) and len(entry) >= 2 and entry[0] == engine:
                        outcome = classify_unresponsive_reason(str(entry[1]))
                        self.health.record_failure(engine, outcome, str(entry[1]))
                        self.engine_requests[(engine, outcome.value)] += 1
                        return outcome, []

                raw_results = data.get("results") or []
                items: list[SearchResultItem] = []
                for raw in raw_results:
                    url = str(raw.get("url") or "").strip()
                    if not url:
                        continue
                    title = str(raw.get("title") or "").strip()
                    snippet = str(raw.get("content") or "").strip()
                    published = raw.get("publishedDate")
                    items.append(
                        SearchResultItem(
                            title=title,
                            url=url,
                            snippet=snippet,
                            engine=engine,
                            published=str(published) if published else None,
                        )
                    )
                if items:
                    self.health.record_success(engine)
                    self.engine_requests[(engine, EngineOutcome.OK.value)] += 1
                    return EngineOutcome.OK, items

                self.engine_requests[(engine, EngineOutcome.EMPTY.value)] += 1
                return EngineOutcome.EMPTY, []
            finally:
                self._global_semaphore.release()
        finally:
            bucket.release()

    async def _wikimedia_fallback(self, query: str, *, is_zh: bool, limit: int = 4) -> list[SearchResultItem]:
        langs = ("zh", "en") if is_zh else ("en", "zh")
        for lang in langs:
            try:
                response = await self._wiki_client.get(
                    f"https://{lang}.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": query,
                        "srlimit": str(limit),
                        "format": "json",
                        "utf8": "1",
                    },
                )
                if response.status_code != 200:
                    continue
                payload = response.json()
            except Exception:
                continue
            hits = payload.get("query", {}).get("search", [])
            if not hits:
                continue
            items: list[SearchResultItem] = []
            for item in hits:
                title = str(item.get("title") or "").strip()
                if not title:
                    continue
                snippet = _HTML_TAG_RE.sub("", str(item.get("snippet") or "")).strip()
                items.append(
                    SearchResultItem(
                        title=title,
                        url=f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
                        snippet=snippet,
                        engine="wikimedia_fallback",
                    )
                )
            if items:
                self.engine_requests[("wikimedia_fallback", EngineOutcome.OK.value)] += 1
                return items
        self.engine_requests[("wikimedia_fallback", EngineOutcome.EMPTY.value)] += 1
        return []

    async def search(
        self,
        query: str,
        *,
        limit: int | None = None,
        lang: str = "auto",
        engines: list[str] | None = None,
        freshness: str | None = None,
    ) -> dict[str, Any]:
        """Execute a cached, single-flight, rate-limited multi-engine search."""
        started = time.monotonic()
        cleaned = query.strip()
        if not cleaned or len(cleaned) > 512:
            raise SearchError(422, "bad_request", "Query must be non-empty and at most 512 characters")
        effective_limit = self.config.default_limit if limit is None else limit
        if effective_limit < 1 or effective_limit > self.config.max_limit:
            raise SearchError(422, "bad_request", f"limit must be between 1 and {self.config.max_limit}")

        effective_lang, primary, fallbacks = self._select_engines(cleaned, lang=lang, requested_engines=engines)
        norm_query = normalize_query(cleaned)
        engine_sig = f"{SEARCH_SCHEMA_VERSION}:{','.join(primary)}|{','.join(fallbacks)}"
        key = cache_key(engine_sig, norm_query, effective_lang, str(effective_limit), freshness or "")

        cached_raw = await self.cache.aget(key)
        if cached_raw is not None:
            self.request_outcomes["cache_hit"] += 1
            payload = json.loads(cached_raw.decode("utf-8"))
            payload["cached"] = True
            payload["elapsed_ms"] = int((time.monotonic() - started) * 1000)
            return payload

        async def _run_batch(
            batch: list[str],
            engine_outcomes: dict[str, str],
            engine_results: dict[str, list[SearchResultItem]],
            deadline: float,
        ) -> bool:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not batch:
                return False
            tasks = {
                eng: asyncio.create_task(self._query_one_engine(eng, cleaned, lang=effective_lang, freshness=freshness))
                for eng in batch
            }
            _, pending = await asyncio.wait(tasks.values(), timeout=remaining)
            timed_out = bool(pending)
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for eng, task in tasks.items():
                if task in pending or task.cancelled():
                    engine_outcomes[eng] = EngineOutcome.TIMEOUT.value
                    self.engine_requests[(eng, EngineOutcome.TIMEOUT.value)] += 1
                    continue
                exc = task.exception()
                if exc is not None:
                    engine_outcomes[eng] = EngineOutcome.ERROR.value
                    self.engine_requests[(eng, EngineOutcome.ERROR.value)] += 1
                    continue
                outcome, items = task.result()
                engine_outcomes[eng] = outcome.value
                if items:
                    engine_results[eng] = items
            return timed_out

        async def _execute() -> dict[str, Any]:
            deadline = time.monotonic() + self.config.max_total_timeout
            engine_outcomes: dict[str, str] = {}
            engine_results: dict[str, list[SearchResultItem]] = {}

            # 1. Primary fan-out.
            partial = await _run_batch(primary, engine_outcomes, engine_results, deadline)

            # 2. If primary returned nothing and budget remains, try healthy fallback engines.
            if not engine_results and fallbacks and time.monotonic() < deadline:
                partial = await _run_batch(fallbacks, engine_outcomes, engine_results, deadline) or partial

            weights = {name: spec.weight for name, spec in self.engine_specs.items()}
            fused = rrf_fuse(engine_results, weights=weights, limit=effective_limit)

            # 3. Related normalized-query cache fallback when live engines returned nothing.
            if not fused:
                relaxed = relax_query(cleaned)
                if relaxed and relaxed != norm_query:
                    relaxed_key = cache_key(engine_sig, relaxed, effective_lang, str(effective_limit), freshness or "")
                    relaxed_raw = await self.cache.aget(relaxed_key)
                    if relaxed_raw is not None:
                        self.request_outcomes["relaxed_cache_hit"] += 1
                        rel_payload = json.loads(relaxed_raw.decode("utf-8"))
                        rel_payload["cached"] = True
                        rel_payload["elapsed_ms"] = int((time.monotonic() - started) * 1000)
                        return rel_payload

            # 4. Wikimedia API fallback when engines returned nothing and budget remains.
            if not fused and engines is None and time.monotonic() < deadline:
                try:
                    async with asyncio.timeout(max(1.0, deadline - time.monotonic())):
                        wiki_items = await self._wikimedia_fallback(
                            cleaned, is_zh=effective_lang.lower().startswith("zh"), limit=min(4, effective_limit)
                        )
                except TimeoutError:
                    wiki_items = []
                    partial = True
                if wiki_items:
                    engine_outcomes["wikimedia_fallback"] = EngineOutcome.OK.value
                    fused = rrf_fuse(
                        {"wikimedia_fallback": wiki_items},
                        weights={"wikimedia_fallback": 1.0},
                        limit=effective_limit,
                    )
                else:
                    engine_outcomes["wikimedia_fallback"] = EngineOutcome.EMPTY.value

            # 5. Distinguish "some engine answered empty" (200 []) from "every engine unavailable/cooldown" (503).
            if not fused:
                any_answered = any(
                    v in {EngineOutcome.OK.value, EngineOutcome.EMPTY.value} for v in engine_outcomes.values()
                )
                if not any_answered:
                    self.no_engine_available_total += 1
                    self.request_outcomes["no_engine_available"] += 1
                    min_retry_s = min(
                        (
                            rem
                            for eng in (*primary, *fallbacks)
                            for in_cd, rem in [self.health.is_in_cooldown(eng)]
                            if in_cd and rem > 0
                        ),
                        default=30.0,
                    )
                    raise SearchError(
                        503,
                        "no_engine_available",
                        f"All engines unavailable: {engine_outcomes}",
                        retry_after_ms=int(min_retry_s * 1000),
                    )

            self.request_outcomes["ok" if fused else "empty"] += 1
            result = {
                "query": cleaned,
                "cached": False,
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "results": fused,
                "engines": engine_outcomes,
                "truncated": False,
                "partial": partial,
            }
            ttl = self.config.cache_ttl if fused else self.config.negative_cache_ttl
            encoded = json.dumps(result, ensure_ascii=False).encode("utf-8")
            await self.cache.aput(key, encoded, ttl_seconds=ttl)
            relaxed = relax_query(cleaned)
            if fused and relaxed and relaxed != norm_query:
                relaxed_key = cache_key(engine_sig, relaxed, effective_lang, str(effective_limit), freshness or "")
                await self.cache.aput(relaxed_key, encoded, ttl_seconds=ttl)
            return result

        result, _ = await self._single_flight.do(key, _execute)
        return result

    def health_summary(self) -> dict[str, Any]:
        engines_status = self.health.snapshot(tuple(self.engine_specs))
        healthy_primary = any(
            engines_status[e]["state"] == "healthy"
            for e in (*PRIMARY_ENGLISH_ENGINES, *PRIMARY_CHINESE_ENGINES)
            if e in engines_status
        )
        return {
            "status": "ok" if healthy_primary else "degraded",
            "engines": engines_status,
        }
