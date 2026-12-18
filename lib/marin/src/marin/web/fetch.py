# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SSRF-safe, robots-respecting web page fetcher with readable-text extraction."""

import asyncio
import ipaddress
import json
import logging
import re
import socket
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup, FeatureNotFound

from marin.web.cache import DEFAULT_USER_AGENT, SingleFlight, SqliteByteCache, cache_key

logger = logging.getLogger(__name__)

EXTRACTOR_VERSION = "bs4-v1"
HostResolver = Callable[[str, int], Awaitable[Sequence[str]]]
_ALLOWED_SCHEMES = frozenset({"http", "https"})
_ALLOWED_PORTS = frozenset({80, 443})
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_BLOCKED_HOST_SUFFIXES = (
    ".svc.cluster.local",
    ".cluster.local",
    ".internal",
    ".local",
    ".localhost",
    ".oa.dev",
)
_BLOCKED_EXACT_HOSTS = frozenset({"localhost", "metadata.google.internal", "metadata"})
_BLOCKED_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),  # CGNAT
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),  # link-local / cloud metadata
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("224.0.0.0/4"),  # multicast
    ipaddress.ip_network("240.0.0.0/4"),  # reserved
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),  # IPv6 ULA
    ipaddress.ip_network("fe80::/10"),  # IPv6 link-local
    ipaddress.ip_network("ff00::/8"),  # IPv6 multicast
)
_NOISE_TAGS = ("script", "style", "noscript", "svg", "iframe", "canvas", "form", "button", "nav", "footer", "aside")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True, slots=True)
class FetchConfig:
    cache_path: Path
    max_cache_bytes: int = 4 * 1024 * 1024 * 1024
    cache_ttl: float = 86400.0
    robots_ttl: float = 86400.0
    max_raw_bytes: int = 3 * 1024 * 1024
    max_text_bytes: int = 1024 * 1024
    default_max_chars: int = 20_000
    timeout: float = 15.0
    max_total_timeout: float = 20.0
    max_redirects: int = 5
    max_crawl_delay: float = 5.0
    user_agent: str = DEFAULT_USER_AGENT
    extra_blocked_cidrs: tuple[str, ...] = ()


class FetchError(Exception):
    """Typed fetch error mapped directly to an HTTP response by the gateway."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class ResolvedTarget:
    url: str
    scheme: str
    host: str
    port: int
    pinned_ip: str
    path_and_query: str

    @property
    def pinned_url(self) -> str:
        ip_literal = f"[{self.pinned_ip}]" if ":" in self.pinned_ip else self.pinned_ip
        default_port = 443 if self.scheme == "https" else 80
        host_port = ip_literal if self.port == default_port else f"{ip_literal}:{self.port}"
        return f"{self.scheme}://{host_port}{self.path_and_query}"

    @property
    def host_header(self) -> str:
        default_port = 443 if self.scheme == "https" else 80
        return self.host if self.port == default_port else f"{self.host}:{self.port}"


def _is_blocked_ip(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
    extra_networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...],
) -> bool:
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    ):
        return True
    for net in (*_BLOCKED_NETWORKS, *extra_networks):
        if addr.version == net.version and addr in net:
            return True
    return False


def _is_blocked_hostname(host: str) -> bool:
    lowered = host.lower().rstrip(".")
    if not lowered or lowered in _BLOCKED_EXACT_HOSTS:
        return True
    return any(lowered.endswith(suffix) for suffix in _BLOCKED_HOST_SUFFIXES)


async def resolve_and_validate_url(
    url: str,
    *,
    extra_networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (),
    resolver: HostResolver | None = None,
) -> ResolvedTarget:
    """Validate URL scheme/host/port, resolve DNS, reject private targets, and pin one IP."""
    cleaned = url.strip()
    if not cleaned or len(cleaned) > 4096:
        raise FetchError(422, "bad_url", "URL is empty or exceeds 4096 characters")
    parts = urlsplit(cleaned)
    scheme = parts.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise FetchError(422, "bad_url", f"Unsupported URL scheme: {scheme or '(empty)'}")
    if parts.username is not None or parts.password is not None:
        raise FetchError(422, "bad_url", "URL credentials are not allowed")
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        raise FetchError(422, "bad_url", "URL has no host")
    try:
        port = parts.port
    except ValueError as exc:
        raise FetchError(422, "bad_url", f"Invalid URL port: {exc}") from exc
    if port is None:
        port = 443 if scheme == "https" else 80
    elif port not in _ALLOWED_PORTS:
        raise FetchError(422, "blocked_destination", f"Port {port} is not allowed (only 80/443)")

    if _is_blocked_hostname(host):
        raise FetchError(422, "blocked_destination", f"Destination host is blocked: {host}")

    # Direct IP literal check before DNS lookup.
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None

    if literal is not None:
        if _is_blocked_ip(literal, extra_networks):
            raise FetchError(422, "blocked_destination", f"Destination IP is blocked: {literal}")
        ips = [str(literal)]
    else:
        loop = asyncio.get_running_loop()
        try:
            if resolver is not None:
                ips = list(await resolver(host, port))
            else:
                infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
                ips = list(dict.fromkeys(str(info[4][0]) for info in infos))
        except OSError as exc:
            raise FetchError(422, "bad_url", f"DNS resolution failed for {host}: {exc}") from exc
        if not ips:
            raise FetchError(422, "bad_url", f"DNS resolution returned no addresses for {host}")
        clean_ips: list[str] = []
        for raw_ip in ips:
            base_ip = raw_ip.split("%", 1)[0]
            try:
                addr = ipaddress.ip_address(base_ip)
            except ValueError as exc:
                raise FetchError(422, "blocked_destination", f"Host {host} returned invalid IP {raw_ip!r}") from exc
            if _is_blocked_ip(addr, extra_networks):
                raise FetchError(422, "blocked_destination", f"Host {host} resolves to blocked IP {addr}")
            clean_ips.append(str(addr))
        ips = clean_ips

    # Prefer IPv4 when both IPv4 and IPv6 are returned.
    pinned_ip = next((ip for ip in ips if ":" not in ip), ips[0])
    path = parts.path or "/"
    path_and_query = f"{path}?{parts.query}" if parts.query else path
    return ResolvedTarget(
        url=cleaned,
        scheme=scheme,
        host=host,
        port=port,
        pinned_ip=pinned_ip,
        path_and_query=path_and_query,
    )


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    """Readable text extracted from an HTTP response body."""

    title: str | None
    text: str
    via: str


def extract_readable_text(body: bytes, *, content_type: str) -> ExtractedPage:
    """Extract readable text from HTML, plain text, or JSON responses."""
    mime = content_type.split(";", 1)[0].strip().lower()
    decoded = body.decode("utf-8", errors="replace")
    sample = decoded[:4096]
    if sample:
        ctrl = sum(1 for ch in sample if ord(ch) < 32 and ch not in "\t\n\r")
        if ctrl / len(sample) > 0.02:
            raise FetchError(502, "undecodable_body", "Response body appears binary or undecodable")

    if mime in {"text/plain", "text/markdown", "application/json", "text/csv"}:
        return ExtractedPage(title=None, text=decoded.replace("\x00", "").strip(), via="plain")

    try:
        soup = BeautifulSoup(decoded, "lxml")
    except FeatureNotFound:
        soup = BeautifulSoup(decoded, "html.parser")

    title: str | None = None
    if soup.title and soup.title.string:
        title = " ".join(soup.title.string.split()).strip() or None

    for tag in soup.find_all(_NOISE_TAGS):
        tag.decompose()

    root = soup.find("article") or soup.find("main") or soup.body or soup
    if root is not soup.body and soup.body is not None:
        # Fall back to body if <article>/<main> is suspiciously tiny (e.g., stub wrapper).
        if len(root.get_text(" ", strip=True)) < 200 and len(soup.body.get_text(" ", strip=True)) > 400:
            root = soup.body

    lines: list[str] = []
    for raw_line in root.get_text("\n").splitlines():
        cleaned_line = " ".join(raw_line.split()).strip()
        if cleaned_line:
            lines.append(cleaned_line)
    text = _BLANK_LINES_RE.sub("\n\n", "\n".join(lines)).replace("\x00", "").strip()
    if title and not text.startswith(title):
        text = f"# {title}\n\n{text}" if text else f"# {title}"
    return ExtractedPage(title=title, text=text, via="readability")


def _truncate_utf8(text: str, *, max_chars: int, max_bytes: int) -> tuple[str, bool]:
    """Truncate text to at most ``max_chars`` characters and ``max_bytes`` UTF-8 bytes."""
    truncated = False
    if len(text) > max_chars:
        text = text[:max_chars]
        truncated = True
    encoded = text.encode("utf-8")
    if len(encoded) > max_bytes:
        text = encoded[:max_bytes].decode("utf-8", errors="ignore")
        truncated = True
    return text, truncated


@dataclass
class _RobotsEntry:
    parser: RobotFileParser | None
    expires_at: float
    crawl_delay: float


class WebFetcher:
    """SSRF-safe, robots-respecting URL fetcher with caching, single-flight, and metrics."""

    def __init__(
        self,
        config: FetchConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
        resolver: HostResolver | None = None,
    ) -> None:
        self.config = config
        self._extra_networks = tuple(ipaddress.ip_network(cidr) for cidr in config.extra_blocked_cidrs)
        self._resolver = resolver
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.AsyncClient(
                timeout=httpx.Timeout(config.timeout),
                follow_redirects=False,
                trust_env=False,
                headers={
                    "User-Agent": config.user_agent,
                    "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,application/json;q=0.8,*/*;q=0.5",
                },
            )
        )
        self.cache = SqliteByteCache(config.cache_path, config.max_cache_bytes)
        self._single_flight = SingleFlight()
        self._robots_single_flight = SingleFlight()
        self._robots: dict[str, _RobotsEntry] = {}
        self._host_last_fetch: dict[str, float] = {}
        self._host_locks: dict[str, asyncio.Lock] = {}
        self.outcomes: Counter[str] = Counter()
        self.bytes_in = 0
        self.bytes_out = 0
        self.redirects = 0

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
        self.cache.close()

    async def _raw_get_pinned(self, target: ResolvedTarget, *, max_bytes: int) -> tuple[int, dict[str, str], bytes]:
        headers = {
            "Host": target.host_header,
            "User-Agent": self.config.user_agent,
        }
        extensions = {"sni_hostname": target.host} if target.scheme == "https" else {}
        try:
            async with self._client.stream(
                "GET",
                target.pinned_url,
                headers=headers,
                extensions=extensions,
                timeout=self.config.timeout,
            ) as response:
                content_length = response.headers.get("content-length")
                if content_length and content_length.isdigit() and int(content_length) > max_bytes:
                    raise FetchError(413, "too_large", f"Response Content-Length exceeds {max_bytes} bytes")
                buf = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(buf) + len(chunk) > max_bytes:
                        raise FetchError(413, "too_large", f"Response body exceeds {max_bytes} bytes")
                    buf.extend(chunk)
                self.bytes_in += len(buf)
                return response.status_code, dict(response.headers), bytes(buf)
        except FetchError:
            raise
        except httpx.TimeoutException as exc:
            raise FetchError(504, "upstream_timeout", f"Upstream request timed out: {target.host}") from exc
        except httpx.HTTPError as exc:
            raise FetchError(502, "upstream_error", f"Upstream transport error: {type(exc).__name__}") from exc

    async def _get_robots(self, target: ResolvedTarget) -> _RobotsEntry:
        origin = f"{target.scheme}://{target.host_header}"
        now = time.time()
        cached = self._robots.get(origin)
        if cached is not None and cached.expires_at > now:
            return cached

        async def _load() -> _RobotsEntry:
            robots_url = f"{origin}/robots.txt"
            try:
                robots_target = await resolve_and_validate_url(
                    robots_url, extra_networks=self._extra_networks, resolver=self._resolver
                )
                status, _, body = await self._raw_get_pinned(robots_target, max_bytes=256 * 1024)
            except FetchError:
                entry = _RobotsEntry(None, time.time() + 3600.0, 0.0)
                self._robots[origin] = entry
                return entry
            if status != 200:
                entry = _RobotsEntry(None, time.time() + self.config.robots_ttl, 0.0)
                self._robots[origin] = entry
                return entry
            parser = RobotFileParser()
            parser.parse(body.decode("utf-8", errors="replace").splitlines())
            delay = parser.crawl_delay(self.config.user_agent) or parser.crawl_delay("*") or 0.0
            try:
                capped_delay = min(max(0.0, float(delay)), self.config.max_crawl_delay)
            except (TypeError, ValueError):
                capped_delay = 0.0
            entry = _RobotsEntry(parser, time.time() + self.config.robots_ttl, capped_delay)
            self._robots[origin] = entry
            return entry

        entry, _ = await self._robots_single_flight.do(origin, _load)
        return entry

    async def _respect_robots(self, target: ResolvedTarget) -> None:
        entry = await self._get_robots(target)
        if entry.parser is not None and not entry.parser.can_fetch(self.config.user_agent, target.url):
            raise FetchError(422, "robots_disallowed", f"robots.txt disallows fetching {target.url}")
        if entry.crawl_delay > 0:
            lock = self._host_locks.setdefault(target.host, asyncio.Lock())
            async with lock:
                last = self._host_last_fetch.get(target.host, 0.0)
                wait = entry.crawl_delay - (time.monotonic() - last)
                if wait > 0:
                    await asyncio.sleep(wait)
                self._host_last_fetch[target.host] = time.monotonic()

    async def fetch(self, url: str, *, max_chars: int | None = None) -> dict[str, Any]:
        """Fetch ``url`` safely, extract readable text, and cache the result."""
        started = time.monotonic()
        effective_max = self.config.default_max_chars if max_chars is None else max(1, max_chars)

        # Always validate initial URL before cache lookup so SSRF attempts fail fast.
        initial_target = await resolve_and_validate_url(
            url, extra_networks=self._extra_networks, resolver=self._resolver
        )
        key = cache_key(initial_target.url, EXTRACTOR_VERSION, str(effective_max))
        cached_raw = await self.cache.aget(key)
        if cached_raw is not None:
            self.outcomes["cache_hit"] += 1
            payload = json.loads(cached_raw.decode("utf-8"))
            payload["cached"] = True
            payload["elapsed_ms"] = int((time.monotonic() - started) * 1000)
            return payload

        async def _execute() -> dict[str, Any]:
            try:
                async with asyncio.timeout(self.config.max_total_timeout):
                    current_target = initial_target
                    hops = 0
                    while True:
                        await self._respect_robots(current_target)
                        status, headers, body = await self._raw_get_pinned(
                            current_target, max_bytes=self.config.max_raw_bytes
                        )
                        if status in _REDIRECT_STATUSES and "location" in {k.lower() for k in headers}:
                            hops += 1
                            self.redirects += 1
                            if hops > self.config.max_redirects:
                                raise FetchError(
                                    502, "upstream_error", f"Too many redirects (> {self.config.max_redirects})"
                                )
                            location = next(v for k, v in headers.items() if k.lower() == "location")
                            next_url = urljoin(current_target.url, location)
                            current_target = await resolve_and_validate_url(
                                next_url, extra_networks=self._extra_networks, resolver=self._resolver
                            )
                            continue
                        break
            except TimeoutError as exc:
                raise FetchError(
                    504,
                    "upstream_timeout",
                    f"Fetch exceeded total deadline ({self.config.max_total_timeout:.0f}s): {initial_target.host}",
                ) from exc

            content_type = next((v for k, v in headers.items() if k.lower() == "content-type"), "text/html")
            extracted = extract_readable_text(body, content_type=content_type)
            text, truncated = _truncate_utf8(
                extracted.text, max_chars=effective_max, max_bytes=self.config.max_text_bytes
            )
            self.bytes_out += len(text.encode("utf-8"))
            result = {
                "url": current_target.url,
                "status": status,
                "title": extracted.title,
                "content_type": content_type.split(";", 1)[0].strip().lower(),
                "text": text,
                "chars": len(text),
                "truncated": truncated,
                "cached": False,
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "via": extracted.via,
            }
            if 200 <= status < 300:
                encoded = json.dumps(result, ensure_ascii=False).encode("utf-8")
                await self.cache.aput(key, encoded, ttl_seconds=self.config.cache_ttl)
                if current_target.url != initial_target.url:
                    final_key = cache_key(current_target.url, EXTRACTOR_VERSION, str(effective_max))
                    await self.cache.aput(final_key, encoded, ttl_seconds=self.config.cache_ttl)
            self.outcomes[f"http_{status}"] += 1
            return result

        try:
            result, _ = await self._single_flight.do(key, _execute)
            return result
        except FetchError as exc:
            self.outcomes[exc.code] += 1
            raise
