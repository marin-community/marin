# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replayable web search and extraction."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol, override

import httpx

from taskforge.effects.events import Event, Fingerprint, ReplayPolicy, digest
from taskforge.effects.issues import Hold, Transient
from taskforge.resources.execution import Notify, retry_effect


class WebBackend(StrEnum):
    PARALLEL = "parallel"
    KEYLESS = "keyless"


@dataclass(frozen=True, slots=True)
class WebSearch(Event[str]):
    query: str


@dataclass(frozen=True, slots=True)
class WebFetch(Event[str]):
    url: str


class WebClient(Protocol):
    def fingerprint(self) -> Fingerprint: ...
    async def search(self, query: str) -> str: ...
    async def fetch(self, url: str) -> str: ...


@dataclass(frozen=True, slots=True)
class ParallelWeb(WebClient):
    """The caller owns the httpx client and its API-key header and timeout."""

    client: httpx.AsyncClient

    @override
    def fingerprint(self) -> Fingerprint:
        return Fingerprint("web", digest(str(self.client.base_url)), ReplayPolicy.CACHE)

    async def _post(self, path: str, body: Mapping[str, object]) -> str:
        try:
            response = await self.client.post(path, json=dict(body))
            response.raise_for_status()
        except httpx.TransportError as error:
            raise Transient("Web transport unavailable") from error
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 429 or error.response.status_code >= 500:
                raise Transient(f"Web status {error.response.status_code}") from error
            if error.response.status_code in (401, 403):
                raise Hold(f"Web credentials rejected: {error.response.status_code}") from error
            return f"Web request rejected ({error.response.status_code}): {error.response.text}"
        return response.text

    @override
    async def search(self, query: str) -> str:
        return await self._post("/search", {"objective": query, "search_queries": [query]})

    @override
    async def fetch(self, url: str) -> str:
        return await self._post("/extract", {"urls": [url]})


def _is_keyless_error_envelope(text: str) -> bool:
    """Return True when ``text`` parses as the keyless gateway's JSON error envelope."""
    try:
        parsed = json.loads(text)
    except ValueError:
        return False
    return isinstance(parsed, dict) and isinstance(parsed.get("error"), str) and isinstance(parsed.get("message"), str)


@dataclass(frozen=True, slots=True)
class KeylessWeb(WebClient):
    """Search and fetch through Marin's keyless HTTP services; caller owns ``client``.

    ``search_url`` and ``fetch_url`` may contain capability tokens and are excluded from
    ``repr`` and ``fingerprint`` so token re-minting never invalidates replay caches.
    """

    client: httpx.AsyncClient
    search_url: str = field(repr=False)
    fetch_url: str = field(repr=False)
    identity: str

    @override
    def fingerprint(self) -> Fingerprint:
        return Fingerprint("web", digest(self.identity), ReplayPolicy.CACHE)

    async def _post(self, endpoint: str, body: Mapping[str, object]) -> str:
        try:
            response = await self.client.post(endpoint, json=dict(body))
        except httpx.TransportError as error:
            raise Transient("Web transport unavailable") from error
        if response.status_code in (401, 403):
            raise Hold(f"Web credentials rejected: {response.status_code}")
        if response.is_success:
            return response.text
        # Structured gateway error envelopes (422, 429, 503, 504) are returned to the model as
        # tool results rather than raising Transient, which would Restart and discard the episode.
        if _is_keyless_error_envelope(response.text):
            return response.text
        if response.status_code >= 500 or response.status_code == 429:
            raise Transient(f"Web status {response.status_code}")
        return f"Web request rejected ({response.status_code}): {response.text}"

    @override
    async def search(self, query: str) -> str:
        base = self.search_url.rstrip("/")
        endpoint = base if base.endswith("/v1/search") else f"{base}/v1/search"
        return await self._post(endpoint, {"query": query})

    @override
    async def fetch(self, url: str) -> str:
        base = self.fetch_url.rstrip("/")
        endpoint = base if base.endswith("/v1/fetch") else f"{base}/v1/fetch"
        return await self._post(endpoint, {"url": url})


class FakeWeb(WebClient):
    def __init__(self, searches: Mapping[str, str], pages: Mapping[str, str], *, identity: str = "fake") -> None:
        self.searches, self.pages, self.identity = dict(searches), dict(pages), identity
        self.requests: list[WebSearch | WebFetch] = []

    @override
    def fingerprint(self) -> Fingerprint:
        return Fingerprint("web", self.identity, ReplayPolicy.CACHE)

    @override
    async def search(self, query: str) -> str:
        self.requests.append(WebSearch(query))
        return self.searches[query]

    @override
    async def fetch(self, url: str) -> str:
        self.requests.append(WebFetch(url))
        return self.pages[url]


async def search(event: WebSearch, client: WebClient, *, notify: Notify) -> str:
    return await retry_effect(event, lambda: client.search(event.query), notify)


async def fetch(event: WebFetch, client: WebClient, *, notify: Notify) -> str:
    return await retry_effect(event, lambda: client.fetch(event.url), notify)
