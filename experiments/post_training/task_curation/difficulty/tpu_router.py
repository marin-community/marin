# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stream each solver request to a qualified direct TPU slice."""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager

import httpx
from marin.inference.http_proxy import forwardable_request_headers, forwardable_response_headers
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

LOGGER = logging.getLogger(__name__)

# A slice whose connection just failed stays deselected briefly, so live traffic
# stops paying one refused connect per request while the supervisor withdraws it.
CONNECT_COOLDOWN = 15.0


def _fail_closed(reason: str, **fields: object) -> JSONResponse:
    LOGGER.warning("DIFFICULTY_ROUTER_FAIL_CLOSED %s", json.dumps({"reason": reason, **fields}, sort_keys=True))
    return JSONResponse({"error": "qualified TPU slice unavailable"}, status_code=503)


def pool_router(
    names: Callable[[], Sequence[str]],
    resolve: Callable[[str], str],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Starlette:
    if not isinstance(names, Callable):  # type: ignore[arg-type]
        raise ValueError("A solver router needs a qualified slice provider")
    pending: dict[str, int] = {}
    failed_until: dict[str, float] = {}
    client = httpx.AsyncClient(
        timeout=1800,
        transport=transport,
        # A pooled keepalive connection that the slice closes while idle races the
        # checkout: the FIN may not have arrived when httpx picks the connection, so
        # the request is sent and the read fails with a non-connect error. For a POST
        # that error is correctly NOT replayable (the request may have been accepted),
        # so it fails closed. Reusing no connections removes the race entirely; on a
        # private network a fresh connect per request is noise against minute-long
        # streams. A connection that dies mid-request still fails closed.
        limits=httpx.Limits(max_connections=256, max_keepalive_connections=0),
    )

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        async with client:
            yield

    async def forward(request: Request):
        # One event loop owns these counters; increment before awaiting discovery or I/O.
        candidates = tuple(names())
        if not candidates:
            return _fail_closed("no_qualified_slices")
        now = time.monotonic()
        # Deselected slices recover after their cooldown; with every slice cooling
        # down, retry the full set rather than fail the request instantly.
        available = [name for name in candidates if now >= failed_until.get(name, 0.0)] or list(candidates)
        # GETs are idempotent: any failure before the response arrives may be retried
        # on another slice. A POST is only replayed when the connection was never
        # established, so possibly accepted work is never duplicated.
        replayable = request.method == "GET"
        body = await request.body()
        remaining = list(available)
        while remaining:
            selected = min(remaining, key=lambda name: pending.get(name, 0))
            remaining.remove(selected)
            pending[selected] = pending.get(selected, 0) + 1
            upstream = None
            try:
                address = await asyncio.to_thread(resolve, selected)
            except Exception as e:
                # Discovery failed before any contact; every method may move on.
                LOGGER.warning(
                    "DIFFICULTY_ROUTER_RESOLVE_FAILED %s",
                    json.dumps({"slice": selected, "error": type(e).__name__}, sort_keys=True),
                )
                pending[selected] -= 1
                failed_until[selected] = time.monotonic() + CONNECT_COOLDOWN
                continue
            try:
                url = address.rstrip("/") + request.url.path
                if request.url.query:
                    url += "?" + request.url.query
                upstream = await client.send(
                    client.build_request(
                        request.method, url, content=body, headers=forwardable_request_headers(request.headers)
                    ),
                    stream=True,
                )
            except (httpx.ConnectError, httpx.ConnectTimeout):
                # The connection never carried the request: nothing reached the
                # slice, so this request is safe to route to another qualified one.
                pending[selected] -= 1
                failed_until[selected] = time.monotonic() + CONNECT_COOLDOWN
                if upstream is not None:
                    await upstream.aclose()
                continue
            except Exception as e:
                pending[selected] -= 1
                if upstream is not None:
                    await upstream.aclose()
                failed_until[selected] = time.monotonic() + CONNECT_COOLDOWN
                if not replayable:
                    # Never replay a possibly accepted POST; the existing runtime owns retry accounting.
                    return _fail_closed(
                        "post_failed_after_contact", slice=selected, error=type(e).__name__, pending=dict(pending)
                    )
                continue
            failed_until.pop(selected, None)
            if upstream.status_code >= 500 and replayable and remaining:
                # An idempotent request rejected by one slice may try another; a
                # possibly accepted POST is streamed back for the client's retry
                # accounting to own.
                await upstream.aclose()
                pending[selected] -= 1
                failed_until[selected] = time.monotonic() + CONNECT_COOLDOWN
                continue

            async def chunks(upstream: httpx.Response = upstream, selected: str = selected):
                try:
                    async for block in upstream.aiter_raw():
                        yield block
                finally:
                    await upstream.aclose()
                    pending[selected] -= 1

            return StreamingResponse(
                chunks(), status_code=upstream.status_code, headers=forwardable_response_headers(upstream.headers)
            )
        return _fail_closed("all_slices_failed", method=request.method, pending=dict(pending))

    return Starlette(routes=[Route("/{path:path}", forward, methods=["GET", "POST"])], lifespan=lifespan)
