# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stream each solver request to a qualified direct TPU slice."""

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager

import httpx
from marin.inference.http_proxy import forwardable_request_headers, forwardable_response_headers
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

# A slice whose connection just failed stays deselected briefly, so live traffic
# stops paying one refused connect per request while the supervisor withdraws it.
CONNECT_COOLDOWN_SECONDS = 15.0


def pool_router(
    names: Sequence[str] | Callable[[], Sequence[str]],
    resolve: Callable[[str], str],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Starlette:
    if not callable(names) and not names:
        raise ValueError("A solver router needs qualified slice endpoints")
    pending: dict[str, int] = {}
    failed_until: dict[str, float] = {}
    client = httpx.AsyncClient(timeout=1800, transport=transport, limits=httpx.Limits(max_connections=256))

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        async with client:
            yield

    async def forward(request: Request):
        # One event loop owns these counters; increment before awaiting discovery or I/O.
        candidates = tuple(names() if callable(names) else names)
        if not candidates:
            return JSONResponse({"error": "qualified TPU slice unavailable"}, status_code=503)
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
            except Exception:
                # Discovery failed before any contact; every method may move on.
                pending[selected] -= 1
                failed_until[selected] = time.monotonic() + CONNECT_COOLDOWN_SECONDS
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
                failed_until[selected] = time.monotonic() + CONNECT_COOLDOWN_SECONDS
                if upstream is not None:
                    await upstream.aclose()
                continue
            except Exception:
                pending[selected] -= 1
                if upstream is not None:
                    await upstream.aclose()
                failed_until[selected] = time.monotonic() + CONNECT_COOLDOWN_SECONDS
                if not replayable:
                    # Never replay a possibly accepted POST; the existing runtime owns retry accounting.
                    return JSONResponse({"error": "qualified TPU slice unavailable"}, status_code=503)
                continue
            failed_until.pop(selected, None)
            if upstream.status_code >= 500 and replayable and remaining:
                # An idempotent request rejected by one slice may try another; a
                # possibly accepted POST is streamed back for the client's retry
                # accounting to own.
                await upstream.aclose()
                pending[selected] -= 1
                failed_until[selected] = time.monotonic() + CONNECT_COOLDOWN_SECONDS
                continue

            async def chunks():
                try:
                    async for block in upstream.aiter_raw():
                        yield block
                finally:
                    await upstream.aclose()
                    pending[selected] -= 1

            return StreamingResponse(
                chunks(), status_code=upstream.status_code, headers=forwardable_response_headers(upstream.headers)
            )
        return JSONResponse({"error": "qualified TPU slice unavailable"}, status_code=503)

    return Starlette(routes=[Route("/{path:path}", forward, methods=["GET", "POST"])], lifespan=lifespan)
