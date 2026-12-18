# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Starlette HTTP gateway for keyless web search and fetch services."""

import json
import logging
import time
import uuid
from enum import StrEnum
from typing import Any

from starlette.applications import Starlette
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from marin.web.cache import CallerBudget
from marin.web.fetch import FetchError, WebFetcher
from marin.web.search_service import SearchError, WebSearcher

logger = logging.getLogger(__name__)
GATEWAY_VERSION = "0.1.0"
MAX_REQUEST_BODY_BYTES = 16 * 1024


class ServiceRole(StrEnum):
    SEARCH = "search"
    FETCH = "fetch"
    BOTH = "both"


def _error_response(
    status: int,
    code: str,
    message: str,
    *,
    retry_after_ms: int = 0,
    request_id: str | None = None,
) -> JSONResponse:
    headers = {"X-Request-Id": request_id} if request_id else {}
    return JSONResponse(
        {"error": code, "message": message, "retry_after_ms": retry_after_ms},
        status_code=status,
        headers=headers,
    )


def _format_metrics(searcher: WebSearcher | None, fetcher: WebFetcher | None) -> str:
    lines: list[str] = []
    if searcher is not None:
        lines.append("# TYPE search_upstream_requests_total counter")
        lines.append(f"search_upstream_requests_total {sum(searcher.engine_latency_count.values())}")
        lines.append("# TYPE websearch_no_engine_available_total counter")
        lines.append(f"websearch_no_engine_available_total {searcher.no_engine_available_total}")
        lines.append("# TYPE websearch_requests_total counter")
        for outcome, count in sorted(searcher.request_outcomes.items()):
            lines.append(f'websearch_requests_total{{outcome="{outcome}"}} {count}')
        lines.append("# TYPE websearch_engine_cooldown_seconds gauge")
        for engine, info in sorted(searcher.health.snapshot(tuple(searcher.engine_specs)).items()):
            lines.append(f'websearch_engine_cooldown_seconds{{engine="{engine}"}} {info["cooldown_remaining_s"]}')
        lines.append("# TYPE websearch_engine_requests_total counter")
        for (engine, outcome), count in sorted(searcher.engine_requests.items()):
            lines.append(f'websearch_engine_requests_total{{engine="{engine}",outcome="{outcome}"}} {count}')
        lines.append("# TYPE websearch_engine_latency_seconds_sum counter")
        for engine, total in sorted(searcher.engine_latency_sum.items()):
            lines.append(f'websearch_engine_latency_seconds_sum{{engine="{engine}"}} {total:.6f}')
        lines.append("# TYPE websearch_engine_latency_seconds_count counter")
        for engine, count in sorted(searcher.engine_latency_count.items()):
            lines.append(f'websearch_engine_latency_seconds_count{{engine="{engine}"}} {count}')
        lines.append("# TYPE websearch_cache_hits_total counter")
        lines.append(f"websearch_cache_hits_total {searcher.cache.hits}")
        lines.append("# TYPE websearch_cache_misses_total counter")
        lines.append(f"websearch_cache_misses_total {searcher.cache.misses}")
        lines.append("# TYPE websearch_cache_bytes gauge")
        lines.append(f"websearch_cache_bytes {searcher.cache.total_bytes()}")
        lines.append("# TYPE websearch_queue_wait_seconds_sum counter")
        lines.append(f"websearch_queue_wait_seconds_sum {searcher.queue_wait_sum:.6f}")
        lines.append("# TYPE websearch_queue_wait_seconds_count counter")
        lines.append(f"websearch_queue_wait_seconds_count {searcher.queue_wait_count}")
        lines.append("# TYPE websearch_upstream_inflight gauge")
        for engine, bucket in sorted(searcher._buckets.items()):
            lines.append(f'websearch_upstream_inflight{{engine="{engine}"}} {bucket.inflight}')

    if fetcher is not None:
        lines.append("# TYPE webfetch_outcomes_total counter")
        for outcome, count in sorted(fetcher.outcomes.items()):
            lines.append(f'webfetch_outcomes_total{{outcome="{outcome}"}} {count}')
        lines.append("# TYPE webfetch_bytes_in_total counter")
        lines.append(f"webfetch_bytes_in_total {fetcher.bytes_in}")
        lines.append("# TYPE webfetch_bytes_out_total counter")
        lines.append(f"webfetch_bytes_out_total {fetcher.bytes_out}")
        lines.append("# TYPE webfetch_redirects_total counter")
        lines.append(f"webfetch_redirects_total {fetcher.redirects}")
        lines.append("# TYPE webfetch_cache_hits_total counter")
        lines.append(f"webfetch_cache_hits_total {fetcher.cache.hits}")
        lines.append("# TYPE webfetch_cache_misses_total counter")
        lines.append(f"webfetch_cache_misses_total {fetcher.cache.misses}")
        lines.append("# TYPE webfetch_cache_bytes gauge")
        lines.append(f"webfetch_cache_bytes {fetcher.cache.total_bytes()}")
    return "\n".join(lines) + "\n"


def create_app(
    *,
    role: ServiceRole,
    searcher: WebSearcher | None = None,
    fetcher: WebFetcher | None = None,
    search_budget: CallerBudget | None = None,
    fetch_budget: CallerBudget | None = None,
) -> Starlette:
    """Create the Starlette ASGI app for the requested service role."""
    if role in {ServiceRole.SEARCH, ServiceRole.BOTH} and searcher is None:
        raise ValueError("searcher is required for search/both roles")
    if role in {ServiceRole.FETCH, ServiceRole.BOTH} and fetcher is None:
        raise ValueError("fetcher is required for fetch/both roles")

    started_at = time.monotonic()

    async def _read_json_body(request: Request, req_id: str, err_code: str) -> tuple[Any | None, Response | None]:
        raw = await request.body()
        if len(raw) > MAX_REQUEST_BODY_BYTES:
            return None, _error_response(
                413, "too_large", f"Request body exceeds {MAX_REQUEST_BODY_BYTES} bytes", request_id=req_id
            )
        try:
            return json.loads(raw), None
        except Exception:
            return None, _error_response(422, err_code, "Invalid JSON body", request_id=req_id)

    async def handle_search(request: Request) -> Response:
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        headers = {"X-Request-Id": req_id}
        if search_budget is not None:
            caller = request.headers.get("x-caller", "").strip()
            if caller:
                allowed, _, retry_ms = search_budget.consume(caller)
                if not allowed:
                    return _error_response(
                        429,
                        "budget_exhausted",
                        f"Caller {caller!r} exceeded search budget",
                        retry_after_ms=retry_ms,
                        request_id=req_id,
                    )
        body, err = await _read_json_body(request, req_id, "bad_request")
        if err is not None:
            return err
        if not isinstance(body, dict) or not isinstance(body.get("query"), str):
            return _error_response(422, "bad_request", "Missing string field 'query'", request_id=req_id)

        limit = body.get("limit")
        if limit is not None and (type(limit) is not int):
            return _error_response(422, "bad_request", "Field 'limit' must be an integer", request_id=req_id)
        lang = body.get("lang", "auto")
        if not isinstance(lang, str):
            return _error_response(422, "bad_request", "Field 'lang' must be a string", request_id=req_id)
        engines = body.get("engines")
        if engines is not None and (not isinstance(engines, list) or not all(isinstance(e, str) for e in engines)):
            return _error_response(422, "bad_request", "Field 'engines' must be a list of strings", request_id=req_id)
        freshness = body.get("freshness")
        if freshness is not None and not isinstance(freshness, str):
            return _error_response(422, "bad_request", "Field 'freshness' must be a string or null", request_id=req_id)

        assert searcher is not None
        try:
            result = await searcher.search(
                body["query"],
                limit=limit,
                lang=lang,
                engines=engines,
                freshness=freshness,
            )
        except SearchError as exc:
            return _error_response(
                exc.status_code, exc.code, exc.message, retry_after_ms=exc.retry_after_ms, request_id=req_id
            )
        return JSONResponse(result, headers=headers)

    async def handle_fetch(request: Request) -> Response:
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        headers = {"X-Request-Id": req_id}
        if fetch_budget is not None:
            caller = request.headers.get("x-caller", "").strip()
            if caller:
                allowed, _, retry_ms = fetch_budget.consume(caller)
                if not allowed:
                    return _error_response(
                        429,
                        "budget_exhausted",
                        f"Caller {caller!r} exceeded fetch budget",
                        retry_after_ms=retry_ms,
                        request_id=req_id,
                    )
        body, err = await _read_json_body(request, req_id, "bad_url")
        if err is not None:
            return err
        if not isinstance(body, dict) or not isinstance(body.get("url"), str):
            return _error_response(422, "bad_url", "Missing string field 'url'", request_id=req_id)
        max_chars = body.get("max_chars")
        if max_chars is not None and type(max_chars) is not int:
            return _error_response(422, "bad_url", "Field 'max_chars' must be an integer", request_id=req_id)

        assert fetcher is not None
        try:
            result = await fetcher.fetch(body["url"], max_chars=max_chars)
        except FetchError as exc:
            return _error_response(exc.status_code, exc.code, exc.message, request_id=req_id)
        return JSONResponse(result, headers=headers)

    async def handle_healthz(_request: Request) -> Response:
        summary: dict[str, Any] = {
            "status": "ok",
            "role": role.value,
            "version": GATEWAY_VERSION,
            "uptime_s": round(time.monotonic() - started_at, 1),
        }
        if searcher is not None:
            s_health = searcher.health_summary()
            summary["status"] = s_health["status"]
            summary["engines"] = s_health["engines"]
        return JSONResponse(summary)

    async def handle_metrics(_request: Request) -> Response:
        return PlainTextResponse(_format_metrics(searcher, fetcher), media_type="text/plain; version=0.0.4")

    routes = [
        Route("/healthz", handle_healthz, methods=["GET"]),
        Route("/metrics", handle_metrics, methods=["GET"]),
    ]
    if role in {ServiceRole.SEARCH, ServiceRole.BOTH}:
        routes.append(Route("/v1/search", handle_search, methods=["POST"]))
    if role in {ServiceRole.FETCH, ServiceRole.BOTH}:
        routes.append(Route("/v1/fetch", handle_fetch, methods=["POST"]))

    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> Response:
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        return _error_response(exc.status_code, f"http_{exc.status_code}", str(exc.detail), request_id=req_id)

    async def handle_unexpected_exception(request: Request, exc: Exception) -> Response:
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        logger.warning("Unhandled gateway error (%s) req_id=%s", type(exc).__name__, req_id)
        return _error_response(500, "internal_error", f"Internal server error ({type(exc).__name__})", request_id=req_id)

    app = Starlette(
        routes=routes,
        exception_handlers={
            StarletteHTTPException: handle_http_exception,  # type: ignore[dict-item]
            Exception: handle_unexpected_exception,
        },
    )
    app.router.redirect_slashes = False
    return app
