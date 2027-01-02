# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Browser dashboard and OpenAI-compatible reverse proxy for local inference.

The dashboard is a single self-contained HTML file served at ``/``, built from
the Vue app in the sibling ``dashboard/`` directory (``npm run build`` there
regenerates the committed artifact). It and every ``/v1/*`` request resolve
through the Iris controller proxy's ``/proxy/<encoded-name>/`` prefix, so all
browser fetches use relative URLs (``new URL(path, location.href)``) — the proxy
does not rewrite HTML bodies, so an absolute path like ``/v1/chat/completions``
would escape the prefix.

``/v1/*`` requests and the root ``/tokenize`` route are reverse-proxied to whichever
serving backend runs on the slice (see :mod:`marin.inference.backend`). Harbor uses
``/tokenize`` for context accounting with the live model's chat template.
Direct sessions preserve server-sent events end to end; brokered sessions return
buffered JSON and reject streaming.
``/tools`` returns model-facing JSON schemas for dashboard-authored Python,
``/tools/{name}`` validates and runs one function, and ``/shell`` executes a
command in a reconstructed ShellSim agent workspace. ``/web-search`` runs the
optional Parallel web search tool when the server holds a Parallel API key; ``/info``
reports whether it does. ``/chat-shares`` stores bounded, process-local snapshots
for short chat links. ``/feedback`` saves a model-feedback report to Marin storage
when the server has a feedback prefix.
"""

import asyncio
import dataclasses
import importlib.resources
import json
import logging
import secrets
import socket
import threading
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field

import httpx
import shellsim
import uvicorn
from rigging.timing import Duration, ExponentialBackoff
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from marin.inference.chat_template_protocol import ChatTemplateProtocol
from marin.inference.context_compaction import compact_chat_request, compaction_policy_info, sanitize_chat_messages
from marin.inference.http_proxy import forwardable_request_headers, forwardable_response_headers
from marin.inference.model_feedback import save_feedback_report
from marin.inference.python_tool_routes import (
    invoke_tool_response,
    python_tool_definitions_response,
    shell_workspace_response,
)
from marin.inference.repository_snapshot import repository_snapshot_response
from marin.inference.shellsim_runtime import ToolRuntime
from marin.inference.web_search import ParallelWebSearch, web_search_response

logger = logging.getLogger(__name__)

MAX_SHARED_CHAT_BYTES = 512 * 1024
MAX_SHARED_CHATS = 128
SHARED_CHAT_ID_BYTES = 12
MAX_FEEDBACK_BYTES = 1024 * 1024
# Per serving process; bounds what one dashboard URL holder can write to storage.
MAX_FEEDBACK_REPORTS = 256


@dataclass(frozen=True)
class ServingInfo:
    """Static serving metadata surfaced at ``/info`` and rendered by the dashboard."""

    model: str
    backend: str
    tensor_parallel_size: int
    max_model_len: int | None
    dtype: str
    has_chat_template: bool
    endpoint: str
    streaming: bool = True
    chat_template_protocol: ChatTemplateProtocol = field(default_factory=ChatTemplateProtocol)
    default_system_prompt: str | None = None
    display_name: str | None = None


@dataclass(frozen=True)
class AudioCapabilities:
    """Live audio sidecar capabilities surfaced under ``/info``."""

    tts: bool
    stt: bool
    tts_model: str | None
    tts_backend: str | None
    tts_streaming: bool
    sample_rate: int | None
    default_voice: str | None
    voices: list[dict[str, object]]
    stt_model: str | None
    gpu_memory: dict[str, float] | None


async def _json_object_body(request: Request, max_bytes: int, label: str) -> dict[str, object] | Response:
    """Read a bounded JSON object body, or return the error response for the caller to send."""
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > max_bytes:
            return JSONResponse({"error": f"{label} is too large"}, status_code=413)
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JSONResponse({"error": f"{label} must be valid JSON"}, status_code=400)
    if not isinstance(payload, dict):
        return JSONResponse({"error": f"{label} must be a JSON object"}, status_code=400)
    return payload


@dataclass
class _ChatShareStore:
    max_bytes: int = MAX_SHARED_CHAT_BYTES
    max_chats: int = MAX_SHARED_CHATS
    id_bytes: int = SHARED_CHAT_ID_BYTES
    chats: OrderedDict[str, bytes] = field(default_factory=OrderedDict)

    async def create_response(self, request: Request) -> Response:
        payload = await _json_object_body(request, self.max_bytes, "shared chat")
        if isinstance(payload, Response):
            return payload

        share_id = secrets.token_urlsafe(self.id_bytes)
        while share_id in self.chats:
            share_id = secrets.token_urlsafe(self.id_bytes)
        self.chats[share_id] = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        if len(self.chats) > self.max_chats:
            self.chats.popitem(last=False)
        return JSONResponse({"id": share_id}, status_code=201, headers={"cache-control": "no-store"})

    async def get_response(self, request: Request) -> Response:
        payload = self.chats.get(request.path_params["share_id"])
        if payload is None:
            return JSONResponse({"error": "shared chat not found"}, status_code=404)
        return Response(payload, media_type="application/json", headers={"cache-control": "no-store"})


@dataclass
class _FeedbackStore:
    prefix: str
    info: ServingInfo
    max_bytes: int = MAX_FEEDBACK_BYTES
    max_reports: int = MAX_FEEDBACK_REPORTS
    saved: int = 0

    async def create_response(self, request: Request) -> Response:
        if self.saved >= self.max_reports:
            return JSONResponse({"error": "this server has reached its feedback report limit"}, status_code=429)
        report = await _json_object_body(request, self.max_bytes, "feedback report")
        if isinstance(report, Response):
            return report
        if not str(report.get("description", "")).strip():
            return JSONResponse({"error": "feedback report needs a description"}, status_code=400)
        # Count before the write so concurrent requests cannot pass the limit together.
        self.saved += 1
        try:
            location = await asyncio.to_thread(save_feedback_report, self.prefix, report, dataclasses.asdict(self.info))
        except Exception:
            self.saved -= 1
            logger.exception("Could not save feedback report under %s", self.prefix)
            return JSONResponse({"error": "could not save the feedback report"}, status_code=502)
        logger.info("Saved feedback report %s", location)
        return JSONResponse({"location": location}, status_code=201)


def build_dashboard_app(
    *,
    upstream_base_url: str,
    model_id: str,
    info: ServingInfo,
    request_timeout_seconds: float = 600.0,
    worker_metrics_url: str | None = None,
    audio_base_url: str | None = None,
    shellsim_catalog: str = shellsim.DEFAULT_PYPI_CATALOG,
    web_search: ParallelWebSearch | None = None,
    feedback_prefix: str | None = None,
) -> Starlette:
    """Build the dashboard and reverse proxy for a local serving backend.

    Args:
        upstream_base_url: Root URL of the backend's OpenAI server (without ``/v1``).
        model_id: The model id the backend reports; surfaced to the dashboard.
        info: Static serving metadata returned from ``/info``.
        request_timeout_seconds: Per-request timeout for upstream proxying.
        worker_metrics_url: Direct vLLM metrics URL when the API uses a router.
        audio_base_url: Root URL of the optional co-located audio sidecar for ``/v1/audio/*``.
        shellsim_catalog: Host-selected ports catalog for CPython and NumPy tools.
        web_search: Parallel credentials for the optional ``web_search`` tool; None disables it.
        feedback_prefix: Storage prefix for model-feedback reports; None disables ``/feedback``.
    """
    state: dict[str, httpx.AsyncClient] = {}
    chat_shares = _ChatShareStore()
    feedback = None if feedback_prefix is None else _FeedbackStore(feedback_prefix, info)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        state["client"] = httpx.AsyncClient(
            base_url=upstream_base_url,
            timeout=httpx.Timeout(request_timeout_seconds, connect=10.0),
        )
        if audio_base_url is not None:
            state["audio_client"] = httpx.AsyncClient(
                base_url=audio_base_url,
                timeout=httpx.Timeout(request_timeout_seconds, connect=10.0),
            )
        async with httpx.AsyncClient() as web_search_client:
            app.state.web_search_client = web_search_client
            try:
                yield
            finally:
                await state.pop("client").aclose()
                audio_client = state.pop("audio_client", None)
                if audio_client is not None:
                    await audio_client.aclose()

    async def index(_request: Request) -> Response:
        return HTMLResponse(DASHBOARD_HTML)

    async def _audio_capabilities() -> AudioCapabilities | None:
        audio_client = state.get("audio_client")
        if audio_client is None:
            return None
        try:
            health_resp = await audio_client.get("/health", timeout=2.0)
            if health_resp.status_code not in (200, 503):
                return None
            health_data = health_resp.json()
            tts_info = health_data.get("tts") or {}
            stt_info = health_data.get("stt") or {}
            voices: list[dict[str, object]] = []
            if tts_info.get("enabled"):
                voices_resp = await audio_client.get("/v1/audio/voices", timeout=2.0)
                if voices_resp.status_code == 200:
                    voices = list(voices_resp.json().get("voices") or [])
        except (httpx.HTTPError, ValueError):
            logger.warning("Audio sidecar unreachable when querying /info", exc_info=True)
            return None
        return AudioCapabilities(
            tts=bool(tts_info.get("enabled")),
            stt=bool(stt_info.get("enabled")),
            tts_model=tts_info.get("model"),
            tts_backend=tts_info.get("backend"),
            tts_streaming=bool(tts_info.get("streaming")),
            sample_rate=tts_info.get("sample_rate"),
            default_voice=tts_info.get("default_voice"),
            voices=voices,
            stt_model=stt_info.get("model"),
            gpu_memory=health_data.get("gpu_memory"),
        )

    async def serving_info(_request: Request) -> Response:
        audio_info = await _audio_capabilities()
        return JSONResponse(
            {
                **dataclasses.asdict(info),
                "web_search": web_search is not None,
                "feedback": feedback is not None,
                "audio": dataclasses.asdict(audio_info) if audio_info is not None else None,
                "context_compaction": compaction_policy_info(info.max_model_len),
            }
        )

    async def health(_request: Request) -> Response:
        client = state["client"]
        try:
            response = await client.get("/health")
            ready = response.status_code == 200
        except httpx.HTTPError:
            ready = False
        return JSONResponse(
            {"status": "ok" if ready else "loading", "model": model_id},
            status_code=200 if ready else 503,
        )

    async def _forward_streaming(
        client: httpx.AsyncClient,
        request: Request,
        target_path: str,
        *,
        override_body: bytes | None = None,
        extra_response_headers: dict[str, str] | None = None,
    ) -> Response:
        body = override_body if override_body is not None else await request.body()
        fwd_headers = forwardable_request_headers(request.headers)
        if override_body is not None:
            fwd_headers = {k: v for k, v in fwd_headers.items() if k.lower() != "content-length"}
        upstream_request = client.build_request(
            request.method,
            target_path,
            params=dict(request.query_params),
            content=body,
            headers=fwd_headers,
        )
        try:
            upstream_response = await client.send(upstream_request, stream=True)
        except httpx.HTTPError as exc:
            return JSONResponse({"error": f"upstream request failed: {exc}"}, status_code=502)

        resp_headers = forwardable_response_headers(upstream_response.headers)
        if extra_response_headers:
            resp_headers.update(extra_response_headers)

        async def body_iter() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream_response.aiter_raw():
                    yield chunk
            finally:
                await upstream_response.aclose()

        return StreamingResponse(
            body_iter(),
            status_code=upstream_response.status_code,
            headers=resp_headers,
            media_type=upstream_response.headers.get("content-type"),
        )

    async def proxy(request: Request) -> Response:
        target = worker_metrics_url if request.url.path == "/metrics" and worker_metrics_url else request.url.path
        override_body: bytes | None = None
        extra_headers: dict[str, str] | None = None
        if request.method == "POST" and request.url.path == "/v1/chat/completions":
            raw_body = await request.body()
            try:
                payload = json.loads(raw_body)
            except (json.JSONDecodeError, UnicodeDecodeError):
                payload = None
            if isinstance(payload, dict) and isinstance(payload.get("messages"), list):
                sanitized_messages, sanitized_changed = sanitize_chat_messages(payload["messages"])
                working_payload = {**payload, "messages": sanitized_messages} if sanitized_changed else payload
                if info.max_model_len:
                    compaction = await compact_chat_request(
                        state["client"],
                        working_payload,
                        model_id=str(working_payload.get("model") or model_id),
                        max_model_len=info.max_model_len,
                    )
                    if compaction.compacted:
                        override_body = json.dumps(compaction.payload, ensure_ascii=False).encode("utf-8")
                        extra_headers = compaction.response_headers()
                    elif sanitized_changed:
                        override_body = json.dumps(working_payload, ensure_ascii=False).encode("utf-8")
                    else:
                        override_body = raw_body
                elif sanitized_changed:
                    override_body = json.dumps(working_payload, ensure_ascii=False).encode("utf-8")
                else:
                    override_body = raw_body
            else:
                override_body = raw_body
        return await _forward_streaming(
            state["client"],
            request,
            target,
            override_body=override_body,
            extra_response_headers=extra_headers,
        )

    async def audio_proxy(request: Request) -> Response:
        audio_client = state.get("audio_client")
        if audio_client is None:
            return JSONResponse({"error": "audio sidecar is not enabled on this server"}, status_code=501)
        return await _forward_streaming(audio_client, request, request.url.path)

    app = Starlette(
        routes=[
            Route("/", index),
            Route("/dashboard", index),
            Route("/info", serving_info),
            Route("/health", health),
            Route("/chat-shares", chat_shares.create_response, methods=["POST"]),
            Route("/chat-shares/{share_id}", chat_shares.get_response),
            *([Route("/feedback", feedback.create_response, methods=["POST"])] if feedback else []),
            Route("/tools", python_tool_definitions_response, methods=["POST"]),
            Route("/tools/{name}", invoke_tool_response, methods=["POST"]),
            Route("/shell", shell_workspace_response, methods=["POST"]),
            Route("/shell/repository", repository_snapshot_response, methods=["POST"]),
            Route("/web-search", web_search_response, methods=["POST"]),
            Route("/metrics", proxy, methods=["GET"]),
            Route("/tokenize", proxy, methods=["POST"]),
            Route("/v1/audio/{path:path}", audio_proxy, methods=["GET", "POST", "OPTIONS"]),
            Route("/v1/{path:path}", proxy, methods=["GET", "POST", "OPTIONS"]),
        ],
        lifespan=lifespan,
    )
    app.state.tool_runtime = ToolRuntime(shellsim_catalog)
    app.state.web_search = web_search
    return app


def bind_serving_socket(host: str, port: int = 0) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
    except BaseException:
        sock.close()
        raise
    return sock


@dataclass(frozen=True)
class BackgroundServer:
    """A uvicorn server running on a daemon thread, for as long as the thread is up."""

    thread: threading.Thread

    def is_alive(self) -> bool:
        return self.thread.is_alive()


@contextmanager
def serve_app_background(
    app: Starlette,
    sock: socket.socket,
    *,
    name: str = "serve-dashboard",
    start_timeout_seconds: float = 30.0,
    log_level: str = "info",
) -> Iterator[BackgroundServer]:
    """Run ``app`` under uvicorn on an already-bound ``sock`` in a daemon thread.

    The caller owns the listening socket (see :func:`bind_serving_socket`) so it can
    be claimed before any competing socket in the process can take the port.
    """
    host, port = sock.getsockname()[:2]
    config = uvicorn.Config(app, log_level=log_level, log_config=None, workers=1)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, name=name, daemon=True)
    logger.info("Starting %s on %s:%d", name, host, port)
    thread.start()
    started = ExponentialBackoff(initial=0.02, maximum=1, jitter=0).wait_until(
        lambda: server.started or not thread.is_alive(),
        timeout=Duration.from_seconds(start_timeout_seconds),
    )
    if not started or not server.started:
        server.should_exit = True
        thread.join()
        raise RuntimeError(f"{name} failed to start")
    try:
        yield BackgroundServer(thread=thread)
    finally:
        logger.info("Stopping %s on %s:%d", name, host, port)
        server.should_exit = True
        thread.join()


# Single-file Vue dashboard served at /, read from a sibling .html file. The file
# is the committed build artifact of the dashboard/ Vue app: fully self-contained
# (scripts and styles inlined, no CDN), so it works from both the bundled
# workspace and the PyPI wheel, on networks that reach only the controller proxy.
DASHBOARD_HTML = (importlib.resources.files(__package__) / "serve_dashboard.html").read_text(encoding="utf-8")
