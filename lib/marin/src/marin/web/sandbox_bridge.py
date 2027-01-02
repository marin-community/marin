# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Expose keyless web_search and web_fetch inside isolated sandboxes via Shellbox's HTTP service.

Capability URLs stay strictly on the host process. Inside the guest (Daytona or Shellbox LOCAL
with ``network="deny"``), agents call ``http://127.0.0.1:<port>`` via:
- ``POST /v1/search`` and ``POST /v1/fetch`` (used by lightweight stdlib CLI shims), and
- ``POST /mcp`` (stateless JSON-RPC 2.0 MCP endpoint for Pi and OpenCode).
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
from shellbox.http_service import MAX_BODY, HttpRequest, HttpResponse, serve_http
from shellbox.machine import Command, Machine

logger = logging.getLogger(__name__)

DEFAULT_WEB_BRIDGE_PORT = 8791
DEFAULT_UPSTREAM_TIMEOUT = 25.0
DEFAULT_BRIDGE_REQUEST_TIMEOUT = 35.0
MCP_PROTOCOL_VERSION = "2024-11-05"
_SUPPORTED_MCP_VERSIONS = frozenset({"2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"})

WEB_SEARCH_TOOL_SCHEMA: dict[str, Any] = {
    "name": "web_search",
    "description": (
        "Search the live web. Returns up to 8 ranked results (title, url, snippet, engine) "
        "and per-engine status. Results are cached."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "Search query (English or Chinese)."}},
        "required": ["query"],
    },
}

WEB_FETCH_TOOL_SCHEMA: dict[str, Any] = {
    "name": "web_fetch",
    "description": "Fetch a URL and return its readable text (truncated). Respects robots.txt.",
    "inputSchema": {
        "type": "object",
        "properties": {"url": {"type": "string", "description": "HTTP or HTTPS URL to fetch."}},
        "required": ["url"],
    },
}


@dataclass(frozen=True, slots=True)
class WebBridgeConfig:
    """Host-side configuration for forwarding sandbox web tool calls to keyless services."""

    search_url: str = field(repr=False)
    fetch_url: str = field(repr=False)
    port: int = DEFAULT_WEB_BRIDGE_PORT
    caller_id: str | None = None
    shim_dir: str = "/usr/local/bin"
    upstream_timeout: float = DEFAULT_UPSTREAM_TIMEOUT
    bridge_request_timeout: float = DEFAULT_BRIDGE_REQUEST_TIMEOUT
    call_logger: Callable[[str, dict[str, Any]], None] | None = field(default=None, repr=False)


def _json_response(status: int, payload: Any) -> HttpResponse:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(body) > MAX_BODY:
        body = json.dumps(
            {"error": "response_too_large", "message": "Upstream response exceeded sandbox bridge wire limit"}
        ).encode("utf-8")
        return HttpResponse(502, body)
    return HttpResponse(status, body)


def _mcp_result(req_id: Any, result: Any) -> HttpResponse:
    return _json_response(200, {"jsonrpc": "2.0", "id": req_id, "result": result})


def _mcp_error(req_id: Any, code: int, message: str) -> HttpResponse:
    return _json_response(200, {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}})


def build_bridge_handler(
    config: WebBridgeConfig,
    client: httpx.AsyncClient,
) -> Callable[[HttpRequest], Awaitable[HttpResponse]]:
    """Build an ``HttpRequest -> HttpResponse`` handler for ``shellbox.http_service.serve_http``."""
    search_endpoint = config.search_url.rstrip("/")
    if not search_endpoint.endswith("/v1/search"):
        search_endpoint = f"{search_endpoint}/v1/search"
    fetch_endpoint = config.fetch_url.rstrip("/")
    if not fetch_endpoint.endswith("/v1/fetch"):
        fetch_endpoint = f"{fetch_endpoint}/v1/fetch"

    extra_headers: dict[str, str] = {"Content-Type": "application/json"}
    if config.caller_id:
        extra_headers["X-Caller"] = config.caller_id

    def _log_call(tool: str, payload: bytes, status: int, response_body: bytes) -> None:
        if config.call_logger is None:
            return
        try:
            args_obj = json.loads(payload) if payload else {}
        except ValueError:
            args_obj = {}
        entry: dict[str, Any] = {"tool": tool, "status": status}
        if isinstance(args_obj, dict):
            if "query" in args_obj:
                entry["query"] = str(args_obj["query"])[:200]
            if "url" in args_obj:
                entry["url"] = str(args_obj["url"])[:200]
        try:
            resp_obj = json.loads(response_body)
        except ValueError:
            resp_obj = None
        if isinstance(resp_obj, dict):
            if "results" in resp_obj and isinstance(resp_obj["results"], list):
                entry["n_results"] = len(resp_obj["results"])
            if "engines" in resp_obj:
                entry["engines"] = resp_obj["engines"]
            if "chars" in resp_obj:
                entry["chars"] = resp_obj["chars"]
            if "cached" in resp_obj:
                entry["cached"] = resp_obj["cached"]
            if "error" in resp_obj:
                entry["error"] = resp_obj["error"]
        config.call_logger(tool, entry)

    async def _forward(tool: str, endpoint: str, payload: bytes) -> tuple[int, bytes]:
        try:
            async with client.stream(
                "POST",
                endpoint,
                content=payload,
                headers=extra_headers,
                timeout=config.upstream_timeout,
            ) as response:
                buf = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(buf) + len(chunk) > MAX_BODY:
                        err = b'{"error":"too_large","message":"Upstream response exceeded bridge limit"}'
                        _log_call(tool, payload, 502, err)
                        return 502, err
                    buf.extend(chunk)
                raw = bytes(buf)
                _log_call(tool, payload, response.status_code, raw)
                return response.status_code, raw
        except httpx.TimeoutException:
            err = b'{"error":"upstream_timeout","message":"Web service timed out","retry_after_ms":1000}'
            _log_call(tool, payload, 504, err)
            return 504, err
        except httpx.HTTPError as exc:
            # Never log or return the capability URL.
            logger.warning("Web bridge upstream transport error (%s)", type(exc).__name__)
            err = b'{"error":"upstream_error","message":"Web service unavailable","retry_after_ms":1000}'
            _log_call(tool, payload, 502, err)
            return 502, err

    async def _handle_mcp(body: bytes) -> HttpResponse:
        try:
            msg = json.loads(body)
        except Exception:
            return _mcp_error(None, -32700, "Parse error")
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return _mcp_error(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request")
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        if method == "initialize":
            requested_version = params.get("protocolVersion") if isinstance(params, dict) else None
            negotiated = (
                requested_version
                if isinstance(requested_version, str) and requested_version in _SUPPORTED_MCP_VERSIONS
                else MCP_PROTOCOL_VERSION
            )
            return _mcp_result(
                req_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "marin-keyless-web", "version": "0.1.0"},
                },
            )
        if method == "notifications/initialized":
            return HttpResponse(202, b"")
        if method == "ping":
            return _mcp_result(req_id, {})
        if method == "tools/list":
            return _mcp_result(req_id, {"tools": [WEB_SEARCH_TOOL_SCHEMA, WEB_FETCH_TOOL_SCHEMA]})
        if method == "tools/call":
            if not isinstance(params, dict):
                return _mcp_error(req_id, -32602, "Invalid params")
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(arguments, dict):
                return _mcp_error(req_id, -32602, "Tool arguments must be an object")
            if name == "web_search":
                query = arguments.get("query")
                if not isinstance(query, str) or not query.strip():
                    return _mcp_error(req_id, -32602, "Missing string argument 'query'")
                status, raw = await _forward("web_search", search_endpoint, json.dumps({"query": query}).encode("utf-8"))
            elif name == "web_fetch":
                url = arguments.get("url")
                if not isinstance(url, str) or not url.strip():
                    return _mcp_error(req_id, -32602, "Missing string argument 'url'")
                status, raw = await _forward("web_fetch", fetch_endpoint, json.dumps({"url": url}).encode("utf-8"))
            else:
                return _mcp_error(req_id, -32601, f"Unknown tool: {name}")
            text = raw.decode("utf-8", errors="replace")
            return _mcp_result(
                req_id,
                {"content": [{"type": "text", "text": text}], "isError": status >= 400},
            )
        return _mcp_error(req_id, -32601, f"Method not found: {method}")

    async def handle(request: HttpRequest) -> HttpResponse:
        if request.method != "POST":
            return _json_response(405, {"error": "method_not_allowed", "message": "Only POST is supported"})
        if request.path == "/v1/search":
            status, raw = await _forward("web_search", search_endpoint, request.body)
            return HttpResponse(status, raw)
        if request.path == "/v1/fetch":
            status, raw = await _forward("web_fetch", fetch_endpoint, request.body)
            return HttpResponse(status, raw)
        if request.path == "/mcp":
            return await _handle_mcp(request.body)
        return _json_response(404, {"error": "not_found", "message": f"Unknown path: {request.path}"})

    return handle


def render_cli_shim(tool_name: str, endpoint_path: str, arg_key: str, *, port: int) -> str:
    """Render a self-contained stdlib Python CLI shim that calls the guest loopback bridge."""
    return f"""#!/usr/bin/env python3
import json
import sys
import urllib.error
import urllib.request

value = " ".join(sys.argv[1:]).strip()
if not value:
    print("Usage: {tool_name} <{arg_key}>", file=sys.stderr)
    sys.exit(2)

payload = json.dumps({{"{arg_key}": value}}, ensure_ascii=False).encode("utf-8")
req = urllib.request.Request(
    "http://127.0.0.1:{port}{endpoint_path}",
    data=payload,
    headers={{"Content-Type": "application/json"}},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=30) as resp:
        print(resp.read().decode("utf-8", errors="replace"))
except urllib.error.HTTPError as exc:
    body = exc.read().decode("utf-8", errors="replace")
    print(body or json.dumps({{"error": f"http_{{exc.code}}"}}))
    sys.exit(0 if 400 <= exc.code < 500 else 1)
except Exception as exc:
    print(json.dumps({{"error": "bridge_error", "message": str(exc)[:200]}}))
    sys.exit(1)
"""


def mcp_config_for_pi(port: int = DEFAULT_WEB_BRIDGE_PORT) -> dict[str, Any]:
    """Return the ``pi-mcp-extension`` server entry for the loopback keyless web bridge."""
    return {"marin_web": {"transport": "streamable-http", "url": f"http://127.0.0.1:{port}/mcp"}}


def mcp_config_for_opencode(port: int = DEFAULT_WEB_BRIDGE_PORT) -> dict[str, Any]:
    """Return the OpenCode ``mcp`` config entry for the loopback keyless web bridge."""
    return {"marin_web": {"type": "remote", "url": f"http://127.0.0.1:{port}/mcp"}}


async def install_cli_shims(
    machine: Machine,
    *,
    port: int = DEFAULT_WEB_BRIDGE_PORT,
    shim_dir: str = "/usr/local/bin",
) -> str:
    """Install ``web_search`` and ``web_fetch`` stdlib CLI shims, falling back to ``/tmp/bin``."""
    search_script = render_cli_shim("web_search", "/v1/search", "query", port=port)
    fetch_script = render_cli_shim("web_fetch", "/v1/fetch", "url", port=port)
    candidates = (shim_dir, "/tmp/bin") if shim_dir != "/tmp/bin" else ("/tmp/bin",)
    last_error: Exception | None = None
    for target_dir in candidates:
        try:
            mk = await machine.run(Command(("mkdir", "-p", target_dir)))
            if mk.exit_code != 0:
                raise RuntimeError(f"mkdir -p {target_dir} failed with exit {mk.exit_code}")
            search_path = f"{target_dir.rstrip('/')}/web_search"
            fetch_path = f"{target_dir.rstrip('/')}/web_fetch"
            await machine.upload_files(
                [
                    (search_path, search_script.encode("utf-8")),
                    (fetch_path, fetch_script.encode("utf-8")),
                ]
            )
            ch = await machine.run(Command(("chmod", "+x", search_path, fetch_path)))
            if ch.exit_code != 0:
                raise RuntimeError(f"chmod +x {target_dir} shims failed with exit {ch.exit_code}")
            return target_dir
        except Exception as exc:
            last_error = exc
            logger.warning("Failed to install CLI shims in %s (%s); trying fallback", target_dir, type(exc).__name__)
    assert last_error is not None
    raise last_error


@asynccontextmanager
async def serve_web_bridge(
    machine: Machine,
    config: WebBridgeConfig,
    *,
    install_shims: bool = True,
    http_client: httpx.AsyncClient | None = None,
) -> AsyncIterator[str]:
    """Expose keyless web search/fetch on ``http://127.0.0.1:<port>`` inside ``machine``."""
    owns_client = http_client is None
    client = (
        http_client
        if http_client is not None
        else httpx.AsyncClient(timeout=httpx.Timeout(config.upstream_timeout), trust_env=False)
    )
    handler = build_bridge_handler(config, client)
    try:
        if install_shims:
            await install_cli_shims(machine, port=config.port, shim_dir=config.shim_dir)
        async with asyncio.TaskGroup() as services:
            async with serve_http(
                machine,
                handler,
                port=config.port,
                task_group=services,
                request_timeout=config.bridge_request_timeout,
            ) as base_url:
                yield base_url
    except BaseExceptionGroup as errors:
        if len(errors.exceptions) == 1:
            raise errors.exceptions[0]  # noqa: B904
        raise
    finally:
        if owns_client:
            await client.aclose()
