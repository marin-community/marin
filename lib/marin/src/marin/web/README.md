# Keyless Web Search and Fetch Service

Reusable, API-key-free live web search and page extraction for agentic rollouts (`pi`, `opencode`, and `taskforge` GLM solvers) in Daytona sandboxes and Shellbox `LOCAL` guests.

## Architecture

Two long-lived Iris services on `cw-rno2a` separate egress policies cleanly:

1. **`/websearch` (`--role search`, `EGRESS_POLICY_ALLOWLIST`)**: Starlette gateway fronting a local SearXNG instance started via `skopeo + umoci + bwrap` from the pinned `cr.hf.co` image (`--start-searxng --searxng-image cr.hf.co/open-athena/seedtasks-envs@sha256:5954d545d2dcdda1ea4e50f2c40e8ba160812badfa8df97d6b3ed92326415c9b`, no Docker Hub credentials required at runtime) with only the search-engine, captcha, and `*.cr.hf.co` hosts allowlisted (`SEARCH_EGRESS_ALLOWLIST`). Owns SQLite WAL caching, single-flight coalescing, per-engine token buckets, persistent cooldowns, weighted RRF fusion, Bing click-redirect unwrapping, CJK language routing, and Wikimedia API fallback.
2. **`/webfetch` (`--role fetch`, `EGRESS_POLICY_CLUSTER`)**: Starlette gateway with mandatory application-level SSRF protection (DNS resolve + IP pinning with `Host` and TLS SNI preserved, blocking private/loopback/link-local/CGNAT/ULA/cluster-internal targets on every redirect hop), `robots.txt` enforcement, 3 MiB raw / 1 MiB UTF-8 byte caps, 20 s total deadline, and `BeautifulSoup` readable-text extraction.

Both services register with `EndpointAccess.ENDPOINT_ACCESS_LINK`, `redirect_slashes=False`, and always return JSON error envelopes (`{"error": code, "message": ..., "retry_after_ms": n}`).

## Capacity and Engine Behaviour

Measured on `cw-rno2a` (`/benfeuer/keyless-calibration-v1`): one replica sustains **~30 served QPS** with 50% cache reuse and **~81% useful (non-empty) results** at 50 concurrent callers (100% HTTP 200 across `c=1..200`, reaching 120.9 served QPS at `c=200` with 53% non-empty and p95 ~4.2 s). Single-flight coalesces 100 concurrent identical queries into **one fan-out (one upstream call per primary engine)**; cache hits absorb repeated rollout queries.

- **English primary**: `bing`, `mwmbl`, `wikipedia` (fallback: `duckduckgo`, `wikidata`, `mojeek`, then Wikimedia MediaWiki API).
- **Chinese primary**: `bing` (`zh-CN`), `wikipedia` (`zh`) (fallback: `quark`, `baidu`, `sogou`, `360search`, then Wikimedia API). Live probes on `cw-rno2a` show `bing` (`zh-CN`) is the primary reliable Chinese web engine from datacenter IPs; `quark` and `360search` are language-sensitive (returning English results while captcha-gating Chinese), and `baidu`/`sogou`/`duckduckgo` enter exponential cooldown on captcha/challenge.
- Keep OpenResearcher BM25 retrieval available as a second corpus-search tool where applicable.

## Sandbox Usage (`pi` and `opencode`)

Use `marin.web.sandbox_bridge.serve_web_bridge` over `shellbox.http_service.serve_http`. Capability URLs remain strictly on the host process and are never placed inside sandboxes, logs, or traces:

```python
from marin.web.sandbox_bridge import WebBridgeConfig, serve_web_bridge

async with serve_web_bridge(
    machine,
    WebBridgeConfig(search_url=search_url, fetch_url=fetch_url, caller_id=task_id),
    install_shims=True,
) as bridge_url:
    # Guest (even with NetworkPolicy.DENY) can call:
    # - CLI shims: web_search "<query>" and web_fetch "<url>"
    # - MCP endpoint: http://127.0.0.1:8791/mcp (tools: web_search, web_fetch)
    #   * opencode: opencode.json -> {"mcp": {"marin_web": {"type": "remote", "url": "http://127.0.0.1:8791/mcp"}}}
    #   * pi: `pi mcp add marin_web --url http://127.0.0.1:8791/mcp`
    #     (or $HOME/.pi/agent/mcp.json -> {"mcpServers": {"marin_web": {"url": "http://127.0.0.1:8791/mcp"}}})
    ...
```

## Taskforge Integration

Select `web.backend = "keyless"` in the Taskforge policy and supply `KEYLESS_WEB_SEARCH_URL` and `KEYLESS_WEB_FETCH_URL` at the driver boundary. `KeylessWeb` digests a stable `web.identity` string (never the capability URL/token) so replay caches survive token re-minting, and returns structured gateway error envelopes (`422`, `429`, `503`, `504`) to the model instead of raising `Transient`/`Restart`.

## Operations

- Endpoints register at `/websearch` and `/webfetch` on `cw-rno2a`.
- Capability tokens expire after at most 7 days (`--ttl-hours 168`). Re-mint weekly on `cw-rno2a`.
- `--host 0.0.0.0` exposes `/metrics` and `/healthz` to cluster peers; off-cluster access requires a valid capability URL.
