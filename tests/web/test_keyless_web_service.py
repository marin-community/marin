# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for Marin's keyless web search, fetch, gateway, and sandbox bridge."""

import asyncio
import base64
import json
from pathlib import Path

import httpx
import pytest
from marin.web.cache import CallerBudget, SingleFlight, SqliteByteCache, TokenBucket, normalize_query, normalize_url
from marin.web.fetch import FetchConfig, FetchError, WebFetcher, extract_readable_text, resolve_and_validate_url
from marin.web.gateway import ServiceRole, create_app
from marin.web.sandbox_bridge import WebBridgeConfig, build_bridge_handler
from marin.web.search_service import (
    EngineOutcome,
    EngineSpec,
    SearchConfig,
    WebSearcher,
    unwrap_bing_redirect,
)
from shellbox.http_service import HttpRequest

pytestmark = pytest.mark.asyncio


async def test_cache_eviction_ttl_and_single_flight(tmp_path: Path) -> None:
    cache = SqliteByteCache(tmp_path / "c.sqlite", max_bytes=120)
    try:
        cache.put("k1", b"a" * 60, ttl_seconds=100, now=10.0)
        cache.put("k2", b"b" * 60, ttl_seconds=100, now=20.0)
        assert cache.get("k1", now=25.0) == b"a" * 60
        # Writing k3 exceeds 120 bytes -> evicts oldest accessed (k1 was accessed at 10.0 because <60s throttle).
        cache.put("k3", b"c" * 60, ttl_seconds=100, now=30.0)
        assert cache.total_bytes() <= 120
        assert cache.get("k3", now=31.0) == b"c" * 60
        assert cache.get("k3", now=200.0) is None
    finally:
        cache.close()

    assert normalize_query("  2025年  女篮亚洲杯   Champion  ") == "2025年 女篮亚洲杯 champion"
    assert normalize_url("https://Example.COM:443/a/b/?utm_source=x&k=1#frag") == "https://example.com/a/b?k=1"

    sf = SingleFlight()
    calls = 0

    async def expensive() -> str:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.02)
        return "value"

    results = await asyncio.gather(*(sf.do("same", expensive) for _ in range(50)))
    assert calls == 1
    assert all(val == "value" for val, _ in results)
    assert sum(1 for _, coalesced in results if coalesced) == 49


async def test_token_bucket_refunds_token_on_semaphore_timeout() -> None:
    bucket = TokenBucket(rate=0.01, burst=2, max_inflight=1)
    assert await bucket.acquire(max_wait=0.1) is True
    # Second acquire grabs token #2, then times out waiting on semaphore (max_inflight=1) -> must refund token #2.
    assert await bucket.acquire(max_wait=0.05) is False
    bucket.release()
    # Refunded token #2 should still be available immediately without waiting 100s for refill.
    assert await bucket.acquire(max_wait=0.05) is True
    bucket.release()


async def test_searcher_cjk_routing_bing_unwrap_dedupe_and_cooldown(tmp_path: Path) -> None:
    upstream_calls: list[tuple[str, str]] = []
    target_url = "https://sports.example.cn/2025-cup"
    encoded_target = "a1" + base64.urlsafe_b64encode(target_url.encode()).decode().rstrip("=")
    bing_redirect = f"https://www.bing.com/ck/a?!&&u={encoded_target}&ntb=1"

    async def searx_handler(request: httpx.Request) -> httpx.Response:
        eng = request.url.params.get("engines", "")
        lang = request.url.params.get("language", "")
        upstream_calls.append((eng, lang))
        if eng == "quark":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"title": "2025女篮亚洲杯", "url": target_url, "content": "澳大利亚夺冠"},
                    ]
                },
            )
        if eng == "bing":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"title": "Bing result", "url": bing_redirect, "content": "2025 冠军"},
                    ]
                },
            )
        if eng == "wikipedia":
            return httpx.Response(200, json={"results": []})
        if eng == "baidu":
            return httpx.Response(200, json={"results": [], "unresponsive_engines": [["baidu", "SearxEngineCaptcha"]]})
        return httpx.Response(500, text="<html>boom</html>")

    async with httpx.AsyncClient(base_url="http://searx.local", transport=httpx.MockTransport(searx_handler)) as client:
        searcher = WebSearcher(
            SearchConfig(
                searxng_url="http://searx.local",
                cache_path=tmp_path / "search.sqlite",
                health_db_path=tmp_path / "health.sqlite",
            ),
            engine_specs={
                name: EngineSpec(name, rate_per_sec=100.0, burst=100, max_inflight=10)
                for name in (
                    "quark",
                    "bing",
                    "wikipedia",
                    "baidu",
                    "sogou",
                    "360search",
                    "mwmbl",
                    "duckduckgo",
                    "wikidata",
                    "mojeek",
                )
            },
            http_client=client,
        )
        try:
            # 100 concurrent identical CJK queries -> single-flight coalesces to 1 fan-out (2 primary zh engines).
            responses = await asyncio.gather(*(searcher.search("2025年女篮亚洲杯 冠军") for _ in range(100)))
            assert len(upstream_calls) == 2
            assert all(lang == "zh-CN" for _, lang in upstream_calls)
            assert {eng for eng, _ in upstream_calls} == {"bing", "wikipedia"}
            first = responses[0]
            assert len(first["results"]) == 1  # bing redirect unwrapped
            assert first["results"][0]["url"] == target_url
            assert unwrap_bing_redirect(bing_redirect) == target_url

            # Subsequent call hits cache with zero extra upstream calls.
            cached = await searcher.search("2025年女篮亚洲杯 冠军")
            assert cached["cached"] is True
            assert len(upstream_calls) == 2

            # Explicit captcha engine enters cooldown and refuses without hammering on second call.
            with pytest.raises(Exception) as exc_info:
                await searcher.search("captcha test", engines=["baidu"])
            assert getattr(exc_info.value, "status_code", None) == 503
            in_cd, rem = searcher.health.is_in_cooldown("baidu")
            assert in_cd is True and rem > 60
        finally:
            await searcher.aclose()


async def test_searcher_wikimedia_fallback_and_non_json_safety(tmp_path: Path) -> None:
    async def searx_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    seen_wiki_uas: list[str] = []

    async def wiki_handler(request: httpx.Request) -> httpx.Response:
        seen_wiki_uas.append(request.headers.get("user-agent", ""))
        return httpx.Response(
            200,
            json={
                "query": {
                    "search": [
                        {"title": "Python (programming language)", "snippet": "<b>Python</b> is a language"},
                    ]
                }
            },
        )

    async with (
        httpx.AsyncClient(base_url="http://searx.local", transport=httpx.MockTransport(searx_handler)) as searx_client,
        httpx.AsyncClient(
            transport=httpx.MockTransport(wiki_handler),
            headers={"User-Agent": "MarinResearchBot/1.0 (+https://marin.community)"},
        ) as wiki_client,
    ):
        searcher = WebSearcher(
            SearchConfig(
                searxng_url="http://searx.local",
                cache_path=tmp_path / "search.sqlite",
                health_db_path=tmp_path / "health.sqlite",
            ),
            http_client=searx_client,
            wikimedia_client=wiki_client,
        )
        try:
            res = await searcher.search("Python programming language")
            assert res["engines"]["bing"] == EngineOutcome.ERROR.value
            assert res["engines"]["wikimedia_fallback"] == EngineOutcome.OK.value
            assert res["results"][0]["engine"] == "wikimedia_fallback"
            assert "<b>" not in res["results"][0]["snippet"]
            assert seen_wiki_uas and all("MarinResearchBot" in ua for ua in seen_wiki_uas)
        finally:
            await searcher.aclose()


@pytest.mark.parametrize(
    "bad_url,expected_code",
    [
        ("http://169.254.169.254/latest/meta-data/", "blocked_destination"),
        ("http://127.0.0.1/", "blocked_destination"),
        ("http://10.0.0.1/", "blocked_destination"),
        ("http://[::1]/", "blocked_destination"),
        ("http://iris-controller-svc.iris.svc.cluster.local:10000/", "blocked_destination"),
        ("https://iris.oa.dev/proxy/t/secret", "blocked_destination"),
        ("https://example.com:8080/x", "blocked_destination"),
        ("file:///etc/passwd", "bad_url"),
        ("https://user:pass@example.com/", "bad_url"),
    ],
)
async def test_ssrf_blocks_private_and_invalid_targets(bad_url: str, expected_code: str) -> None:
    with pytest.raises(FetchError) as exc_info:
        await resolve_and_validate_url(bad_url)
    assert exc_info.value.status_code == 422
    assert exc_info.value.code == expected_code


async def test_ssrf_blocks_scoped_ipv6_and_dns_private_resolution() -> None:
    async def fake_resolve(host: str, _port: int) -> list[str]:
        if host == "rebind.example.com":
            return ["93.184.216.34", "10.0.0.5"]
        return ["fe80::1%eth0"]

    with pytest.raises(FetchError) as exc1:
        await resolve_and_validate_url("https://rebind.example.com/a", resolver=fake_resolve)
    assert exc1.value.code == "blocked_destination"

    with pytest.raises(FetchError) as exc2:
        await resolve_and_validate_url("https://scoped.example.com/a", resolver=fake_resolve)
    assert exc2.value.code == "blocked_destination"


async def test_fetcher_robots_redirects_cjk_byte_cap_and_too_large(tmp_path: Path) -> None:
    async def fake_resolve(host: str, _port: int) -> list[str]:
        if host == "private.example.com":
            return ["127.0.0.1"]
        return ["93.184.216.34"]

    async def http_handler(request: httpx.Request) -> httpx.Response:
        host = request.headers.get("host", "")
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /secret\n")
        if request.url.path == "/secret/page":
            return httpx.Response(200, text="should never be fetched")
        if request.url.path == "/redirect-private":
            return httpx.Response(302, headers={"Location": "https://private.example.com/admin"})
        if request.url.path == "/huge":
            return httpx.Response(200, content=b"x" * 5000, headers={"Content-Type": "text/plain"})
        if request.url.path == "/cjk" and host == "pub.example.com":
            html = "<html><head><title>测试</title></head><body><article>" + ("中" * 500) + "</article></body></html>"
            return httpx.Response(
                200, content=html.encode("utf-8"), headers={"Content-Type": "text/html; charset=utf-8"}
            )
        return httpx.Response(404, text="not found")

    async with httpx.AsyncClient(transport=httpx.MockTransport(http_handler)) as client:
        fetcher = WebFetcher(
            FetchConfig(
                cache_path=tmp_path / "fetch.sqlite",
                max_raw_bytes=4096,
                max_text_bytes=300,
                default_max_chars=10000,
            ),
            http_client=client,
            resolver=fake_resolve,
        )
        try:
            with pytest.raises(FetchError) as rob:
                await fetcher.fetch("https://pub.example.com/secret/page")
            assert rob.value.status_code == 422 and rob.value.code == "robots_disallowed"

            with pytest.raises(FetchError) as redir:
                await fetcher.fetch("https://pub.example.com/redirect-private")
            assert redir.value.status_code == 422 and redir.value.code == "blocked_destination"

            with pytest.raises(FetchError) as huge:
                await fetcher.fetch("https://pub.example.com/huge")
            assert huge.value.status_code == 413 and huge.value.code == "too_large"

            cjk = await fetcher.fetch("https://pub.example.com/cjk")
            assert cjk["truncated"] is True
            assert len(cjk["text"].encode("utf-8")) <= 300
            assert cjk["cached"] is False

            cjk_cached = await fetcher.fetch("https://pub.example.com/cjk")
            assert cjk_cached["cached"] is True
        finally:
            await fetcher.aclose()


async def test_gateway_and_sandbox_bridge_end_to_end(tmp_path: Path) -> None:
    async def searx_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"results": [{"title": "Marin", "url": "https://marin.community", "content": "Open LM"}]},
        )

    async def fake_resolve(_host: str, _port: int) -> list[str]:
        return ["93.184.216.34"]

    async def web_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, text="<html><title>Marin</title><body><p>Hello world</p></body></html>")

    async with (
        httpx.AsyncClient(base_url="http://searx.local", transport=httpx.MockTransport(searx_handler)) as searx_client,
        httpx.AsyncClient(transport=httpx.MockTransport(web_handler)) as web_client,
    ):
        searcher = WebSearcher(
            SearchConfig(
                searxng_url="http://searx.local",
                cache_path=tmp_path / "s.sqlite",
                health_db_path=tmp_path / "h.sqlite",
            ),
            http_client=searx_client,
        )
        fetcher = WebFetcher(
            FetchConfig(cache_path=tmp_path / "f.sqlite"), http_client=web_client, resolver=fake_resolve
        )
        app = create_app(
            role=ServiceRole.BOTH,
            searcher=searcher,
            fetcher=fetcher,
            search_budget=CallerBudget(max_per_hour=2),
        )
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(base_url="http://gateway.local", transport=transport) as gw_client:
                # Health & metrics + JSON 404 (no HTML, no trailing-slash redirect).
                health = await gw_client.get("/healthz")
                assert health.status_code == 200 and health.json()["status"] == "ok"
                not_found = await gw_client.post("/v1/search/", json={"query": "x"})
                assert not_found.status_code == 404 and not_found.json()["error"] == "http_404"

                # Sandbox bridge forwards /v1/search, /v1/fetch, and /mcp without leaking capability token.
                bridge_cfg = WebBridgeConfig(
                    search_url="http://gateway.local/v1/search",
                    fetch_url="http://gateway.local/v1/fetch",
                    caller_id="rollout-1",
                )
                bridge = build_bridge_handler(bridge_cfg, gw_client)

                init_resp = await bridge(
                    HttpRequest("POST", "/mcp", json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}).encode())
                )
                assert init_resp.status == 200
                assert "protocolVersion" in json.loads(init_resp.body)["result"]

                list_resp = await bridge(
                    HttpRequest("POST", "/mcp", json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).encode())
                )
                tool_names = [t["name"] for t in json.loads(list_resp.body)["result"]["tools"]]
                assert tool_names == ["web_search", "web_fetch"]

                call_resp = await bridge(
                    HttpRequest(
                        "POST",
                        "/mcp",
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": 3,
                                "method": "tools/call",
                                "params": {"name": "web_search", "arguments": {"query": "marin"}},
                            }
                        ).encode(),
                    )
                )
                call_data = json.loads(call_resp.body)["result"]
                assert call_data["isError"] is False
                assert json.loads(call_data["content"][0]["text"])["results"][0]["title"] == "Marin"

                fetch_resp = await bridge(
                    HttpRequest("POST", "/v1/fetch", json.dumps({"url": "https://marin.community"}).encode())
                )
                assert fetch_resp.status == 200
                assert "Hello world" in json.loads(fetch_resp.body)["text"]

                # Second search succeeds, third search hits caller budget (429 JSON envelope).
                s2 = await bridge(HttpRequest("POST", "/v1/search", json.dumps({"query": "marin"}).encode()))
                assert s2.status == 200
                s3 = await bridge(HttpRequest("POST", "/v1/search", json.dumps({"query": "marin"}).encode()))
                assert s3.status == 429 and json.loads(s3.body)["error"] == "budget_exhausted"

                metrics = await gw_client.get("/metrics")
                assert "search_upstream_requests_total" in metrics.text
                assert "webfetch_outcomes_total" in metrics.text
        finally:
            await searcher.aclose()
            await fetcher.aclose()


async def test_extract_readable_text_strips_noise() -> None:
    html = (
        b"<html><head><title>Doc</title><style>.a{}</style></head>"
        b"<body><nav>menu</nav><main><p>Real content</p><script>bad()</script></main></body></html>"
    )
    extracted = extract_readable_text(html, content_type="text/html")
    assert extracted.title == "Doc" and extracted.via == "readability"
    assert "Real content" in extracted.text and "bad()" not in extracted.text and "menu" not in extracted.text

    with pytest.raises(FetchError) as exc_info:
        extract_readable_text(bytes(range(1, 20)) * 20, content_type="text/html")
    assert exc_info.value.status_code == 502 and exc_info.value.code == "undecodable_body"
