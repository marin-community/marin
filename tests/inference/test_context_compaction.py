# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for automatic server-side conversation compaction in the dashboard proxy."""

from __future__ import annotations

from marin.inference.dashboard_server import ServingInfo, bind_serving_socket, build_dashboard_app, serve_app_background
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient


def _fake_token_count(messages: list[dict[str, object]]) -> int:
    # Deterministic tokenizer proxy: ~1 token per 2 chars + 10 per message.
    total = 0
    for msg in messages:
        content = str(msg.get("content") or "")
        total += max(1, len(content) // 2) + 10
    return total


def test_dashboard_compacts_history_preserving_system_recent_and_current_turn():
    forwarded_payloads: list[dict[str, object]] = []
    summary_fail = {"fail": False}

    async def fake_tokenize(request: Request):
        body = await request.json()
        return JSONResponse({"count": _fake_token_count(body.get("messages") or [])})

    async def fake_chat(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        if messages and "conversation memory summaries" in str(messages[0].get("content", "")):
            if summary_fail["fail"]:
                return JSONResponse({"error": "summary unavailable"}, status_code=503)
            return JSONResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "- User's name is Alex.\n- Working on voice latency.",
                            }
                        }
                    ]
                }
            )
        forwarded_payloads.append(body)
        return JSONResponse({"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    llm_app = Starlette(
        routes=[
            Route("/health", lambda _req: JSONResponse({"status": "ok"})),
            Route("/tokenize", fake_tokenize, methods=["POST"]),
            Route("/v1/chat/completions", fake_chat, methods=["POST"]),
        ]
    )

    with (
        bind_serving_socket("127.0.0.1", 0) as llm_sock,
        serve_app_background(llm_app, llm_sock, name="test-compact-llm", log_level="error"),
    ):
        info = ServingInfo(
            model="mochi-test",
            backend="vllm",
            tensor_parallel_size=1,
            max_model_len=40000,
            dtype="bfloat16",
            has_chat_template=True,
            endpoint="/serve/mochi",
        )
        dashboard = build_dashboard_app(
            upstream_base_url=f"http://127.0.0.1:{llm_sock.getsockname()[1]}",
            model_id="mochi-test",
            info=info,
        )
        with TestClient(dashboard) as client:
            # /info exposes the documented compaction threshold.
            compaction_meta = client.get("/info").json()["context_compaction"]
            assert compaction_meta["enabled"] is True
            assert compaction_meta["default_max_tokens"] == 32768
            assert compaction_meta["prompt_budget_at_default_max_tokens"] == 40000 - 32768 - 512

            # Short conversation passes through unmodified without compaction headers.
            short_resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "mochi-test",
                    "max_tokens": 32768,
                    "messages": [
                        {"role": "system", "content": "You are Marin Mochi Snappy."},
                        {"role": "user", "content": "Hello!"},
                    ],
                },
            )
            assert short_resp.status_code == 200
            assert "x-marin-context-compacted" not in short_resp.headers
            assert len(forwarded_payloads[-1]["messages"]) == 2

            # Empty-content assistant turns are stripped and adjacent user turns coalesced before forwarding.
            sanitized_resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "mochi-test",
                    "max_tokens": 32768,
                    "messages": [
                        {"role": "system", "content": "You are Marin Mochi Snappy."},
                        {"role": "user", "content": "First question"},
                        {"role": "assistant", "content": "", "reasoning_content": "orphan reasoning"},
                        {"role": "user", "content": "Second question"},
                    ],
                },
            )
            assert sanitized_resp.status_code == 200
            assert forwarded_payloads[-1]["messages"] == [
                {"role": "system", "content": "You are Marin Mochi Snappy."},
                {"role": "user", "content": "First question\n\nSecond question"},
            ]

            # Long history exceeding prompt_budget (6720 tokens) triggers automatic summarization compaction.
            long_messages = [{"role": "system", "content": "SYSTEM_IDENTITY_KEEP_ME"}]
            for i in range(18):
                long_messages.append({"role": "user", "content": f"Old turn {i}: " + ("alpha " * 140)})
                long_messages.append({"role": "assistant", "content": f"Old reply {i}: " + ("beta " * 140)})
            long_messages.append({"role": "user", "content": "CURRENT_TURN_MUST_STAY"})

            compacted_resp = client.post(
                "/v1/chat/completions",
                json={"model": "mochi-test", "max_tokens": 32768, "messages": long_messages},
            )
            assert compacted_resp.status_code == 200
            assert compacted_resp.headers.get("x-marin-context-compacted") == "true"
            assert compacted_resp.headers.get("x-marin-context-compaction-mode") == "summarize"
            sent = forwarded_payloads[-1]["messages"]
            assert sent[0]["content"] == "SYSTEM_IDENTITY_KEEP_ME"
            assert sent[-1]["content"] == "CURRENT_TURN_MUST_STAY"
            assert any("[Earlier conversation summary]" in str(m.get("content", "")) for m in sent)
            assert _fake_token_count(sent) <= 40000 - 32768 - 512

            # When summarization fails, compaction falls back cleanly to deterministic turn trimming.
            summary_fail["fail"] = True
            trimmed_resp = client.post(
                "/v1/chat/completions",
                json={"model": "mochi-test", "max_tokens": 32768, "messages": long_messages},
            )
            assert trimmed_resp.status_code == 200
            assert trimmed_resp.headers.get("x-marin-context-compacted") == "true"
            assert trimmed_resp.headers.get("x-marin-context-compaction-mode") == "trim"
            sent_trimmed = forwarded_payloads[-1]["messages"]
            assert sent_trimmed[0]["content"] == "SYSTEM_IDENTITY_KEEP_ME"
            assert sent_trimmed[-1]["content"] == "CURRENT_TURN_MUST_STAY"
            assert _fake_token_count(sent_trimmed) <= 40000 - 32768 - 512
