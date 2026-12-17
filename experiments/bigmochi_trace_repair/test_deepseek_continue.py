# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.bigmochi_trace_repair import common, deepseek_continue
from experiments.bigmochi_trace_repair.deepseek_continue import split_completion


def test_split_completion_keeps_first_reasoning_boundary_and_stops_at_eos():
    assert split_completion([21, 22, 128822, 31, 128822, 32, 1, 99]) == (
        [21, 22],
        [31, 128822, 32],
    )


def test_split_completion_accepts_server_omitting_eos():
    assert split_completion([21, 128822, 31]) == ([21], [31])


def test_split_completion_rejects_unclosed_reasoning():
    with pytest.raises(ValueError, match="without closing reasoning"):
        split_completion([21, 22, 1])


def test_long_budget_leaves_65536_tokens_after_the_same_prefill(monkeypatch):
    requests = []

    def fake_server(endpoint, url, body):
        requests.append((url, body))
        if url.endswith("/completions"):
            return {"choices": [{"finish_reason": "stop", "token_ids": [75, deepseek_continue.THINK_CLOSE, 76, 1]}]}
        if url.endswith("/detokenize"):
            return {"prompt": "text"}
        return {"tokens": [7] * 8192 if "prompt" in body else [2, deepseek_continue.THINK_OPEN]}

    monkeypatch.setattr(deepseek_continue, "post_json", fake_server)
    continuation = deepseek_continue.complete(
        common.Endpoint("http://replica/v1", "fake"),
        [{"role": "user", "content": "Count."}],
        "I started the count.",
        max_tokens=deepseek_continue.LONG_CONTINUATION_LIMIT,
        response_limit=deepseek_continue.LONG_RESPONSE_LIMIT,
    )
    generation = next(body for url, body in requests if url.endswith("/completions"))
    assert generation["max_tokens"] == 65_536
    assert len(generation["prompt"]) == 8194
    assert continuation.reasoning_tokens == 1
    assert continuation.generated_tokens == 4
