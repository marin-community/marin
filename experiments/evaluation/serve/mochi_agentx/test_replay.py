# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

import httpx
import pytest

from experiments.evaluation.serve.mochi_agentx.replay import Cohort, Session, Turn, replay


def test_fixed_replay_keeps_order_across_retries_and_rejects_short_generation():
    """A short final reply invalidates the makespan even if HTTP itself succeeded."""
    cohort = Cohort(
        "synthetic",
        [Session(f"s{i}", [Turn([i, 0], 2, 0), Turn([i, 1], 3, 0)]) for i in range(3)],
    )
    calls = []

    async def serve(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompt = tuple(body["prompt"])
        calls.append((prompt, request.url.host, request.headers["X-Data-Parallel-Rank"]))
        await asyncio.sleep(0)
        if prompt == (0, 0) and sum(call[0] == prompt for call in calls) == 1:
            return httpx.Response(503)
        output_tokens = body["max_tokens"] - (prompt == (2, 1))
        event = {"choices": [{"text": "x"}], "usage": {"prompt_tokens": 2, "completion_tokens": output_tokens}}
        return httpx.Response(200, text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            return await replay(cohort, ["http://replica0", "http://replica1"], 2, "mochi", client)

    result = asyncio.run(run())

    assert calls[:3] == [((0, 0), "replica0", "0"), ((1, 0), "replica1", "0"), ((2, 0), "replica0", "1")]
    for session in range(3):
        session_calls = [call for call in calls if call[0][0] == session]
        assert [call[0][1] for call in session_calls] == ([0, 0, 1] if session == 0 else [0, 1])
        assert len({call[1:] for call in session_calls}) == 1
    requests = {(row.session, row.turn): row for row in result.requests}
    assert requests["s0", 0].retried
    assert requests["s0", 0].completed_seconds <= requests["s0", 1].sent_seconds
    assert [(error.session, error.turn) for error in result.failed_requests] == [("s2", 1)]
    with pytest.raises(RuntimeError, match="completed 5/6 turns"):
        result.validate()
