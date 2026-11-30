# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ModelClient availability windows, time_limit cutoff, AvailabilityRetrier, and wiring."""

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, override

import httpx
import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from rolloutengine.models import GenerationLimitReached, ModelRequest

from taskforge import wiring
from taskforge.llm import glm_provider, transport
from taskforge.llm.client import (
    CONFIRMATION_INTERVAL,
    AttemptFailed,
    AttemptOutcome,
    GenerationTimedOut,
    ModelClient,
    ModelUnavailable,
    Progress,
    Provider,
)
from taskforge.llm.policy import LLMPolicy, RetryPolicy
from taskforge.llm.transport import (
    AvailabilityRetrier,
    EndpointUnavailable,
    FixedEndpoint,
    GlmEndpoint,
    Pool,
    PooledEndpoint,
    RelayEndpoint,
    endpoint_source,
)
from taskforge.models import Completion, Message, Role, Usage
from taskforge.policy import load_policy
from taskforge.resources.inference import InferenceRequest
from taskforge.test_support import VirtualClock
from taskforge.wiring import solver_turn

type Act = Callable[[Progress], Awaitable[Completion]]
DEFAULTS = Path(__file__).parents[2] / "src/taskforge/policy/defaults"


class _ScriptedProvider(Provider):
    model = "glm-5.3"

    def __init__(self, acts: Sequence[Act]) -> None:
        self._acts = list(acts)
        self.calls = 0

    @override
    async def stream(self, body: Mapping[str, Any], progress: Progress) -> Completion:
        self.calls += 1
        return await self._acts.pop(0)(progress)


def _ok(content: str = "ok") -> Act:
    async def act(_: Progress) -> Completion:
        return Completion(content, usage=Usage(10, 5))

    return act


def _fail(outcome: AttemptOutcome, chunks: Sequence[dict[str, Any]] = (), status: int | None = None) -> Act:
    async def act(progress: Progress) -> Completion:
        for chunk in chunks:
            progress.on_chunk(chunk)
        raise AttemptFailed(outcome, "failed", status)

    return act


def _chunk(**delta: object) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}


def _client(acts: Sequence[Act], retry: RetryPolicy, clock: VirtualClock) -> tuple[_ScriptedProvider, ModelClient]:
    provider = _ScriptedProvider(acts)
    return provider, ModelClient(provider, retry, role="solver", clock=clock, sleep=clock.sleep)


async def test_availability_window_backoff_cap_and_deadline_expiry() -> None:
    clock = VirtualClock()
    outcomes = (
        AttemptOutcome.RETRYABLE_STATUS,
        AttemptOutcome.STALLED,
        AttemptOutcome.ABORTED,
        AttemptOutcome.INCOMPLETE_STREAM,
    )
    acts = [_fail(o, status=503 if o is AttemptOutcome.RETRYABLE_STATUS else None) for o in outcomes * 3] + [_ok()]
    provider, client = _client(acts, RetryPolicy(3600.0, 1.0, 120.0, 2.0), clock)
    assert (await client.complete((), LLMPolicy())).content == "ok" and provider.calls == 13
    assert max(clock.waits) == 120.0 and clock.waits[:4] == [1.0, 2.0, 4.0, 8.0]

    short_clock = VirtualClock()
    _, short_client = _client(
        [_fail(AttemptOutcome.RETRYABLE_STATUS, status=503)] * 10, RetryPolicy(5.0, 1.0, 60.0, 2.0), short_clock
    )
    with pytest.raises(ModelUnavailable, match=r"5\.0s") as caught:
        await short_client.complete((), LLMPolicy())
    assert short_clock.now == 5.0 and short_clock.waits == [1.0, 2.0, 2.0] and len(caught.value.attempts) == 3


@pytest.mark.parametrize(
    ("cut", "renews"),
    [
        (_fail(AttemptOutcome.INCOMPLETE_STREAM, [_chunk(content="a")]), True),
        (_fail(AttemptOutcome.STALLED, [_chunk(content="a")]), False),
        (_fail(AttemptOutcome.INCOMPLETE_STREAM, [_chunk(role="assistant")]), False),
        (_fail(AttemptOutcome.INCOMPLETE_STREAM, [_chunk(tool_calls=[{"index": 0}])]), False),
    ],
    ids=["partial-content", "stall", "role-envelope", "tool-envelope"],
)
async def test_window_renewal_only_on_non_stall_progress_and_at_most_once(cut: Act, renews: bool) -> None:
    clock = VirtualClock()
    busy = _fail(AttemptOutcome.RETRYABLE_STATUS, status=503)
    _, client = _client([busy, busy, cut, busy, _ok("done")], RetryPolicy(5.0, 1.0, 60.0, 2.0), clock)
    if renews:
        assert (await client.complete((), LLMPolicy())).content == "done"
    else:
        with pytest.raises(ModelUnavailable):
            await client.complete((), LLMPolicy())

    repeat_clock = VirtualClock()
    partial = _fail(AttemptOutcome.INCOMPLETE_STREAM, [_chunk(content="1")])
    _, repeat_client = _client([partial] * 10, RetryPolicy(3.0, 1.0, 1.0, 1.0), repeat_clock)
    with pytest.raises(ModelUnavailable):
        await repeat_client.complete((), LLMPolicy())
    assert repeat_clock.now == 3.0


async def test_availability_retrier_standalone_for_clef_reuse() -> None:
    clock = VirtualClock()
    window = AvailabilityRetrier(10.0, 1.0, 4.0, 2.0, clock=clock, sleep=clock.sleep).start()
    assert await window.wait() is True and await window.wait(retry_after=5.0) is True and await window.wait() is False
    assert clock.waits == [1.0, 5.0, 4.0] and clock.now == 10.0


@pytest.mark.parametrize("prior_fault", [False, True], ids=["first-attempt", "after-fault"])
async def test_time_limit_confirmed_cutoff_and_solver_turn_translation(prior_fault: bool) -> None:
    clock = VirtualClock()

    async def slow_stream(progress: Progress) -> Completion:
        clock.now += 50.0
        for _ in range(30):
            clock.now += 1.0
            progress.on_chunk(_chunk(content="x"))
        return Completion("too late")

    acts: list[Act] = [_fail(AttemptOutcome.RETRYABLE_STATUS, status=503), slow_stream] if prior_fault else [slow_stream]
    _, client = _client(acts, RetryPolicy(60.0, 1.0, 1.0, 1.0, time_limit=10.0), clock)
    with pytest.raises(GenerationTimedOut):
        await client.complete((), LLMPolicy())
    assert clock.now == (1.0 if prior_fault else 0.0) + 50.0 + 1.0 + 10.0 + CONFIRMATION_INTERVAL

    fin_clock = VirtualClock()

    async def finishes_past_limit(progress: Progress) -> Completion:
        progress.on_chunk(_chunk(content="a"))
        fin_clock.now += 15.0
        progress.on_chunk({"choices": [{"index": 0, "delta": {"content": "b"}, "finish_reason": "stop"}]})
        return Completion("ab", usage=Usage(1, 2))

    _, ok_client = _client([finishes_past_limit], RetryPolicy(60.0, 1.0, 1.0, 1.0, time_limit=10.0), fin_clock)
    assert (await ok_client.complete((), LLMPolicy())).content == "ab"

    req = ModelRequest(({"role": "user", "content": "solve"},), {})
    for act, limit in ((slow_stream, 1.0), (_fail(AttemptOutcome.CONTEXT_OVERFLOW, status=400), None)):
        _, solver_client = _client([act], RetryPolicy(60.0, 1.0, 1.0, 1.0, time_limit=limit), clock)
        with pytest.raises(GenerationLimitReached):
            await solver_turn(solver_client, LLMPolicy(), req)


async def test_endpoints_and_wiring_runtime_without_max_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        endpoint_source("http://a/v1", "/user/relay", "tok", "glm-5.3", "high")
    fixed = endpoint_source("http://a/v1", None, "tok", "glm-5.3", "high")
    assert PooledEndpoint(fixed, Pool.BULK).current().pool is Pool.BULK

    relay = RelayEndpoint("/user/relay", "tok", Pool.HIGH, "glm-5.3")
    monkeypatch.setattr(transport, "iris_ctx", lambda: SimpleNamespace(client=None))
    with pytest.raises(EndpointUnavailable, match="unavailable"):
        relay.current()

    def _raise_down(_model: str) -> object:
        raise ConnectError(Code.UNAVAILABLE, "down")

    bad_client = SimpleNamespace(resolver_for_job=lambda _j: SimpleNamespace(resolve=_raise_down))
    monkeypatch.setattr(transport, "iris_ctx", lambda: SimpleNamespace(client=bad_client))
    with pytest.raises(EndpointUnavailable, match="lookup failed"):
        relay.current()

    bodies: list[dict[str, object]] = []
    sse = "".join(
        f"data: {json.dumps(c)}\n\n"
        for c in (
            {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2}},
        )
    )

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, text=sse + "data: [DONE]\n\n")

    original = httpx.AsyncClient

    class _MockClient(original):
        def __init__(self, **kwargs: Any) -> None:
            kwargs["transport"] = httpx.MockTransport(respond)
            super().__init__(**kwargs)

    monkeypatch.setattr(glm_provider.httpx, "AsyncClient", _MockClient)
    monkeypatch.setattr(wiring, "get_job_info", lambda: SimpleNamespace(controller_address="http://unused"))
    source = FixedEndpoint(GlmEndpoint("http://fake/v1", "tok", Pool.HIGH))
    req = InferenceRequest((Message(Role.USER, "hi"),), (), LLMPolicy())
    async with wiring.runtime(load_policy(DEFAULTS), source, "key") as (_, resources):
        for role in ("author", "solver", "adversary"):
            await resources.inference_for(role).complete(req)
        assert resources.inference_for("author").fingerprint() != resources.inference_for("adversary").fingerprint()
    assert [body["model"] for body in bodies] == ["deepseek-v4.1-flash", "glm-5.3", "glm-5.3"]
    assert all("max_tokens" not in body and "max_completion_tokens" not in body for body in bodies)
