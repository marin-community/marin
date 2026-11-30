# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Clef decision-model grading, cached ``DecisionModelRead`` effects, and outage parking."""

import asyncio
import json
import logging
import math
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import ClassVar, Protocol, override

import httpx
from rolloutengine.models import GradedRollout, Model, Rollout, TaskRolloutSpec
from taskcompendium.chat import chat_conversation
from taskcompendium.decision_model import DecisionModelConnection, DecisionModelRequest, grade_decision_model_answer
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import GradingAttempt

from taskforge.effects.context import Context
from taskforge.effects.events import Event, Fingerprint, ReplayPolicy, Retrying, digest, event_digest
from taskforge.effects.issues import DecisionModelUnavailable, Hold, describe_exception
from taskforge.effects.retry import Notify
from taskforge.llm import transport
from taskforge.policy import DecisionModelSettings
from taskforge.resources.rollouts import Engine

logger = logging.getLogger(__name__)
DOWN_STATUSES = frozenset({404, 408, 429})
DIAGNOSTIC_LIMIT = 300
DEFERRED = 75


class DecisionModelDown(Exception):
    def __init__(self, reason: str, retry_after: float = 0.0) -> None:
        super().__init__(reason)
        self.retry_after = retry_after


class DecisionModelReader(Protocol):
    async def read(self, request: DecisionModelRequest) -> float: ...
    async def health(self) -> bool: ...


def _expected_level(body: str, num_levels: int) -> float:
    try:
        probs = json.loads(body)["answers"]["whole"]["probabilities"]
        values = [probs[str(level)] for level in range(num_levels)]
        if any(isinstance(v, bool) for v in values):
            raise TypeError("a boolean is no probability")
        weights = [float(v) for v in values]
        total = sum(weights)
        if not all(math.isfinite(x) for x in (*weights, total)) or min(weights) < 0 or not total > 0:
            raise ValueError(f"probabilities {weights} are not a distribution")
    except (ValueError, LookupError, TypeError, ArithmeticError) as error:
        detail = f"{describe_exception(error)}; body {body}"
        raise Hold(f"Decision model answered unusably: {detail[:DIAGNOSTIC_LIMIT]}") from None
    return sum(i * w for i, w in enumerate(weights)) / total


class ClefReader(DecisionModelReader):
    """Clef HTTP reader reusing ``EndpointResolver`` for lazy Iris relay resolution."""

    def __init__(self, source: transport.EndpointSource, http: httpx.AsyncClient) -> None:
        self._resolver = transport.EndpointResolver(source)
        self._http = http

    async def _send(self, method: str, route: str, body: object = None) -> httpx.Response:
        try:
            ep = await self._resolver.resolve()
            headers = {"Authorization": f"Bearer {ep.token}"}
            return await self._http.request(method, f"{ep.base_url}{route}", headers=headers, json=body, timeout=None)
        except transport.EndpointUnavailable as error:
            raise DecisionModelDown(str(error)) from error
        except httpx.TransportError as error:
            self._resolver.invalidate()
            raise DecisionModelDown(f"unreachable: {type(error).__name__}") from error

    @override
    async def read(self, request: DecisionModelRequest) -> float:
        state = {
            "task_deliverable": request.deliverable,
            "rubric": request.rubric,
            "y_reference_answer": request.reference,
            "z_candidate_answer": request.candidate,
        }
        question = {"type": "score", "instructions": request.question, "criteria": list(request.levels)}
        response = await self._send(
            "POST", "/systemone", {"model": "clef", "state": state, "questions": {"whole": question}}
        )
        status = response.status_code
        if status in DOWN_STATUSES or status >= 500:
            if status == 404:
                self._resolver.invalidate()
            raise DecisionModelDown(f"HTTP {status}: {response.text[:200]}", transport.parse_retry_after(response))
        if status != 200:
            raise Hold(f"Decision model refused the read with HTTP {status}: {response.text[:DIAGNOSTIC_LIMIT]}")
        return _expected_level(response.text, len(request.levels))

    @override
    async def health(self) -> bool:
        try:
            async with asyncio.timeout(5.0):
                response = await self._send("GET", "/systemone/health")
        except (DecisionModelDown, TimeoutError):
            return False
        if response.status_code == 404:
            self._resolver.invalidate()
        return response.status_code == 200


def clef_reader(source: transport.EndpointSource, route: str, http: httpx.AsyncClient) -> ClefReader:
    """Build a ``ClefReader``, targeting ``route`` when ``source`` is a ``RelayEndpoint``."""
    routed = replace(source, model=route) if isinstance(source, transport.RelayEndpoint) else source
    logger.info("MODEL role=decision_model route=%s endpoint=%r", route, routed)
    return ClefReader(routed, http)


@dataclass(frozen=True, slots=True)
class DecisionModelRead(Event[float]):
    kind: ClassVar[str] = "decision_model.read"
    request: DecisionModelRequest


@dataclass(slots=True)
class _Flight:
    task: asyncio.Task[float]
    waiters: int = 0


@dataclass(slots=True)
class DecisionModel:
    """Bounded-concurrency decision-model executor backed by ``AvailabilityRetrier``."""

    reader: DecisionModelReader
    policy: DecisionModelSettings
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    gate: asyncio.Semaphore = field(init=False)
    _retrier: transport.AvailabilityRetrier = field(init=False)
    down: str | None = field(default=None, init=False)
    in_flight: dict[str, _Flight] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.gate = asyncio.Semaphore(self.policy.concurrency)
        p = self.policy
        self._retrier = transport.AvailabilityRetrier(
            p.unavailable_wait, p.backoff_initial, p.backoff_maximum, 2.0, self.clock, self.sleep
        )

    def fingerprint(self) -> Fingerprint:
        return Fingerprint("decision_model", digest(self.policy.model), ReplayPolicy.CACHE)

    def _unavailable(self, fallback: str) -> DecisionModelUnavailable:
        last = fallback if self.down is None else f"last {self.down}"
        return DecisionModelUnavailable(
            f"{self.policy.model} gave no read within {self.policy.unavailable_wait:g}s: {last}"
        )

    async def level(self, event: DecisionModelRead, notify: Notify) -> float:
        window = self._retrier.start()
        try:
            await asyncio.wait_for(self.gate.acquire(), timeout=max(0.0, window.remaining()))
        except TimeoutError:
            raise self._unavailable(f"none of its {self.policy.concurrency} read slots came free") from None
        try:
            attempt = 1
            while (remaining := window.remaining()) > 0:
                try:
                    budget = min(self.policy.request_timeout, remaining)
                    raw: object = await asyncio.wait_for(self.reader.read(event.request), timeout=budget)
                    top = len(event.request.levels) - 1
                    if isinstance(raw, bool) or not isinstance(raw, int | float) or not 0 <= raw <= top:
                        raise Hold(f"Decision model returned off-scale level {raw!r} (expected 0..{top})")
                    self.down = None
                    return float(raw)
                except DecisionModelDown as error:
                    reason = str(error)
                    asked = error.retry_after
                except TimeoutError:
                    if remaining < self.policy.request_timeout or window.remaining() <= 0:
                        break
                    reason = f"no answer within {self.policy.request_timeout:g}s"
                    asked = 0.0
                self.down = reason
                if window.remaining() <= 0:
                    break
                notify(Retrying(event, attempt, reason))
                attempt += 1
                if not await window.wait(retry_after=asked):
                    break
        finally:
            self.gate.release()
        raise self._unavailable("its read went unanswered")


async def read_level(event: DecisionModelRead, model: DecisionModel, *, notify: Notify) -> float:
    """Single-flight wrapper deduplicating concurrent equal ``DecisionModelRead`` calls."""
    key = event_digest(event)
    if (flight := model.in_flight.get(key)) is None:
        flight = model.in_flight[key] = _Flight(asyncio.create_task(model.level(event, notify)))
    flight.waiters += 1
    try:
        return await asyncio.shield(flight.task)
    finally:
        flight.waiters -= 1
        current = asyncio.current_task()
        taken = flight.task.done() and (current is None or not current.cancelling())
        if (taken or not flight.waiters) and model.in_flight.get(key) is flight:
            del model.in_flight[key]
        if not flight.task.done() and not flight.waiters:
            flight.task.cancel()
            await asyncio.gather(flight.task, return_exceptions=True)


def recorded_reads(connection: DecisionModelConnection, ctx: Context) -> DecisionModelConnection:
    async def _read(request: DecisionModelRequest) -> float:
        return await ctx.emit(DecisionModelRead(request))

    return replace(connection, read=_read)


async def regraded(spec: TaskRolloutSpec, rollout: Rollout, *, ctx: Context) -> GradeResult:
    """Grade a cached generation whose decision-model read was deferred, through recorded reads."""
    if spec.decision_model is None:
        raise ValueError(f"Task {spec.task.id} deferred its grade without a decision-model grader")
    chats = [record.messages for record in rollout.conversations if record.steps]
    if not chats:
        return GradeResult(Outcome.UNAVAILABLE, None, "the generation recorded no model turn to grade")
    attempt = GradingAttempt(chat_conversation(list(chats[-1])), rollout.outputs, stop_reason=rollout.stop_reason)
    return await grade_decision_model_answer(spec.task, attempt, recorded_reads(spec.decision_model, ctx))


@dataclass(frozen=True, slots=True)
class DecisionModelEngine:
    """Bind each decision-model spec's read to cached ``DecisionModelRead`` effects."""

    engine: Engine
    ctx: Context

    async def run_task(self, spec: TaskRolloutSpec, model: Model, *, run_id: str | None = None) -> GradedRollout:
        if (connection := spec.decision_model) is not None:
            spec = spec.model_copy(update={"decision_model": recorded_reads(connection, self.ctx)})
        return await self.engine.run_task(spec, model, run_id=run_id)


@dataclass(slots=True)
class OutagePark:
    """Park ``DEFERRED`` decision-model proposals until ``/systemone/health`` recovers."""

    reader: DecisionModelReader
    retry_interval: float
    max_deferrals: int = 3
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    parked: deque[tuple[str, bool]] = field(default_factory=deque, init=False)
    ready: deque[tuple[str, bool]] = field(default_factory=deque, init=False)
    deferrals: dict[str, int] = field(default_factory=dict, init=False)
    waiting: asyncio.Task[None] | None = field(default=None, init=False)

    async def _poll(self) -> None:
        while not await self.reader.health():
            await self.sleep(self.retry_interval)

    def should_park(self, is_decision_model: bool) -> bool:
        return is_decision_model and self.waiting is not None

    def defer(self, path: str) -> bool:
        """Park ``path`` after exit ``DEFERRED`` if under ``max_deferrals``; return False when capped."""
        count = self.deferrals.get(path, 0) + 1
        self.deferrals[path] = count
        if count > self.max_deferrals:
            return False
        self.park(path, resume_held=True)
        return True

    def park(self, path: str, *, resume_held: bool) -> None:
        if self.ready:
            self.parked.extend(self.ready)
            self.ready.clear()
        self.parked.append((path, resume_held))
        if self.waiting is None:
            self.waiting = asyncio.create_task(self._poll())

    def on_recovered(self) -> None:
        self.ready.extend(self.parked)
        self.parked.clear()
        self.waiting = None

    def next_ready(self) -> tuple[str, bool] | None:
        return self.ready.popleft() if self.ready else None

    async def close(self) -> None:
        if self.waiting is not None:
            self.waiting.cancel()
            await asyncio.gather(self.waiting, return_exceptions=True)
            self.waiting = None
