# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import override

import pytest

from taskforge.effects.context import Context
from taskforge.effects.events import Event, Fingerprint, Note, ReplayPolicy, Resolved, ScopeEntered, ScopeExited
from taskforge.effects.issues import Hold, LogFailure, Restart
from taskforge.effects.log import EventLog, Missing, Record, Sink


@dataclass(frozen=True, slots=True)
class _Number(Event[int]):
    value: int


class _FlakySink(Sink):
    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.records: tuple[Record, ...] = ()

    @override
    async def write(self, records: Sequence[Record]) -> None:
        if self.failures:
            self.failures -= 1
            raise OSError("storage unavailable")
        self.records += tuple(records)


async def test_inner_handler_wins_and_observers_see_resolutions() -> None:
    ctx = Context(log=EventLog())
    outer: list[Event[object]] = []
    inner: list[Event[object]] = []

    async def obs_outer(event: Event[object]) -> None:
        outer.append(event)

    async def obs_inner(event: Event[object]) -> None:
        inner.append(event)

    async def doubled(event: _Number) -> int:
        return event.value * 2

    async def tripled(event: _Number) -> int:
        return event.value * 3

    ctx.observe(Event, obs_outer)
    ctx.handle(_Number, doubled)
    async with ctx.scope("outer"):
        assert await ctx.emit(_Number(2)) == 4
        async with ctx.scope("inner"):
            ctx.handle(_Number, tripled)
            ctx.observe(Event, obs_inner)
            assert await ctx.emit(_Number(3)) == 9
        assert await ctx.emit(_Number(4)) == 8
    await ctx.drain()
    assert [e.value for e in outer if isinstance(e, Resolved)] == [4, 9, 8]
    assert [e.value for e in inner if isinstance(e, Resolved)] == [9]
    assert any(isinstance(e, ScopeEntered) and e.name == "inner" for e in outer)
    assert any(isinstance(e, ScopeExited) and not e.failed for e in outer)


async def test_observer_issues_group_on_clean_exit_and_cancel_on_exception() -> None:
    ctx = Context(log=EventLog())

    async def stop(event: Note) -> None:
        raise Hold(event.msg)

    ctx.observe(Note, stop)
    with pytest.raises(ExceptionGroup) as caught:
        async with ctx.scope("child"):
            ctx.emit(Note("first"))
            ctx.emit(Note("second"))
    assert [str(e) for e in caught.value.exceptions] == ["first", "second"]
    await ctx.drain()

    ctx2 = Context(log=EventLog())
    started, cancelled = asyncio.Event(), asyncio.Event()
    seen: list[ScopeExited] = []

    async def waiting(_event: Note) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def exited(event: ScopeExited) -> None:
        seen.append(event)
        raise Hold("exit observer")

    ctx2.observe(Note, waiting)
    ctx2.observe(ScopeExited, exited)
    with pytest.raises(Restart, match="machine gone"):
        async with ctx2.scope("child"):
            ctx2.emit(Note("pending"))
            await started.wait()
            raise Restart("machine gone")
    assert cancelled.is_set() and seen == [ScopeExited("child", True)]
    await ctx2.drain()


async def test_check_awaits_only_declared_issue_kind_and_defers_log_failure() -> None:
    ctx = Context(log=EventLog())
    release = asyncio.Event()

    async def hold(_event: Note) -> None:
        raise Hold("guard")

    async def restart(_event: Note) -> None:
        await release.wait()
        raise Restart("retry")

    async with ctx.scope("work"):
        ctx.observe(Note, hold, raises=Hold)
        ctx.observe(Note, restart, raises=Restart)
        ctx.emit(Note("check"))
        with pytest.raises(ExceptionGroup) as caught:
            await ctx.check(Hold)
        assert isinstance(caught.value.exceptions[0], Hold)
        release.set()
        with pytest.raises(ExceptionGroup) as caught:
            await ctx.check(Restart)
        assert isinstance(caught.value.exceptions[0], Restart)
    await ctx.drain()

    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    transient = _FlakySink(2)
    log = EventLog(sink=transient, sleep=fake_sleep)
    await log.record(Note("durable"))
    assert [r.event for r in transient.records] == [Note("durable")] and delays == [1, 2]

    ctx2 = Context(log=EventLog(sink=_FlakySink(100), sleep=fake_sleep))
    async with ctx2.scope("work"):
        ctx2.emit(Note("buffered"))
        await ctx2.check(Hold)
        with pytest.raises(RuntimeError):
            await ctx2.drain()
    with pytest.raises(ExceptionGroup) as caught:
        await ctx2.drain()
    assert all(isinstance(e, LogFailure) for e in caught.value.exceptions)


@pytest.mark.parametrize("policy", [ReplayPolicy.CACHE, ReplayPolicy.REEXECUTE])
async def test_replay_uses_emit_time_fingerprints(policy: ReplayPolicy) -> None:
    log = EventLog()
    fingerprint = Fingerprint("fake", "before", policy)
    await log.record(Resolved(_Number(1), (fingerprint,), 10))
    await log.record(Resolved(_Number(2), (fingerprint,), 20))
    ctx = Context(log=log)
    resource = object()
    current = fingerprint
    executed: list[int] = []

    async def execute(event: _Number, obj: object) -> int:
        assert obj is resource
        executed.append(event.value)
        return event.value * 100

    ctx.resource(resource, lambda: current)
    ctx.handle(_Number, execute, uses=(resource,))
    async with ctx.scope("replay"):
        second = ctx.emit(_Number(2))
        current = Fingerprint("fake", "after", policy)
        assert await second == (20 if policy == ReplayPolicy.CACHE else 200)
        assert await ctx.emit(_Number(1)) == 100
        current = fingerprint
        assert await ctx.emit(_Number(1)) == (10 if policy == ReplayPolicy.CACHE else 100)
    await ctx.drain()
    assert executed == ([1] if policy == ReplayPolicy.CACHE else [2, 1, 1])
    assert isinstance(log.lookup(_Number(9), (fingerprint,)), Missing)


async def test_concurrent_scopes_unawaited_and_observer_started_failures() -> None:
    ctx = Context(log=EventLog())
    arrived = [asyncio.Event(), asyncio.Event()]
    seen: list[list[int]] = [[], []]

    async def worker(index: int) -> int:
        async def execute(event: _Number) -> int:
            return event.value + index

        async def observe(event: _Number) -> None:
            seen[index].append(event.value)

        async with ctx.scope(str(index)):
            ctx.handle(_Number, execute)
            ctx.observe(_Number, observe)
            arrived[index].set()
            await arrived[1 - index].wait()
            return await ctx.emit(_Number(index * 10))

    assert await asyncio.gather(worker(0), worker(1)) == [0, 11] and seen == [[0], [10]]

    async def fail(_event: _Number) -> int:
        raise Restart("lost effect")

    async def start_child(_event: Note) -> None:
        ctx.emit(_Number(1))

    ctx.handle(_Number, fail)
    with pytest.raises(ExceptionGroup) as caught:
        async with ctx.scope("unawaited"):
            ctx.emit(_Number(1))
    assert isinstance(caught.value.exceptions[0], Restart)

    ctx.observe(Note, start_child)
    with pytest.raises(ExceptionGroup) as caught2:
        async with ctx.scope("observer-child"):
            ctx.emit(Note("start"))
    assert isinstance(caught2.value.exceptions[0], Restart)
    await ctx.drain()
