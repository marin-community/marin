# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from dataclasses import dataclass

import pytest

from taskforge.effects.cache import MemoryCache, MemoryTraceSink, NullCache
from taskforge.effects.context import Context
from taskforge.effects.events import Billing, Event, Fingerprint, Note, ReplayPolicy, Resolved, ScopeEntered, ScopeExited
from taskforge.effects.issues import Hold, Restart


@dataclass(frozen=True, slots=True)
class _Echo(Event[str]):
    kind = "test.echo"
    text: str


@dataclass(frozen=True, slots=True)
class _Resource:
    name: str
    version: str
    policy: ReplayPolicy = ReplayPolicy.CACHE

    def fingerprint(self) -> Fingerprint:
        return Fingerprint(self.name, self.version, self.policy)


async def test_context_caches_by_fingerprint_and_reexecutes_non_cacheable() -> None:
    cache = MemoryCache()
    trace = MemoryTraceSink()
    calls = 0

    async def echo(event: _Echo, resource: _Resource) -> str:
        nonlocal calls
        calls += 1
        return f"{resource.version}:{event.text}:{calls}"

    ctx = Context(cache=cache, trace=trace)
    r1 = _Resource("svc", "v1")
    async with ctx.scope("work", bills=Billing.AUTHOR):
        ctx.handle(_Echo, echo, r1)
        assert await ctx.emit(_Echo("hi")) == "v1:hi:1"
        assert await ctx.emit(_Echo("hi")) == "v1:hi:1"
        assert await ctx.cached_value(_Echo("hi")) == "v1:hi:1"
        assert await ctx.cached_value(_Echo("miss")) is None
        await ctx.invalidate(_Echo("hi"))
        assert await ctx.cached_value(_Echo("hi")) is None
        assert await ctx.emit(_Echo("hi")) == "v1:hi:2"

        # Changing fingerprint misses cache.
        ctx.handle(_Echo, echo, _Resource("svc", "v2"))
        assert await ctx.emit(_Echo("hi")) == "v2:hi:3"

        # REEXECUTE never reads or writes cache.
        ctx.handle(_Echo, echo, _Resource("env", "live", ReplayPolicy.REEXECUTE))
        assert await ctx.emit(_Echo("hi")) == "live:hi:4"
        assert await ctx.emit(_Echo("hi")) == "live:hi:5"

    await ctx.drain()
    echo_rows = [row for row in trace.rows if row.kind == "test.echo"]
    assert [(row.replayed, row.billed) for row in echo_rows] == [
        (False, Billing.AUTHOR),
        (True, None),
        (False, Billing.AUTHOR),
        (False, Billing.AUTHOR),
        (False, None),
        (False, None),
    ]


async def test_context_scopes_observers_check_and_billing_override() -> None:
    trace = MemoryTraceSink()
    seen: list[str] = []
    ctx = Context(cache=NullCache(), trace=trace)

    async def on_note(event: Note) -> None:
        seen.append(event.msg)

    async def on_resolved(event: Resolved[object]) -> None:
        if event.value == "boom":
            raise Hold("observer hold")

    async def echo(event: _Echo) -> str:
        return event.text

    async with ctx.scope("outer", bills=Billing.AUTHOR):
        ctx.observe(Note, on_note)
        ctx.handle(_Echo, echo)
        ctx.notify(Note("hello"))
        async with ctx.scope("inner", bills=Billing.JUDGE):
            ctx.observe(Resolved, on_resolved)
            assert await ctx.emit(_Echo("ok")) == "ok"
            await ctx.check()
            assert await ctx.emit(_Echo("boom")) == "boom"
            with pytest.raises(ExceptionGroup) as caught:
                await ctx.check()
            assert caught.value.subgroup(Hold) is not None
        assert await ctx.emit(_Echo("after")) == "after"
    await ctx.drain()
    assert seen == ["hello"]
    billed = [row.billed for row in trace.rows if row.kind == "test.echo"]
    assert billed == [Billing.JUDGE, Billing.JUDGE, Billing.AUTHOR]


async def test_exceptional_scope_exit_cancels_observers_and_detached_resets_scope() -> None:
    cancelled = asyncio.Event()
    ctx = Context()

    async def slow_observer(_event: Note) -> None:
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    with pytest.raises(Restart, match="primary"):
        async with ctx.scope("outer"):
            ctx.observe(Note, slow_observer)
            ctx.notify(Note("start"))
            await asyncio.sleep(0)
            raise Restart("primary")
    assert cancelled.is_set()

    seen_scopes: list[str] = []

    async def observe_scope(event: ScopeEntered | ScopeExited) -> None:
        seen_scopes.append(f"{event.kind}:{event.name}")

    ctx.observe(ScopeEntered, observe_scope)
    ctx.observe(ScopeExited, observe_scope)

    async def detached_work() -> None:
        async with ctx.scope("detached"):
            pass

    async with ctx.scope("caller"):
        task = asyncio.create_task(detached_work(), context=ctx.detached())
        await task
    await ctx.drain()
    assert "scope.enter:detached" in seen_scopes and "scope.exit:detached" in seen_scopes

    with pytest.raises(RuntimeError, match="No executor"):
        await ctx.emit(_Echo("unhandled"))
    with pytest.raises(RuntimeError, match="Drain is only valid"):
        async with ctx.scope("active"):
            await ctx.drain()
