# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Task-local effect execution backed by EffectCache and write-only TraceSink."""

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import Context as Ambient
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from typing import Any, Protocol, cast

from taskforge.effects.cache import (
    MISSING,
    CacheKey,
    EffectCache,
    Missing,
    NullCache,
    NullTraceSink,
    TokenUsage,
    TraceRow,
    TraceSink,
    extract_usage,
)
from taskforge.effects.events import (
    Billing,
    Event,
    Fingerprint,
    Note,
    ReplayPolicy,
    Resolved,
    Retrying,
    ScopeEntered,
    ScopeExited,
    cache_digest,
)

type Executor = Callable[..., Awaitable[object]]
type Observer[E: Event[object]] = Callable[[E], Awaitable[None]]


class Resource(Protocol):
    def fingerprint(self) -> Fingerprint: ...


@dataclass(frozen=True, slots=True)
class _Handler:
    etype: type[Event[object]]
    fn: Executor
    resource: Resource | None
    fingerprint: Callable[[Any], Fingerprint] | None = None


class _Scope:
    def __init__(self, bills: Billing | None = None) -> None:
        self.handlers: tuple[_Handler, ...] = ()
        self.observers: tuple[tuple[type[Event[object]], Observer[Event[object]]], ...] = ()
        self.observed: list[asyncio.Future[None]] = []
        self.bills = bills

    def take(self) -> list[asyncio.Future[None]]:
        runs, self.observed = self.observed, []
        return runs


async def _join(take: Callable[[], list[asyncio.Future[None]]], *, propagate: bool = True) -> None:
    errors: list[BaseException] = []
    while runs := take():
        results = await asyncio.gather(*runs, return_exceptions=True)
        errors.extend(result for result in results if isinstance(result, BaseException))
    if errors and propagate:
        raise BaseExceptionGroup("Effect observer issues", errors)


class Context:
    """Execute effects in task-local scopes with write-through caching and async observers."""

    def __init__(
        self,
        *,
        cache: EffectCache | None = None,
        trace: TraceSink | None = None,
        cacheable: Callable[[Resolved[object]], bool] = lambda _: True,
    ) -> None:
        self.cache: EffectCache = cache if cache is not None else NullCache()
        self.trace: TraceSink = trace if trace is not None else NullTraceSink()
        self._cacheable = cacheable
        self._seq = 0
        self._root = _Scope()
        self._chain: ContextVar[tuple[_Scope, ...]] = ContextVar("forge_scopes", default=(self._root,))

    def handle[E: Event[object], T](
        self,
        etype: type[E],
        fn: Callable[..., Awaitable[T]],
        resource: Resource | None = None,
        *,
        fingerprint: Callable[[E], Fingerprint] | None = None,
    ) -> None:
        """Register an executor for ``etype`` in the current scope; innermost scope wins."""
        self._chain.get()[-1].handlers += (_Handler(etype, fn, resource, fingerprint),)

    def observe[E: Event[object]](self, etype: type[E], fn: Observer[E]) -> None:
        self._chain.get()[-1].observers += ((etype, cast(Observer[Event[object]], fn)),)

    def detached(self) -> Ambient:
        ambient = copy_context()
        ambient.run(self._chain.set, (self._root,))
        return ambient

    def _fire(self, event: Event[object], chain: tuple[_Scope, ...]) -> None:
        for scope in chain:
            for etype, observer in scope.observers:
                if isinstance(event, etype):
                    chain[-1].observed.append(asyncio.ensure_future(observer(event)))

    def _record(self, kind: str, **fields: Any) -> None:
        self._seq += 1
        self.trace.record(TraceRow(self._seq, time.time(), kind, **fields))

    def notify(self, event: Event[None]) -> None:
        """Record a diagnostic trace row and start matching observers without awaiting."""
        detail = event.msg if isinstance(event, Note) else event.cause if isinstance(event, Retrying) else None
        self._record(event.kind, detail=detail)
        self._fire(event, self._chain.get())

    def _resolve(self, event: Event[object]) -> tuple[_Handler | None, tuple[Resource, ...], tuple[Fingerprint, ...]]:
        chain = self._chain.get()
        handler = next((h for s in reversed(chain) for h in reversed(s.handlers) if isinstance(event, h.etype)), None)
        if handler is None:
            return None, (), ()
        uses = () if handler.resource is None else (handler.resource,)
        fps = (handler.fingerprint(event),) if handler.fingerprint is not None else tuple(r.fingerprint() for r in uses)
        return handler, uses, fps

    def cache_key(self, event: Event[object]) -> CacheKey:
        return CacheKey(event.kind, cache_digest(event, self._resolve(event)[2]))

    async def cached_value[T](self, event: Event[T]) -> T | None:
        value = await self.cache.get(self.cache_key(event), event.result_type)
        return None if isinstance(value, Missing) else value

    async def invalidate(self, event: Event[object]) -> None:
        await self.cache.delete(self.cache_key(event))

    async def emit[T](self, event: Event[T]) -> T:
        """Execute or replay ``event`` via its innermost handler, caching and tracing its resolution."""
        chain = self._chain.get()
        handler, uses, fps = self._resolve(event)
        if handler is None:
            if event.result_type is not type(None):
                raise RuntimeError(f"No executor for {type(event).__qualname__}")
            self.notify(cast(Event[None], event))
            return cast(T, None)

        is_cached = all(fp.replay is ReplayPolicy.CACHE for fp in fps)
        key = CacheKey(event.kind, cache_digest(event, fps))
        started = time.monotonic()
        cached: T | Missing = await self.cache.get(key, event.result_type) if is_cached else MISSING
        replayed = not isinstance(cached, Missing)
        result = cast(T, cached if replayed else await handler.fn(event, *uses))
        resolved = Resolved(event, fps, result, replayed)
        if is_cached and not replayed and self._cacheable(resolved):
            await self.cache.put(key, result, event.result_type)
        billed = None if (replayed or not is_cached) else next((s.bills for s in reversed(chain) if s.bills), None)
        usage = TokenUsage() if replayed else extract_usage(result)
        self._record(
            event.kind,
            billed=billed,
            replayed=replayed,
            duration=max(0.0, time.monotonic() - started),
            prompt_tokens=usage.prompt,
            cached_tokens=usage.cached,
            completion_tokens=usage.completion,
        )
        self._fire(resolved, chain)
        return result

    async def check(self) -> None:
        await _join(self._chain.get()[-1].take)

    @asynccontextmanager
    async def scope(self, name: str, *, bills: Billing | None = None) -> AsyncIterator[None]:
        owner = _Scope(bills)
        chain = (*self._chain.get(), owner)
        token = self._chain.set(chain)
        started = time.monotonic()
        self._record("scope.enter", name=name)
        self._fire(ScopeEntered(name), chain)
        failed = True
        try:
            yield
            await _join(owner.take)
            failed = False
        finally:
            try:
                if failed:
                    for run in owner.observed:
                        run.cancel()
                self._record("scope.exit", duration=max(0.0, time.monotonic() - started), name=name, failed=failed)
                self._fire(ScopeExited(name, failed), chain)
                await _join(owner.take, propagate=not failed)
            finally:
                self._chain.reset(token)

    async def drain(self) -> None:
        if self._chain.get() != (self._root,):
            raise RuntimeError("Drain is only valid outside active scopes")
        await _join(self._root.take)
