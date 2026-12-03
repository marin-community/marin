# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Match machine requests and own their lifetimes."""

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Coroutine, Iterable, Iterator
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any

from shellbox.machine import (
    Backend,
    Machine,
    MachineFactory,
    MachineSpec,
    MachineStartupRefused,
    UnsupportedMachineSpec,
)
from shellbox.process_session import await_cleanup, finish_owned, own_cleanup
from shellbox.task import Task, TaskFactory, TaskSpec

logger = logging.getLogger(__name__)


class ShellboxContext:
    """The ordered factories and active machine leases of one deployment."""

    def __init__(self, factories: Iterable[MachineFactory] = ()):
        self._factories = tuple(factories)
        self._leases: set[_Lease[Any, Any]] = set()
        self._closing = False

    async def __aenter__(self) -> "ShellboxContext":
        return self

    async def __aexit__(
        self, _type: type[BaseException] | None, error: BaseException | None, _traceback: TracebackType | None
    ) -> None:
        try:
            cleanup = own_cleanup(self.close())
            if error is None:
                await await_cleanup(cleanup)
            else:
                await finish_owned(cleanup)
        except Exception as cleanup_error:
            if error is None:
                raise
            error.add_note(f"Shellbox context close failed: {cleanup_error}")

    def _matching_factories(self, spec: MachineSpec) -> Iterator[MachineFactory]:
        return (factory for factory in self._factories if factory.matches(spec))

    def check(self, spec: MachineSpec) -> None:
        """Check the request without starting a machine."""
        if next(self._matching_factories(spec), None) is None:
            raise UnsupportedMachineSpec(f"Could not find a suitable machine for {type(spec.source).__name__}")

    def allocate_machine(self, spec: MachineSpec) -> "MachineLease":
        """Return a lease that tries matching factories in deployment order on entry."""
        return MachineLease(self, spec)

    def allocate_task(self, spec: TaskSpec) -> "TaskLease":
        """Lease a task whose containers share a lifetime."""
        return TaskLease(self, spec)

    async def close(self, *, timeout: float | None = None) -> None:
        """Stop accepting leases and drain active machines and pending starts."""
        self._closing = True
        async with asyncio.timeout(timeout):
            failures = await asyncio.gather(
                *(lease.close() for lease in tuple(self._leases)),
                return_exceptions=True,
            )
        errors = [error for error in failures if isinstance(error, BaseException)]
        if errors:
            raise BaseExceptionGroup("Shellbox machine cleanup failed", errors)


@dataclass(eq=False)
class _Lease[Resource: (Machine, Task), Spec: (MachineSpec, TaskSpec)](ABC):
    _context: ShellboxContext
    spec: Spec
    _creation: asyncio.Task[Resource] | None = field(init=False, default=None)
    _closing: asyncio.Task[None] | None = field(init=False, default=None)

    @abstractmethod
    def _startup_timeout(self) -> float | None: ...

    @abstractmethod
    def _candidates(self) -> Iterator[tuple[Backend, Coroutine[Any, Any, Resource]]]: ...

    @property
    def cleanup_pending(self) -> bool:
        """Whether the lease has started cleanup and is still waiting for it."""
        return self._closing is not None and not self._closing.done()

    async def __aenter__(self) -> Resource:
        if self._context._closing:
            raise MachineStartupRefused("The Shellbox context is closed")
        if self._creation is not None or self._closing is not None:
            raise RuntimeError("A machine lease can only be entered once")
        self._context._leases.add(self)
        try:
            async with asyncio.timeout(self._startup_timeout()):
                return await self._start()
        except BaseException:
            if self._closing is None:
                self._context._leases.discard(self)
            raise

    async def _start(self) -> Resource:
        refusals: list[tuple[Backend, Exception]] = []
        for backend, create in self._candidates():
            self._creation = asyncio.create_task(create)
            try:
                resource = await asyncio.shield(self._creation)
            except (UnsupportedMachineSpec, MachineStartupRefused) as error:
                if self._closing is not None:
                    raise
                refusals.append((backend, error))
            except asyncio.CancelledError:
                self._begin_close()
                raise
            else:
                if self._closing is not None:
                    raise asyncio.CancelledError
                return resource
        if refusals:
            failure = MachineStartupRefused("No matching Shellbox backend could start the request")
            for backend, refusal in refusals:
                failure.add_note(f"{backend}: {refusal}")
            raise failure from refusals[-1][1]
        raise UnsupportedMachineSpec("No Shellbox backend matches the request")

    async def __aexit__(
        self, _type: type[BaseException] | None, error: BaseException | None, _traceback: TracebackType | None
    ) -> None:
        try:
            await self.close()
        except Exception as cleanup_error:
            if error is None:
                raise
            error.add_note(f"Machine close failed ({type(cleanup_error).__name__})")

    def _begin_close(self) -> asyncio.Task[None]:
        if self._closing is None:
            self._closing = own_cleanup(self._close())
        return self._closing

    async def close(self) -> None:
        """Close this lease exactly once, even if the caller stops waiting."""
        await asyncio.shield(self._begin_close())

    async def _close(self) -> None:
        if self._creation is not None:
            try:
                machine = await self._creation
            except asyncio.CancelledError:
                if not self._creation.cancelled():
                    raise
            except Exception as error:
                logger.debug("Machine startup ended without a machine (%s)", type(error).__name__)
            else:
                await machine.close()
        self._context._leases.discard(self)


class MachineLease(_Lease[Machine, MachineSpec]):
    """Own one machine from startup through cleanup."""

    @property
    def machine(self) -> Machine:
        """Return the machine yielded when this lease was entered."""
        assert self._creation is not None
        return self._creation.result()

    def _startup_timeout(self) -> float | None:
        return self.spec.startup_timeout

    def _candidates(self) -> Iterator[tuple[Backend, Coroutine[Any, Any, Machine]]]:
        for factory in self._context._matching_factories(self.spec):
            yield factory.backend, factory.create(self.spec)


class TaskLease(_Lease[Task, TaskSpec]):
    """Own all containers in a Shellbox task."""

    def _startup_timeout(self) -> float | None:
        return self.spec.primary_container.machine.startup_timeout

    def _candidates(self) -> Iterator[tuple[Backend, Coroutine[Any, Any, Task]]]:
        for factory in self._context._factories:
            if isinstance(factory, TaskFactory) and all(
                factory.matches(container.machine) for container in self.spec.containers
            ):
                yield factory.backend, factory.create_task(self.spec)
