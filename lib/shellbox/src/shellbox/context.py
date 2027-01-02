# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Match machine requests and own their lifetimes."""

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Coroutine, Iterable, Iterator
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field, replace
from functools import partial
from types import TracebackType
from typing import Any

from shellbox.machine import (
    Backend,
    Machine,
    MachineSpec,
    MachineStartupRefused,
    UnsupportedMachineSpec,
)
from shellbox.process_session import ClosableResource, await_cleanup, finish_owned, own_cleanup
from shellbox.task import MachineFactory, QueuedStartFactory, QueuedTaskStartFactory, Task, TaskSpec

logger = logging.getLogger(__name__)

# Tools that size their worker and thread pools from the host CPU count read these variables first.
# Inside container backends that count is the host's, not the machine's CPU limit.
CPU_LIMIT_ENV_VARS = (
    "OMP_THREAD_LIMIT",  # OpenMP team size and GNU `nproc`, which still honor a lower CPU affinity
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "PYTHON_CPU_COUNT",  # `os.cpu_count()` from Python 3.13
    "PYTEST_XDIST_AUTO_NUM_WORKERS",
    "DJANGO_TEST_PROCESSES",
    "GOMAXPROCS",  # Go before 1.25
)


class CleanupPending(RuntimeError):
    """An interrupted startup is still being cleaned up by Shellbox."""


class ShellboxContext:
    """The ordered factories and active machine leases of one deployment.

    A machine with a CPU limit starts with each of `CPU_LIMIT_ENV_VARS` set to the limit. The
    machine's own `env` overrides them.
    """

    def __init__(self, factories: Iterable[MachineFactory] = (), *, cleanup_timeout: float | None = None):
        self._factories = tuple(factories)
        self._leases: set[ClosableResource] = set()
        self._closing = False
        self._cleanup_timeout = cleanup_timeout

    async def __aenter__(self) -> "ShellboxContext":
        return self

    async def __aexit__(
        self, _type: type[BaseException] | None, error: BaseException | None, _traceback: TracebackType | None
    ) -> None:
        try:
            cleanup = own_cleanup(self.close(timeout=self._cleanup_timeout))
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
            raise UnsupportedMachineSpec(
                f"No Shellbox backend matches {type(spec.source).__name__} "
                f"with {spec.capabilities} and network={spec.network}"
            )

    def allocate_machine(
        self,
        spec: MachineSpec,
        *,
        cleanup_timeout: float | None = None,
        on_cleanup_error: Callable[[Exception], None] | None = None,
    ) -> AbstractAsyncContextManager[Machine]:
        """Yield a machine and close it on exit.

        The cleanup timeout bounds the wait. If supplied, the error handler
        receives close failures and notices of cleanup still pending after startup.
        """
        return _MachineLease(self, spec, cleanup_timeout, on_cleanup_error)

    async def create_machine(self, spec: MachineSpec) -> Machine:
        """Allocate a machine whose caller owns `close()` after a successful return.

        Shellbox owns cleanup if startup is interrupted. Prefer `allocate_machine`
        when the machine fits a context-managed lifetime.
        """
        lease = _MachineLease(self, spec)
        machine = await lease._enter()
        self._leases.remove(lease)
        return machine

    def allocate_task(self, spec: TaskSpec) -> AbstractAsyncContextManager[Task]:
        """Lease a task whose containers share a lifetime."""
        return _TaskLease(self, spec)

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
    _cleanup_timeout: float | None = None
    _on_cleanup_error: Callable[[Exception], None] | None = None
    _creation: asyncio.Task[Resource] | None = field(init=False, default=None)
    _closing: asyncio.Task[None] | None = field(init=False, default=None)

    @abstractmethod
    def _startup_timeout(self) -> float | None: ...

    @abstractmethod
    def _candidates(self) -> Iterator[tuple[Backend, Callable[[asyncio.Event], Coroutine[Any, Any, Resource]]]]: ...

    async def __aenter__(self) -> Resource:
        return await self._enter()

    async def _enter(self) -> Resource:
        if self._context._closing:
            raise MachineStartupRefused("The Shellbox context is closed")
        if self._creation is not None or self._closing is not None:
            raise RuntimeError("A machine lease can only be entered once")
        self._context._leases.add(self)
        try:
            return await self._start()
        except BaseException:
            if self._closing is None:
                self._context._leases.discard(self)
            elif not self._closing.done() and self._on_cleanup_error is not None:
                self._on_cleanup_error(CleanupPending("Shellbox is cleaning up an interrupted startup"))
            raise

    async def _await_startup(
        self, creation: asyncio.Task[Resource], admitted: asyncio.Event, deadline: float | None
    ) -> Resource:
        """Wait out an admission queue untimed, then bound the start's own work by the budget.

        A factory reports admission through ``admitted`` when its start leaves any
        node-level queue, so a start that waited behind other machines keeps its whole
        startup budget. A factory without a queue reports admission before it starts.
        ``deadline`` is the lease's one startup deadline, so a candidate that declines
        late spends the budget the next candidate would otherwise get in full.
        """
        if deadline is None:
            return await asyncio.shield(creation)
        waiting = asyncio.create_task(admitted.wait())
        try:
            await asyncio.wait((creation, waiting), return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiting.cancel()
        if creation.done():
            return creation.result()
        async with asyncio.timeout_at(deadline):
            return await asyncio.shield(creation)

    async def _start(self) -> Resource:
        last_refusal: Exception | None = None
        last_provider_failure: MachineStartupRefused | None = None
        timeout = self._startup_timeout()
        deadline = None if timeout is None else asyncio.get_running_loop().time() + timeout
        for backend, create in self._candidates():
            admitted = asyncio.Event()
            self._creation = asyncio.create_task(create(admitted))
            try:
                resource = await self._await_startup(self._creation, admitted, deadline)
            except (UnsupportedMachineSpec, MachineStartupRefused) as error:
                if self._closing is not None or self._context._closing:
                    raise
                logger.info("Shellbox backend %s declined startup: %s", backend, error)
                last_refusal = error
                if isinstance(error, MachineStartupRefused) and error.failure is not None:
                    last_provider_failure = error
            except asyncio.CancelledError:
                self._begin_close()
                raise
            except TimeoutError:
                # The startup budget expired while the creation still runs: own it,
                # so a machine that arrives after the failure is closed, not leaked.
                self._begin_close()
                raise
            else:
                if self._context._closing:
                    self._begin_close()
                if self._closing is not None:
                    raise asyncio.CancelledError
                return resource
        if last_provider_failure is not None:
            raise last_provider_failure
        if last_refusal is not None:
            raise MachineStartupRefused("No matching Shellbox backend could start the request") from last_refusal
        raise UnsupportedMachineSpec("No Shellbox backend matches the request")

    async def __aexit__(
        self, _type: type[BaseException] | None, error: BaseException | None, _traceback: TracebackType | None
    ) -> None:
        async def close() -> None:
            try:
                async with asyncio.timeout(self._cleanup_timeout):
                    await self.close()
            except Exception as cleanup_error:
                if self._on_cleanup_error is not None:
                    self._on_cleanup_error(cleanup_error)
                else:
                    raise

        try:
            if self._cleanup_timeout is None and self._on_cleanup_error is None:
                await self.close()
            else:
                await await_cleanup(own_cleanup(close()))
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
        try:
            if self._creation is None:
                return
            try:
                machine = await self._creation
            except asyncio.CancelledError:
                if not self._creation.cancelled():
                    raise
            except Exception as error:
                logger.debug("Machine startup ended without a machine (%s)", type(error).__name__)
            else:
                await machine.close()
        finally:
            self._context._leases.discard(self)


class _MachineLease(_Lease[Machine, MachineSpec]):
    """Own one machine from startup through cleanup."""

    def _startup_timeout(self) -> float | None:
        return self.spec.startup_timeout

    def _candidates(self) -> Iterator[tuple[Backend, Callable[[asyncio.Event], Coroutine[Any, Any, Machine]]]]:
        spec = _with_cpu_limit_env(self.spec)
        for factory in self._context._matching_factories(spec):
            yield factory.backend, partial(_create_queued, factory, spec)


class _TaskLease(_Lease[Task, TaskSpec]):
    """Own all containers in a Shellbox task."""

    def _startup_timeout(self) -> float | None:
        return self.spec.primary_container.machine.startup_timeout

    def _candidates(self) -> Iterator[tuple[Backend, Callable[[asyncio.Event], Coroutine[Any, Any, Task]]]]:
        containers = tuple(
            replace(container, machine=_with_cpu_limit_env(container.machine)) for container in self.spec.containers
        )
        spec = replace(self.spec, containers=containers)
        for factory in self._context._factories:
            if factory.matches_task(spec):
                yield factory.backend, partial(_create_task_queued, factory, spec)


async def _create_queued(factory: MachineFactory, spec: MachineSpec, admitted: asyncio.Event) -> Machine:
    """Create a machine, reporting when its start leaves any admission queue."""
    if isinstance(factory, QueuedStartFactory):
        return await factory.create_queued(spec, admitted)
    admitted.set()
    return await factory.create(spec)


async def _create_task_queued(factory: MachineFactory, spec: TaskSpec, admitted: asyncio.Event) -> Task:
    """Start a grouped task, reporting when its primary leaves any admission queue."""
    if isinstance(factory, QueuedTaskStartFactory):
        return await factory.create_task_queued(spec, admitted)
    admitted.set()
    return await factory.create_task(spec)


def _with_cpu_limit_env(spec: MachineSpec) -> MachineSpec:
    if spec.cpus is None:
        return spec
    return replace(spec, env={**dict.fromkeys(CPU_LIMIT_ENV_VARS, str(spec.cpus)), **spec.env})
