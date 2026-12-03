# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Match machine requests and own their lifetimes."""

import asyncio
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from types import TracebackType

from shellbox.machine import Backend, Machine, MachineFactory, MachineSpec, MachineStartupRefused, UnsupportedMachineSpec
from shellbox.process_session import own_cleanup


class ShellboxContext:
    """The ordered factories and active machine leases of one deployment."""

    def __init__(self, factories: Iterable[MachineFactory] = ()):
        self.factories = tuple(factories)
        self._leases: set[MachineLease] = set()
        self._closing = False

    async def __aenter__(self) -> "ShellboxContext":
        return self

    async def __aexit__(
        self, _type: type[BaseException] | None, error: BaseException | None, _traceback: TracebackType | None
    ) -> None:
        try:
            await self.close()
        except Exception as cleanup_error:
            if error is None:
                raise
            error.add_note(f"Shellbox context close failed: {cleanup_error}")

    def _matching_factories(self, spec: MachineSpec) -> Iterator[MachineFactory]:
        return (factory for factory in self.factories if factory.matches(spec))

    def check(self, spec: MachineSpec) -> None:
        """Check the request without starting a machine."""
        if next(self._matching_factories(spec), None) is None:
            raise UnsupportedMachineSpec(f"Could not find a suitable machine for {type(spec.source).__name__}")

    def allocate_machine(self, spec: MachineSpec) -> "MachineLease":
        """Return a lease that tries matching factories in deployment order on entry."""
        return MachineLease(self, spec)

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
class MachineLease:
    """Own a machine from startup through close, including interrupted startup."""

    _context: ShellboxContext
    spec: MachineSpec
    _factory: MachineFactory | None = field(init=False, default=None)
    _creation: asyncio.Task[Machine] | None = field(init=False, default=None)
    _closing: asyncio.Task[None] | None = field(init=False, default=None)

    @property
    def backend(self) -> Backend:
        """The backend selected when the lease was entered."""
        assert self._factory is not None
        return self._factory.backend

    @property
    def machine(self) -> Machine:
        """The machine started when the lease was entered."""
        assert self._creation is not None
        return self._creation.result()

    @property
    def cleanup_pending(self) -> bool:
        """Whether an interrupted lease has yet to confirm cleanup."""
        return self._closing is not None and not self._closing.done()

    async def __aenter__(self) -> Machine:
        if self._context._closing:
            raise MachineStartupRefused("The Shellbox context is closed")
        if self._creation is not None or self._closing is not None:
            raise RuntimeError("A machine lease can only be entered once")
        self._context._leases.add(self)
        try:
            async with asyncio.timeout(self.spec.startup_timeout):
                return await self._start()
        except BaseException:
            if self._closing is None:
                self._context._leases.discard(self)
            raise

    async def _start(self) -> Machine:
        refusal = None
        for factory in self._context._matching_factories(self.spec):
            self._factory = factory
            self._creation = asyncio.create_task(factory.create(self.spec))
            try:
                machine = await asyncio.shield(self._creation)
            except (UnsupportedMachineSpec, MachineStartupRefused) as error:
                if self._closing is not None:
                    raise
                refusal = error
            except asyncio.CancelledError:
                self._begin_close()
                raise
            else:
                if self._closing is not None:
                    raise asyncio.CancelledError
                return machine
        if refusal is not None:
            raise MachineStartupRefused(
                f"Could not start a suitable machine for {type(self.spec.source).__name__}"
            ) from refusal
        raise UnsupportedMachineSpec(f"Could not find a suitable machine for {type(self.spec.source).__name__}")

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
            except (UnsupportedMachineSpec, MachineStartupRefused):
                pass
            except asyncio.CancelledError:
                if not self._creation.cancelled():
                    raise
            else:
                await machine.close()
        self._context._leases.discard(self)
