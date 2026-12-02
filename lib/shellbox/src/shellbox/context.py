# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Admission and startup for an ordered set of deployment machine pools."""

from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass

from shellbox.machine import (
    ExecutionRequirements,
    MachineFactory,
    MachineSpec,
    MachineStartupRefused,
    UnsupportedMachineSpec,
)

type MachineRefusal = UnsupportedMachineSpec | MachineStartupRefused


@dataclass(frozen=True)
class MachineRoute:
    """The factory and spec resolved from a deployment pool."""

    factory: MachineFactory
    spec: MachineSpec


@dataclass(frozen=True)
class MachinePool:
    """A named deployment allocation, resolved lazily so unused factories need no host setup."""

    name: str
    route: Callable[[], MachineRoute]


@dataclass(frozen=True)
class ShellboxContext:
    """Check and acquire machines using the same ordered pools."""

    pools: tuple[MachinePool, ...]

    @classmethod
    def single(cls, factory: MachineFactory, spec: MachineSpec) -> "ShellboxContext":
        """Restrict admission and startup to one factory and spec."""
        return cls((MachinePool(factory.backend, lambda: MachineRoute(factory, spec)),))

    def _admitted(
        self, requirements: ExecutionRequirements, refusals: list[tuple[str, MachineRefusal]]
    ) -> Iterator[tuple[str, MachineRoute]]:
        for pool in self.pools:
            try:
                route = pool.route()
                route.factory.check_environment(requirements, route.spec)
            except (UnsupportedMachineSpec, MachineStartupRefused) as error:
                refusals.append((pool.name, error))
                continue
            yield pool.name, route

    def check(self, requirements: ExecutionRequirements) -> None:
        """Check the configured environments without starting a machine."""
        refusals: list[tuple[str, MachineRefusal]] = []
        if next(self._admitted(requirements, refusals), None) is None:
            raise _refusal(refusals)

    async def acquire[T](
        self,
        requirements: ExecutionRequirements,
        start: Callable[[MachineFactory, MachineSpec], Awaitable[T]],
    ) -> T:
        """Try eligible pools in order. ``start`` owns preparation and acquisition only."""
        refusals: list[tuple[str, MachineRefusal]] = []
        for name, route in self._admitted(requirements, refusals):
            try:
                return await start(route.factory, route.spec)
            except (UnsupportedMachineSpec, MachineStartupRefused) as error:
                refusals.append((name, error))
        raise _refusal(refusals)


def _refusal(refusals: list[tuple[str, MachineRefusal]]) -> MachineRefusal:
    if len(refusals) == 1:
        return refusals[0][1]
    if not refusals:
        return UnsupportedMachineSpec("No Shellbox factories are configured")
    details = "; ".join(f"{name}: {error}" for name, error in refusals)
    if any(isinstance(error, MachineStartupRefused) for _, error in refusals):
        return MachineStartupRefused(f"No Shellbox pool could start the machine ({details})")
    return UnsupportedMachineSpec(f"No Shellbox pool supports the machine ({details})")
