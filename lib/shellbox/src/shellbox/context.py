# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Machine allocation from a deployment's ordered factories."""

from collections.abc import Awaitable, Callable, Collection, Iterator
from dataclasses import dataclass

from shellbox.machine import MachineFactory, MachineSpec, MachineStartupRefused, UnsupportedMachineSpec

type MachineRefusal = UnsupportedMachineSpec | MachineStartupRefused


@dataclass(frozen=True)
class ShellboxContext:
    """The ordered factories a deployment makes available to every request."""

    factories: Collection[MachineFactory] = ()

    def _matching(self, spec: MachineSpec, refusals: list[tuple[str, MachineRefusal]]) -> Iterator[MachineFactory]:
        for factory in self.factories:
            try:
                factory.check_requirements(spec)
            except (UnsupportedMachineSpec, MachineStartupRefused) as error:
                refusals.append((factory.backend, error))
            else:
                yield factory

    def check(self, spec: MachineSpec) -> None:
        """Check whether a factory supports the request without starting a machine."""
        refusals: list[tuple[str, MachineRefusal]] = []
        if next(self._matching(spec, refusals), None) is None:
            raise _refusal(refusals)

    async def allocate_machine[T](
        self,
        spec: MachineSpec,
        start: Callable[[MachineFactory, MachineSpec], Awaitable[T]],
    ) -> T:
        """Try matching factories in order, advancing when startup refuses the request."""
        refusals: list[tuple[str, MachineRefusal]] = []
        for factory in self._matching(spec, refusals):
            try:
                return await start(factory, spec)
            except (UnsupportedMachineSpec, MachineStartupRefused) as error:
                refusals.append((factory.backend, error))
        raise _refusal(refusals)


def _refusal(refusals: list[tuple[str, MachineRefusal]]) -> MachineRefusal:
    if len(refusals) == 1:
        return refusals[0][1]
    if not refusals:
        return UnsupportedMachineSpec("No Shellbox factories are configured")
    details = "; ".join(f"{name}: {error}" for name, error in refusals)
    if any(isinstance(error, MachineStartupRefused) for _, error in refusals):
        return MachineStartupRefused(f"No Shellbox backend could start the machine ({details})")
    return UnsupportedMachineSpec(f"No Shellbox backend supports the machine ({details})")
