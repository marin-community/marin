# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Machine allocation from a deployment's ordered factories."""

from collections.abc import Awaitable, Callable, Collection, Iterator
from dataclasses import dataclass

from shellbox.machine import MachineFactory, MachineSpec, MachineStartupRefused, UnsupportedMachineSpec


@dataclass(frozen=True)
class ShellboxContext:
    """The ordered factories available to a deployment."""

    factories: Collection[MachineFactory] = ()

    def _matching_factories(self, spec: MachineSpec) -> Iterator[MachineFactory]:
        return (factory for factory in self.factories if factory.matches(spec))

    def check(self, spec: MachineSpec) -> None:
        """Check the request without starting a machine."""
        if next(self._matching_factories(spec), None) is None:
            raise UnsupportedMachineSpec(f"Could not find a suitable machine for {type(spec.source).__name__}")

    async def allocate_machine[T](
        self,
        spec: MachineSpec,
        start: Callable[[MachineFactory, MachineSpec], Awaitable[T]],
    ) -> T:
        """Start the first matching factory that accepts the request."""
        refusal = None
        for factory in self._matching_factories(spec):
            try:
                return await start(factory, spec)
            except (UnsupportedMachineSpec, MachineStartupRefused) as error:
                refusal = error
        if refusal is not None:
            raise MachineStartupRefused(
                f"Could not start a suitable machine for {type(spec.source).__name__}"
            ) from refusal
        raise UnsupportedMachineSpec(f"Could not find a suitable machine for {type(spec.source).__name__}")
