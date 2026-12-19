# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The tool provider contract a harness serves beside its own tools.

A provider supplies host tools for one action interface, and a harness advertises them beside its own
tools. ``FetchProvider`` is the built-in provider. The contract lives apart from the shell harness so a
provider module never imports the harness that composes it.
"""

from dataclasses import dataclass
from typing import Protocol

from pydantic import JsonValue
from shellbox.machine import Machine
from taskcompendium.models import FunctionDefinition, ProviderRequirement


@dataclass(frozen=True)
class ToolContext:
    """The attempt's task machine and the task requirement a provider session serves."""

    machine: Machine | None
    requirement: ProviderRequirement


@dataclass(frozen=True)
class ToolCallResult:
    """A tool observation; ``done`` ends the rollout after this call, and later calls of the turn do not run."""

    content: str
    done: bool = False


class ToolProviderSession(Protocol):
    """One attempt's provider state for one task requirement."""

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult: ...

    async def close(self) -> None: ...


class ToolProvider(Protocol):
    """Host tools for one action interface, served beside the shell tool."""

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        """The functions advertised to the model for one task requirement."""
        ...

    async def open(self, context: ToolContext) -> ToolProviderSession:
        """Start the state of one attempt, typically from ``context.requirement.initial_state``."""
        ...
