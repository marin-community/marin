# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Harness contracts and tool telemetry events shared with stages and coordinator."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from taskforge.effects.context import Context
from taskforge.effects.events import Event
from taskforge.models import Conversation, Exit, Submission, ToolSchema
from taskforge.resources.inference import InferenceClient


@dataclass(frozen=True, slots=True)
class ToolInvoked(Event[None]):
    kind = "tool.invoked"
    call_id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class ToolReturned(Event[None]):
    kind = "tool.returned"
    call_id: str
    name: str
    content: str


class StopReason(StrEnum):
    FINISHED = "finished"
    CONTEXT_LIMIT = "context_limit"
    DEGENERATE_OUTPUT = "degenerate output"


@dataclass(frozen=True, slots=True)
class Submitted(Exit):
    submission: Submission
    session: Conversation


@dataclass(frozen=True, slots=True)
class Returned[P](Exit):
    tool: str
    payload: P
    session: Conversation


@dataclass(frozen=True, slots=True)
class Stopped(Exit):
    reason: StopReason
    session: Conversation
    detail: str = ""
    turns: int = 0

    @property
    def summary(self) -> str:
        detail = f": {self.detail}" if self.detail else ""
        return f"{self.reason.value} after {self.turns} turns{detail}"


@dataclass(frozen=True, slots=True)
class ToolResult:
    content: str


@dataclass(frozen=True, slots=True)
class SubmitRequest:
    submission: Submission


@dataclass(frozen=True, slots=True)
class ReturnRequest[P]:
    tool: str
    payload: P


@dataclass(frozen=True, slots=True)
class FinishRequest:
    reason: str


class Tool[P](Protocol):
    @property
    def schema(self) -> ToolSchema: ...

    async def __call__(
        self, ctx: Context, raw_args: str
    ) -> ToolResult | SubmitRequest | ReturnRequest[P] | FinishRequest: ...


class Harness(Protocol):
    async def run(
        self,
        ctx: Context,
        session: Conversation,
        client: InferenceClient,
        tools: Mapping[str, Tool[object]],
        *,
        spill: bool = True,
    ) -> Exit: ...
