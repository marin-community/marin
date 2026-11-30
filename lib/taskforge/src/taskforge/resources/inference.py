# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recorded inference requests and their executor in front of ``ModelClient``."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, override

from taskforge.content_hash import digest
from taskforge.effects.events import Event, Fingerprint, ReplayPolicy, Retrying
from taskforge.effects.issues import ContextExceeded, Hold, Restart, Transient
from taskforge.effects.retry import Notify
from taskforge.llm.client import ModelContextExceeded, ModelUnavailable, format_retries
from taskforge.llm.policy import LLMPolicy, WireMessage
from taskforge.llm.wire import wire_message
from taskforge.models import TOOL_SCHEMA, Completion, Message, ToolSchema


@dataclass(frozen=True, slots=True)
class InferenceRequest(Event[Completion]):
    kind = "inference.request"
    messages: tuple[Message, ...]
    tools: tuple[ToolSchema, ...]
    sampling: LLMPolicy
    previous: "InferenceRequest | None" = None
    sample: int = 0
    _history: str = field(default="", init=False, repr=False, compare=False, metadata={"serialize": False})

    def __post_init__(self) -> None:
        history = self.previous._history if self.previous is not None else ""
        for message in self.messages:
            history = digest((history, message))
        object.__setattr__(self, "_history", history)

    @override
    def identity(self) -> object:
        return (self._history, self.tools, self.sampling) + ((self.sample,) if self.sample else ())

    @property
    def conversation(self) -> tuple[Message, ...]:
        turns = []
        turn: InferenceRequest | None = self
        while turn is not None:
            turns.append(turn.messages)
            turn = turn.previous
        return tuple(message for messages in reversed(turns) for message in messages)


class InferenceClient(Protocol):
    def fingerprint(self) -> Fingerprint: ...
    async def complete(self, request: InferenceRequest) -> Completion: ...


class CompletionBackend(Protocol):
    @property
    def model(self) -> str: ...
    async def complete(
        self, messages: Sequence[WireMessage], policy: LLMPolicy, request_fields: Mapping[str, object] | None = None
    ) -> Completion: ...


@dataclass(frozen=True, slots=True)
class GlmInference(InferenceClient):
    """Bridge ``InferenceRequest`` to ``ModelClient``, translating outages to ``Restart``."""

    client: CompletionBackend
    role: str

    @override
    def fingerprint(self) -> Fingerprint:
        return Fingerprint("inference", digest((self.client.model, self.role)), ReplayPolicy.CACHE)

    @override
    async def complete(self, request: InferenceRequest) -> Completion:
        tools = [{"type": "function", "function": TOOL_SCHEMA.dump_python(t, mode="json")} for t in request.tools]
        try:
            return await self.client.complete(
                tuple(wire_message(m) for m in request.conversation), request.sampling, {"tools": tools}
            )
        except ModelContextExceeded as error:
            raise ContextExceeded(str(error), retries=format_retries(error.attempts)) from error
        except ModelUnavailable as error:
            raise Restart(str(error), retries=format_retries(error.attempts)) from error


async def complete(event: InferenceRequest, client: InferenceClient, *, notify: Notify) -> Completion:
    """Execute ``event`` once; ``ModelClient`` owns retries and reports them via ``Retrying`` notes."""
    try:
        result = await client.complete(event)
    except (Transient, Restart, Hold, ContextExceeded) as error:
        for index, cause in enumerate(error.retries, 1):
            notify(Retrying(event, index, str(cause)))
        raise
    for index, cause in enumerate(result.retries, 1):
        notify(Retrying(event, index, cause))
    return result
