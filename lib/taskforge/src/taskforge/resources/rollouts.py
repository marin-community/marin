# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Solver attempts through RolloutEngine, with explicit restart decisions."""

from dataclasses import dataclass, replace
from functools import partial
from typing import Protocol

from rolloutengine.machines import MachineSetupError, MachineSetupTimeout
from rolloutengine.models import (
    GradedRollout,
    Model,
    ModelRequest,
    ModelTurn,
    RolloutInterrupted,
    RolloutOperation,
    TaskRolloutSpec,
)
from shellbox.machine import (
    ExecSetupFailed,
    MachineCancelled,
    MachineOutputLimitExceeded,
    MachineTerminated,
    MachineUnavailable,
)

from taskforge.effects.events import Event, Fingerprint, ReplayPolicy
from taskforge.effects.issues import (
    EnvironmentSetupFailed,
    OutputBudgetExhausted,
    Restart,
    Transient,
    describe_exception,
)
from taskforge.resources.execution import Notify, has_cause, retry_effect


@dataclass(frozen=True, slots=True)
class SolverRollout(Event[GradedRollout]):
    spec: TaskRolloutSpec
    trial: int
    attempt: int
    adversary_brief: str = ""


ADVERSARY_CLAIM = "ADVERSARY_CLAIM "
CLAIM_METADATA = "adversary_claim"


async def claim_turn(model: Model, brief: str, request: ModelRequest) -> ModelTurn:
    messages = list(request.messages)
    for index, message in enumerate(messages):
        if message.get("role") == "user" and isinstance(content := message.get("content"), str):
            messages[index] = {**message, "content": content + "\n\n" + brief}
            break
    else:
        messages.append({"role": "user", "content": brief})
    turn = await model(replace(request, messages=tuple(messages)))
    if turn.message.get("tool_calls"):
        return turn
    content = turn.message.get("content")
    if not isinstance(content, str):
        return turn
    reply, _, line = content.rstrip().rpartition("\n")
    if not line.startswith(ADVERSARY_CLAIM):
        return turn
    return replace(
        turn,
        message={**turn.message, "content": reply},
        metadata={**turn.metadata, CLAIM_METADATA: line.removeprefix(ADVERSARY_CLAIM)},
    )


class Engine(Protocol):
    async def run_task(self, spec: TaskRolloutSpec, model: Model, *, rollout_id: str | None = None) -> GradedRollout: ...


def interruption(error: RolloutInterrupted) -> Transient | Restart | EnvironmentSetupFailed:
    """Retry startup and confirmed pre-command websocket setup failures; a failing setup command is the task's."""
    causes: list[str] = []
    seen = {id(error)}
    cause = error.__cause__
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        causes.append(describe_exception(cause))
        cause = cause.__cause__
    detail = ": " + " <- ".join(causes)[:300] if causes else ""
    message = f"Rollout interrupted during {error.operation}{detail}"
    if has_cause(error, MachineSetupError) and not has_cause(error, MachineSetupTimeout):
        return EnvironmentSetupFailed(message)
    if error.operation is RolloutOperation.ADVANCE and has_cause(error, MachineOutputLimitExceeded):
        return OutputBudgetExhausted("output budget exhausted")
    if has_cause(error, MachineCancelled) or has_cause(error, MachineUnavailable):
        return Transient(message)
    if has_cause(error, MachineTerminated):
        return Restart(message)
    retryable = error.operation == RolloutOperation.START or has_cause(error, ExecSetupFailed)
    return Transient(message) if retryable else Restart(message)


@dataclass(frozen=True, slots=True)
class RolloutResource:
    engine: Engine
    model: Model
    config_digest: str
    adversary_model: Model | None = None

    def fingerprint(self) -> Fingerprint:
        return Fingerprint("rollouts", self.config_digest, ReplayPolicy.CACHE)

    async def run(self, event: SolverRollout) -> GradedRollout:
        spec, model = event.spec, self.model
        if event.adversary_brief:
            if self.adversary_model is not None:
                model = self.adversary_model
            model = partial(claim_turn, model, event.adversary_brief)
        try:
            return await self.engine.run_task(spec, model, rollout_id=f"{spec.task.id}:{event.trial}:{event.attempt}")
        except RolloutInterrupted as error:
            raise interruption(error) from error


async def run_rollout(event: SolverRollout, resource: RolloutResource, *, notify: Notify) -> GradedRollout:
    return await retry_effect(event, lambda: resource.run(event), notify)
