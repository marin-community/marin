# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Solver attempts through RolloutEngine, with explicit restart decisions."""

from dataclasses import dataclass
from typing import Protocol

from rltypes.rollouts import GradedRollout, RolloutOperation
from rolloutengine.machines import MachineSetupError, MachineSetupTimeout
from rolloutengine.models import Model, RolloutInterrupted, TaskRolloutSpec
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

    def fingerprint(self) -> Fingerprint:
        return Fingerprint("rollouts", self.config_digest, ReplayPolicy.CACHE)

    async def run(self, event: SolverRollout) -> GradedRollout:
        try:
            return await self.engine.run_task(
                event.spec, self.model, rollout_id=f"{event.spec.task.id}:{event.trial}:{event.attempt}"
            )
        except RolloutInterrupted as error:
            raise interruption(error) from error


async def run_rollout(event: SolverRollout, resource: RolloutResource, *, notify: Notify) -> GradedRollout:
    return await retry_effect(event, lambda: resource.run(event), notify)
