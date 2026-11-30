# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Split solver generation and grading effects with typed slot outcomes."""

from dataclasses import asdict, dataclass, field, replace
from typing import Annotated, Literal, Protocol

from pydantic import Field
from rolloutengine.models import (
    LENGTH_STOP_REASON,
    GenerationLimitReached,
    GradedRollout,
    GradedRolloutInterrupted,
    Model,
    ModelRequest,
    ModelTurn,
    Rollout,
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
from taskcompendium.grading_result import GradeResult
from taskcompendium.models import DecisionModelGrader, NoGrader

from taskforge.effects.events import Event, Fingerprint, ReplayPolicy, event_digest
from taskforge.effects.issues import (
    DecisionModelUnavailable,
    Hold,
    OutputBudgetExhausted,
    RequestRejected,
    Restart,
    Transient,
    describe_exception,
)
from taskforge.effects.retry import Notify, retry_effect
from taskforge.llm.client import GenerationTimedOut, ModelRequestRejected
from taskforge.models import Cause

_LIMIT_STOP_REASONS = frozenset({LENGTH_STOP_REASON, "context"})
SLOT_LOCAL_HOLDS: tuple[type[Hold], ...] = (RequestRejected,)
"""Holds scoped to one solver slot; recorded as ``HeldSlot`` so siblings finish cleanly."""


@dataclass(frozen=True, slots=True)
class GeneratedRollout:
    """Cached result of one solver generation slot, before final outcome classification."""

    rollout: Rollout
    grade: GradeResult | None = None
    timed_out: bool = False
    held_reason: str | None = None
    diagnostics: dict[str, object] = field(default_factory=dict)

    def usage_rollout(self) -> Rollout:
        """Expose the generated rollout for trace token billing (grade outcomes do not bill)."""
        return self.rollout


@dataclass(frozen=True, slots=True)
class GradedTrial:
    """A solver rollout that reached grading with a concrete ``GradeResult``."""

    rollout: Rollout
    grade: GradeResult
    kind: Literal["graded"] = "graded"


@dataclass(frozen=True, slots=True)
class LimitedTrial:
    """A solver rollout settled as unsolved after hitting a generation or time limit."""

    rollout: Rollout
    limit: Literal[Cause.GENERATION_LIMIT, Cause.TIME_LIMIT]
    grade: GradeResult | None = None
    kind: Literal["limited"] = "limited"


@dataclass(frozen=True, slots=True)
class HeldSlot:
    """A solver slot stopped by a slot-local hold (e.g. ``RequestRejected``)."""

    rollout: Rollout
    reason: str
    kind: Literal["held"] = "held"


type SlotOutcome = Annotated[GradedTrial | LimitedTrial | HeldSlot, Field(discriminator="kind")]


@dataclass(frozen=True, slots=True)
class GenerateRollout(Event[GeneratedRollout]):
    """Run and cache one solver rollout generation slot."""

    kind = "rollout.generate"
    spec: TaskRolloutSpec
    trial: int
    attempt: int


@dataclass(frozen=True, slots=True)
class GradeRollout(Event[SlotOutcome]):
    """Grade and classify a cached ``GenerateRollout`` identified by ``rollout_key`` and ``generated_digest``."""

    kind = "rollout.grade"
    spec: TaskRolloutSpec
    trial: int
    attempt: int
    rollout_key: str
    generated_digest: str
    generated: GeneratedRollout | None = field(default=None, compare=False, repr=False, metadata={"serialize": False})


class Engine(Protocol):
    async def run_task(self, spec: TaskRolloutSpec, model: Model, *, run_id: str | None = None) -> GradedRollout: ...


class RolloutGrader(Protocol):
    """Optional standalone grader for cached rollouts whose inline grade was deferred (e.g. Clef)."""

    async def __call__(self, spec: TaskRolloutSpec, rollout: Rollout, /) -> GradeResult: ...


def interruption(error: RolloutInterrupted) -> Transient | Restart | Hold:
    """Classify a ``RolloutInterrupted`` cause chain into ``Transient``, ``Restart``, or ``Hold``."""
    chain: list[BaseException] = [error]
    while (cause := chain[-1].__cause__) is not None and all(cause is not seen for seen in chain):
        chain.append(cause)
    detail = ": " + " <- ".join(map(describe_exception, chain[1:]))[:300] if chain[1:] else ""
    message = f"Rollout interrupted during {error.operation}{detail}"

    def _caused(*kinds: type[BaseException]) -> bool:
        return any(isinstance(cause, kinds) for cause in chain)

    if outage := next((cause for cause in chain if isinstance(cause, DecisionModelUnavailable)), None):
        return DecisionModelUnavailable(str(outage))
    if rejected := next((cause for cause in chain if isinstance(cause, ModelRequestRejected)), None):
        return RequestRejected(str(rejected))
    if error.operation is RolloutOperation.ADVANCE and _caused(MachineOutputLimitExceeded):
        return OutputBudgetExhausted("output budget exhausted")
    if _caused(MachineCancelled, MachineUnavailable):
        return Transient(message)
    if _caused(MachineTerminated):
        return Restart(message)
    retryable = error.operation == RolloutOperation.START or _caused(ExecSetupFailed)
    return Transient(message) if retryable else Restart(message)


@dataclass(frozen=True, slots=True)
class RolloutResource:
    """Executes ``GenerateRollout`` and ``GradeRollout`` against a ``RolloutEngine``."""

    engine: Engine
    model: Model
    config_digest: str
    grader: RolloutGrader | None = None
    retained: dict[str, Rollout] = field(default_factory=dict, compare=False, repr=False)

    def fingerprint(self) -> Fingerprint:
        return Fingerprint("rollouts", self.config_digest, ReplayPolicy.CACHE)

    async def generate(self, event: GenerateRollout) -> GeneratedRollout:
        """Run one solver generation slot, preserving settled limits, slot holds, and deferred grades."""
        run_id = f"{event.spec.task.id}:{event.trial}:{event.attempt}"
        timed_out = False

        async def _model(request: ModelRequest) -> ModelTurn:
            nonlocal timed_out
            try:
                return await self.model(request)
            except GenerationLimitReached as limit:
                timed_out = isinstance(limit.__cause__, GenerationTimedOut)
                raise

        deferred_dm = isinstance(event.spec.task.grader, DecisionModelGrader) and self.grader is not None
        run_spec = (
            event.spec.model_copy(
                update={
                    "task": event.spec.task.model_copy(update={"grader": NoGrader(reason="deferred decision model")}),
                    "decision_model": None,
                }
            )
            if deferred_dm
            else event.spec
        )
        try:
            result = await self.engine.run_task(run_spec, _model, run_id=run_id)
        except RolloutInterrupted as error:
            issue = interruption(error)
            is_limit = timed_out or error.rollout.stop_reason in _LIMIT_STOP_REASONS
            if (
                isinstance(error, GradedRolloutInterrupted)
                and error.operation in (RolloutOperation.GRADE, RolloutOperation.ATTEMPT)
                and is_limit
                and not isinstance(issue, DecisionModelUnavailable)
            ):
                extra = {"interrupted": asdict(error.rollout.failure)} if error.rollout.failure else {}
                grade = replace(error.grade, diagnostics={**error.grade.diagnostics, **extra})
                return GeneratedRollout(replace(error.rollout, failure=None), grade=grade, timed_out=timed_out)
            if isinstance(issue, SLOT_LOCAL_HOLDS):
                return GeneratedRollout(
                    error.rollout, grade=None, timed_out=timed_out, held_reason=describe_exception(issue)
                )
            raise issue from error
        return GeneratedRollout(
            result.rollout,
            grade=None if deferred_dm else result.grade,
            timed_out=timed_out,
            diagnostics=dict(result.grade.diagnostics) if deferred_dm and result.grade.diagnostics else {},
        )

    async def grade(self, event: GradeRollout) -> SlotOutcome:
        """Classify a generated rollout into a typed ``SlotOutcome``, grading separately if deferred."""
        generated = event.generated
        if generated is None:
            raise RuntimeError(f"GradeRollout {event.rollout_key} requires a GeneratedRollout payload")
        if generated.held_reason is not None:
            return HeldSlot(generated.rollout, generated.held_reason)
        if generated.timed_out or generated.rollout.stop_reason in _LIMIT_STOP_REASONS:
            limit: Literal[Cause.GENERATION_LIMIT, Cause.TIME_LIMIT] = (
                Cause.TIME_LIMIT if generated.timed_out else Cause.GENERATION_LIMIT
            )
            return LimitedTrial(generated.rollout, limit, generated.grade)
        if generated.grade is not None:
            return GradedTrial(generated.rollout, generated.grade)
        if self.grader is None:
            raise DecisionModelUnavailable("Generated rollout has no grade and no standalone grader is configured")
        resolved = await self.grader(event.spec, generated.rollout)
        if generated.diagnostics:
            resolved = replace(resolved, diagnostics={**generated.diagnostics, **resolved.diagnostics})
        return GradedTrial(generated.rollout, resolved)


async def run_generate(event: GenerateRollout, resource: RolloutResource, *, notify: Notify) -> GeneratedRollout:
    generated = await retry_effect(event, lambda: resource.generate(event), notify)
    resource.retained[event_digest(event)] = generated.rollout
    return generated


async def run_grade(event: GradeRollout, resource: RolloutResource, *, notify: Notify) -> SlotOutcome:
    return await retry_effect(event, lambda: resource.grade(event), notify)
