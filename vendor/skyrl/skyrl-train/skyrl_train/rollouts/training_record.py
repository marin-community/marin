"""SkyRL training signals projected from Marin's graded attempt records."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from traceback import format_exception
from typing import Any

from jinja2 import TemplateError
from rigging.redaction import redact_string
from rigging.task_errors import ErrorCategory, ErrorIdentity, RetryDisposition, exception_identity
from rolloutengine.models import (
    ConversationRecord,
    GradedRollout,
    ModelRequest,
    ModelTurn,
    RolloutContractError,
    RolloutOperation,
    TaskGradeSource,
    TaskRolloutSpec,
)
from skyrl_gym.task_records import FOLDED_GRADE_HARNESSES, fold_grades, step_reward
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome, grading_failure_identity
from taskcompendium.models import NoGrader
from verifyit.reasoning_markup import ReasoningViolation

from skyrl_train.inference_engines.inference_engine_client import InferenceFleetUnavailable

REASONING_VIOLATIONS_DIAGNOSTIC = "reasoning_violations"
REASONING_VIOLATION_TOKEN_METADATA_KEY = "reasoning_violation_token"
_MASKED_ROW_ERRORS = "masked_row_errors"


def maskable_row_error(error: Exception, operation: RolloutOperation) -> bool:
    """Identify task errors that should make the affected row ineligible for training."""
    if isinstance(error, (ImportError, InferenceFleetUnavailable)):
        raise error
    if isinstance(error, (RolloutContractError, TypeError, AttributeError, AssertionError)):
        return True
    if operation != RolloutOperation.MODEL:
        return False

    # The serving transport imports generated-work telemetry.
    from skyrl_train.trajectory_runners.model_clients import ModelServerError

    return not isinstance(error, (ModelServerError, TimeoutError, ConnectionError, TemplateError))


@dataclass(frozen=True)
class TurnReasoningViolation:
    conversation: int
    turn: int
    violation: ReasoningViolation


@dataclass(frozen=True)
class TrainingTransition:
    done: bool
    observations: tuple[dict[str, Any], ...] = ()
    reward: float | None = None
    token_rewards: tuple[float, ...] | None = None
    token_credit: tuple[float, ...] | None = None
    reward_components: dict[str, float] = field(default_factory=dict)
    grade: GradeResult | None = None
    task_grade: GradeResult | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainingStep:
    turn: ModelTurn
    transition: TrainingTransition
    response_end: int
    message_index: int


@dataclass(frozen=True)
class TrainingRollout:
    """One trainable conversation and its task verdict, retaining every engine conversation."""

    task_id: str
    messages: tuple[dict[str, Any], ...]
    prompt_token_ids: tuple[int, ...]
    response_token_ids: tuple[int, ...]
    loss_mask: tuple[int, ...]
    logprobs: tuple[float, ...] | None
    grade: GradeResult
    stop_reason: str
    steps: tuple[TrainingStep, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, bytes] = field(default_factory=dict)
    failure: ErrorIdentity | None = None
    conversations: tuple[ConversationRecord, ...] = ()
    rollout_id: str | None = None
    task_grade: tuple[TaskGradeSource, GradeResult] | None = None
    grade_from_group: bool = False
    """Whether the cohort grader supplied the effective grade."""
    rejected_request: ModelRequest | None = None
    force_mask: bool = False

    def without_training_response(self) -> "TrainingRollout":
        """Discard malformed training tokens while retaining the archived conversations."""
        return replace(self, steps=(), response_token_ids=(), loss_mask=(), logprobs=None)


def is_masked_row_failure(failure: ErrorIdentity | None) -> bool:
    return failure is not None and _MASKED_ROW_ERRORS in failure.diagnostics


def _row_errors(failure: ErrorIdentity | None) -> dict[str, str | None]:
    if failure is None:
        return {}
    return failure.diagnostics.get(_MASKED_ROW_ERRORS, {failure.exception_type: None})


def count_row_errors(failures: Iterable[ErrorIdentity | None]) -> dict[str, tuple[int, str | None]]:
    """Tally each error type once per row and retain its first redacted trace."""
    counts: dict[str, tuple[int, str | None]] = {}
    for failure in failures:
        for kind, trace in _row_errors(failure).items():
            count, first_trace = counts.get(kind, (0, None))
            counts[kind] = (count + 1, first_trace or trace)
    return counts


def with_masked_row_failure(rollout: TrainingRollout, failure: ErrorIdentity) -> TrainingRollout:
    grade = replace(
        rollout.grade, status=Outcome.INFRA_ERROR, reward=None, passed=None, failure=GradingFailure.EXECUTION
    )
    return replace(rollout, failure=failure, grade=grade, stop_reason="error", logprobs=None, force_mask=True)


def mask_rollout_error(rollout: TrainingRollout, error: Exception, *, operation: str) -> TrainingRollout:
    """Record an execution failure that is ineligible for loss and the baseline."""
    failure = exception_identity(error, operation=operation)
    traceback = redact_string("".join(format_exception(error)))[-4096:]
    diagnostics = {
        **failure.diagnostics,
        "error": redact_string(str(error))[-1024:],
        _MASKED_ROW_ERRORS: {**_row_errors(rollout.failure), failure.exception_type: traceback},
    }
    failure = failure.model_copy(
        update={
            "category": ErrorCategory.INFRASTRUCTURE,
            "retry_disposition": RetryDisposition.PERMANENT,
            "diagnostics": diagnostics,
        }
    )
    return with_masked_row_failure(rollout, failure)


def training_rollout(result: GradedRollout, spec: TaskRolloutSpec) -> TrainingRollout:
    """Select the last conversation for optimization and keep the full attempt for audit."""
    rollout = result.rollout
    conversation = rollout.conversations[-1] if rollout.conversations else None
    steps: tuple[TrainingStep, ...] = ()
    if conversation is not None:
        steps = tuple(
            TrainingStep(
                step.turn,
                TrainingTransition(
                    done=step.transition.done,
                    observations=step.transition.observations,
                    reward=data.reward,
                    token_rewards=data.token_rewards,
                    token_credit=data.token_credit,
                    reward_components=data.reward_components,
                    grade=data.grade,
                    task_grade=data.task_grade,
                    metrics=step.transition.metrics,
                ),
                step.response_end,
                step.message_index,
            )
            for step in conversation.steps
            for data in [step_reward(step.transition)]
        )
    grade = result.grade
    if isinstance(spec.task.grader, NoGrader) and steps:
        grades = [step.transition.grade for step in steps if step.transition.grade is not None]
        if steps[-1].transition.task_grade is not None:
            grade = steps[-1].transition.task_grade
        elif grades:
            grade = fold_grades(grades) if spec.harness in FOLDED_GRADE_HARNESSES else grades[-1]
    return TrainingRollout(
        task_id=spec.task.id,
        messages=() if conversation is None else conversation.messages,
        prompt_token_ids=() if conversation is None else conversation.prompt_token_ids,
        response_token_ids=() if conversation is None else conversation.response_token_ids,
        loss_mask=() if conversation is None else conversation.loss_mask,
        logprobs=None if conversation is None else conversation.logprobs,
        grade=grade,
        stop_reason=rollout.stop_reason,
        steps=steps,
        metrics=rollout.metrics,
        outputs=rollout.outputs,
        failure=rollout.failure,
        conversations=rollout.conversations,
        rollout_id=rollout.rollout_id,
        task_grade=None if result.grade_source is None else (result.grade_source, result.grade),
        rejected_request=rollout.rejected_request,
    )


def reasoning_violations(rollout: TrainingRollout) -> list[TurnReasoningViolation]:
    return [
        TurnReasoningViolation(index, turn, step.turn.reasoning_violation)
        for index, conversation in enumerate(rollout.conversations)
        for turn, step in enumerate(conversation.steps)
        if step.turn.reasoning_violation is not None
    ]


def reject_malformed_reasoning(rollout: TrainingRollout) -> TrainingRollout:
    """Grade a rollout with a malformed reasoning span in any turn as a reward-0 submission failure.

    Step rewards are cleared so the zero grade is the whole reward.
    """
    if rollout.force_mask:
        return rollout
    violations = reasoning_violations(rollout)
    if not violations:
        return rollout
    grade = GradeResult(
        Outcome.SUBMISSION_FAILURE,
        0.0,
        "Malformed reasoning span",
        passed=False,
        diagnostics={
            **rollout.grade.diagnostics,
            REASONING_VIOLATIONS_DIAGNOSTIC: [asdict(violation) for violation in violations],
        },
    )
    steps = tuple(
        replace(step, transition=replace(step.transition, reward=None, token_rewards=None, reward_components={}))
        for step in rollout.steps
    )
    return replace(rollout, grade=grade, steps=steps)


def rollout_with_verifier_failure(rollout: TrainingRollout) -> TrainingRollout:
    """Retain an attempt's failure or attach the verifier's shared identity."""
    if rollout.failure is not None:
        return rollout
    failure = grading_failure_identity(rollout.grade)
    return rollout if failure is None else replace(rollout, failure=failure)
