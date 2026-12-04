"""SkyRL training signals projected from Marin's graded attempt records."""

from dataclasses import asdict, dataclass, replace

from rltypes.grading import GradeResult, Outcome, grading_failure_identity
from rltypes.rollouts import ConversationRecord, GradedRollout, Rollout
from rolloutengine.models import TaskRolloutSpec
from skyrl_gym.task_records import FOLDED_GRADE_HARNESSES, fold_grades
from taskcompendium.models import NoGrader

REASONING_VIOLATIONS_DIAGNOSTIC = "reasoning_violations"
EMPTY_CONVERSATION = ConversationRecord((), (), (), (), None)


@dataclass(frozen=True)
class TurnReasoningViolation:
    conversation: int
    turn: int
    violation: str


@dataclass(frozen=True)
class TrainingRollout:
    """One trainable conversation and its effective grade, retaining the full graded rollout."""

    task_id: str
    graded: GradedRollout
    conversation: ConversationRecord
    grade: GradeResult
    grade_from_group: bool = False
    """Whether the cohort grader supplied the effective grade."""

    @property
    def rollout(self) -> Rollout:
        return self.graded.rollout


def training_rollout(result: GradedRollout, spec: TaskRolloutSpec) -> TrainingRollout:
    """Select the last conversation for optimization and keep the full attempt for audit."""
    rollout = result.rollout
    conversation = rollout.conversations[-1] if rollout.conversations else EMPTY_CONVERSATION
    steps = conversation.steps
    grade = result.grade
    if isinstance(spec.task.grader, NoGrader) and steps:
        grades = [step.transition.grade for step in steps if step.transition.grade is not None]
        if steps[-1].transition.task_grade is not None:
            grade = steps[-1].transition.task_grade
        elif grades:
            grade = fold_grades(grades) if spec.harness in FOLDED_GRADE_HARNESSES else grades[-1]
    return TrainingRollout(task_id=spec.task.id, graded=result, conversation=conversation, grade=grade)


def reasoning_violations(rollout: TrainingRollout) -> list[TurnReasoningViolation]:
    return [
        TurnReasoningViolation(index, turn, step.turn.reasoning_violation)
        for index, conversation in enumerate(rollout.rollout.conversations)
        for turn, step in enumerate(conversation.steps)
        if step.turn.reasoning_violation is not None
    ]


def reject_malformed_reasoning(rollout: TrainingRollout) -> TrainingRollout:
    """Grade a rollout with a malformed reasoning span in any turn as a reward-0 submission failure.

    Step rewards are cleared so the zero grade is the whole reward.
    """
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
        for step in rollout.conversation.steps
    )
    return replace(rollout, grade=grade, conversation=replace(rollout.conversation, steps=steps))


def rollout_with_verifier_failure(rollout: TrainingRollout) -> TrainingRollout:
    """Retain an attempt's failure or attach the verifier's shared identity."""
    if rollout.rollout.failure is not None:
        return rollout
    failure = grading_failure_identity(rollout.grade)
    if failure is None:
        return rollout
    return replace(rollout, graded=replace(rollout.graded, rollout=replace(rollout.rollout, failure=failure)))
