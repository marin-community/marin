"""Convert model evidence and verifier results to the task execution records."""

from collections.abc import Sequence

from rltypes.grading import GradeResult, Outcome
from rltypes.rollouts import ModelTurn, Transition
from rolloutengine.models import Prompt
from taskcompendium.models import TaskSpec
from taskcompendium.submission import conversation_messages

from skyrl_gym.verification import RewardResult

FOLDED_GRADE_HARNESSES = frozenset({"nemotron_ultra", "openenv"})


def episode_prompt(task: TaskSpec) -> Prompt:
    """Render a direct task's source messages and advertised tools without a verifier instruction."""
    tools = [
        {"type": "function", "function": definition.model_dump(exclude_none=True)}
        for definition in (*task.final_tools, *task.interaction_tools)
    ]
    return Prompt(
        tuple(conversation_messages(task.context.events)),
        {"tools": tools} if tools else {},
    )


def graded_transition(turn: ModelTurn, grade: GradeResult, reward: RewardResult, metrics: dict) -> Transition:
    reward.validate_for(turn)
    return Transition(
        done=True,
        reward=reward.optimization_reward,
        token_rewards=reward.token_rewards,
        token_credit=reward.token_credit,
        reward_components=dict(reward.components),
        grade=grade,
        metrics=metrics,
    )


def terminal_grade(results: Sequence[GradeResult]) -> GradeResult:
    """Return the last task verdict without averaging tool or correction turns."""
    if not results:
        return GradeResult(Outcome.UNAVAILABLE, None, "The task produced no grade")
    return results[-1]


def fold_grades(results: Sequence[GradeResult]) -> GradeResult:
    """Average independent turn scores and preserve an unscored terminal result."""
    if not results:
        return GradeResult(Outcome.UNAVAILABLE, None, "The task produced no grade")
    if len(results) == 1 or results[-1].reward is None:
        return results[-1]
    scored = [result.reward for result in results if result.reward is not None]
    average = sum(scored) / len(scored)
    return GradeResult(
        Outcome.GRADED,
        average,
        passed=results[-1].passed,
        diagnostics=dict(results[-1].diagnostics),
        score_min=results[-1].score_min,
        score_max=results[-1].score_max,
    )
