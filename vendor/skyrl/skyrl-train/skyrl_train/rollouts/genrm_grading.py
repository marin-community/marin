"""Compare native rollout records with the Nemotron GenRM judge."""

from collections.abc import Sequence
from dataclasses import replace

import requests
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_gym.envs.nemotron_ultra.genrm import grade_genrm_group, response_object
from skyrl_gym.envs.nemotron_ultra.judge import OpenAIJudge
from rltypes.grading import GradeResult, Outcome
from rltypes.rollouts import chat_messages_to_wire
from taskcompendium.models import TaskSpec
from taskcompendium.submission import conversation_messages

from skyrl_train.rollouts.group_grader import GenRMGroupGraderParameters, GroupGraderSpec


def _with_metrics(rollout: TrainingRollout, metrics: dict[str, float]) -> TrainingRollout:
    return replace(
        rollout,
        graded=replace(
            rollout.graded,
            rollout=replace(rollout.rollout, metrics={**rollout.rollout.metrics, **metrics}),
        ),
    )


def _with_grade(rollout: TrainingRollout, grade: GradeResult, metrics: dict[str, float]) -> TrainingRollout:
    # Group grades replace provisional per-turn rewards and credit.
    conversation = rollout.conversation
    has_token_rewards = grade.status == Outcome.GRADED and any(
        step.transition.reward is not None for step in conversation.steps
    )
    last_credited = next(
        (index for index in reversed(range(len(conversation.loss_mask))) if conversation.loss_mask[index]), None
    )
    steps = tuple(
        replace(
            step,
            transition=replace(
                step.transition,
                reward=(grade.reward if step.response_end == last_credited else 0.0) if has_token_rewards else None,
                token_rewards=None,
                token_credit=None,
                reward_components={},
                grade=grade,
            ),
        )
        for step in conversation.steps
    )
    return replace(
        _with_metrics(rollout, metrics),
        grade=grade,
        grade_from_group=True,
        conversation=replace(conversation, steps=steps),
    )


def grade_genrm_rollouts(
    task: TaskSpec,
    specification: GroupGraderSpec,
    rollouts: Sequence[TrainingRollout],
    eligible: Sequence[bool],
    phase: str,
) -> list[TrainingRollout]:
    """Replace provisional grades with comparisons among valid peers."""
    parameters = GenRMGroupGraderParameters.model_validate_json(specification.parameters_json)
    config = parameters.config
    result = list(rollouts)
    if phase == "eval":
        for index, rollout in enumerate(rollouts):
            metrics = {"genrm/cohort_skipped_eval": 1.0}
            result[index] = (
                _with_grade(
                    rollout,
                    GradeResult(Outcome.UNAVAILABLE, None, "GenRM evaluation needs a comparison cohort"),
                    metrics,
                )
                if rollout.grade.status == Outcome.GRADED
                else _with_metrics(rollout, metrics)
            )
        return result
    judge_config = config.get("judge")
    if judge_config is None:
        raise RuntimeError("GenRM tasks require a judge in the group-grader configuration")
    judge = OpenAIJudge(**judge_config)
    for index, (rollout, valid) in enumerate(zip(rollouts, eligible, strict=True)):
        if not valid and rollout.grade.status == Outcome.GRADED:
            result[index] = _with_grade(
                rollout, GradeResult(Outcome.UNAVAILABLE, None, "The rollout is ineligible for GenRM comparison"), {}
            )
    indices = [
        index
        for index, (rollout, valid) in enumerate(zip(rollouts, eligible, strict=True))
        if valid and rollout.grade.status == Outcome.GRADED
    ]
    if len(indices) < 2:
        for index in indices:
            result[index] = _with_grade(
                rollouts[index], GradeResult(Outcome.UNAVAILABLE, None, "Insufficient valid GenRM peers"), {}
            )
        return result
    responses = []
    for index in indices:
        rollout = rollouts[index]
        message = next(
            (message.to_wire() for message in reversed(rollout.conversation.messages) if message.role == "assistant"),
            {},
        )
        message["content"] = rollout.conversation.steps[-1].turn.text if rollout.conversation.steps else ""
        responses.append(response_object(message))
    try:
        rewards, metrics = grade_genrm_group(
            conversation_history=chat_messages_to_wire(conversation_messages(task.context.events)),
            response_objects=responses,
            principle=parameters.principle,
            judge=judge,
            config=config,
        )
    except (RuntimeError, ValueError, requests.RequestException) as error:
        grade = GradeResult(
            Outcome.INFRA_ERROR,
            None,
            "GenRM comparisons failed",
            diagnostics={"error_type": type(error).__name__, "error_message": str(error)},
        )
        for index in indices:
            result[index] = _with_grade(rollouts[index], grade, {"genrm/comparison_failure": 1.0})
        return result
    for index, reward in zip(indices, rewards, strict=True):
        result[index] = _with_grade(
            rollouts[index],
            GradeResult(
                Outcome.GRADED,
                reward,
                diagnostics={"agent": parameters.agent, "genrm_metrics": metrics},
                score_min=1.0,
                score_max=5.0,
            ),
            {f"genrm/{name}": value for name, value in metrics.items()},
        )
    return result
