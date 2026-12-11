"""Apply SkyRL-owned graders to completed rollout groups."""

import asyncio
from collections.abc import Callable, Mapping, Sequence

from rolloutengine.models import RolloutOperation
from taskcompendium.models import TaskSpec

from skyrl_train.rollouts.genrm_grading import grade_genrm_rollouts
from skyrl_train.rollouts.group_grader import GENRM_GROUP_GRADER, GroupGraderSpec
from skyrl_train.rollouts.task_projections import rollout_loss_eligible
from skyrl_train.rollouts.training_record import TrainingRollout, mask_rollout_error
from skyrl_train.task_error_handling import ErrorHandlingConfig, maskable_row_error

GroupGrader = Callable[
    [TaskSpec, GroupGraderSpec, Sequence[TrainingRollout], Sequence[bool], str], Sequence[TrainingRollout]
]
GROUP_GRADERS: Mapping[str, GroupGrader] = {GENRM_GROUP_GRADER: grade_genrm_rollouts}


class GroupGradingInvariantError(ValueError):
    """The grader must preserve the group shape and match every result to its input."""


async def grade_groups(
    tasks: Sequence[TaskSpec],
    specifications: Sequence[GroupGraderSpec | None],
    rollouts: Sequence[TrainingRollout],
    group_ids: Sequence[str],
    graders: Mapping[str, GroupGrader],
    phase: str,
    error_handling: ErrorHandlingConfig,
    *,
    logprobs_required: bool,
) -> list[TrainingRollout]:
    """Grade each task group in request order before training conversion.

    Graders receive native records, execution eligibility, and the training phase.
    They return one record per input, in the same order. Private task data stays
    outside model requests.
    """
    if len(specifications) != len(tasks):
        raise GroupGradingInvariantError("Group grader specifications must align with their tasks")
    if len(rollouts) != len(tasks) or len(group_ids) != len(tasks):
        raise GroupGradingInvariantError("Group grader inputs must contain one rollout and group ID per task")
    groups: dict[str, list[int]] = {}
    for index, (task, rollout, group_id) in enumerate(zip(tasks, rollouts, group_ids, strict=True)):
        if rollout.task_id != task.id:
            raise GroupGradingInvariantError("Rollout task ID does not match its request")
        groups.setdefault(group_id, []).append(index)
    result = list(rollouts)
    for indices in groups.values():
        task = tasks[indices[0]]
        if all(specifications[index] is None for index in indices):
            continue
        if any(tasks[index] != task for index in indices):
            raise GroupGradingInvariantError(f"Task group {task.id!r} contains different task definitions")
        specification = specifications[indices[0]]
        if specification is None or any(specifications[index] != specification for index in indices):
            raise GroupGradingInvariantError(f"Task group {task.id!r} contains different group graders")
        grader = graders[specification.name]
        records = [rollouts[index] for index in indices]
        eligible = [
            rollout_loss_eligible(record, error_handling, logprobs_required=logprobs_required) for record in records
        ]
        try:
            graded = await asyncio.to_thread(grader, task, specification, records, eligible, phase)
        except Exception as error:
            if not maskable_row_error(error, RolloutOperation.GRADE):
                raise
            graded = [mask_rollout_error(record, error, operation=RolloutOperation.GRADE) for record in records]
        if not isinstance(graded, Sequence) or len(graded) != len(indices):
            raise GroupGradingInvariantError("Group grader must return one rollout per input")
        for index, record in zip(indices, graded, strict=True):
            if not isinstance(record, TrainingRollout):
                raise GroupGradingInvariantError("Group grader returned a result that is not a rollout")
            if record.task_id != task.id:
                raise GroupGradingInvariantError("Group grader changed a rollout task ID")
            result[index] = record
    return result
