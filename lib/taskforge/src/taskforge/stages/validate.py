# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build validation evidence through concurrent grading, solver, and adversary effects."""

import asyncio

from rolloutengine.models import TaskRolloutSpec, TraceMode
from taskcompendium.grading_result import GradeResult, Outcome

from taskforge.config import TaskforgeConfig
from taskforge.effects.context import Context
from taskforge.effects.events import Billing, Note, Resolved
from taskforge.effects.issues import OutputBudgetExhausted
from taskforge.lowering import InvalidTaskSpec, lower, lowering_settings
from taskforge.models import Cause, Control, ControlResult, TrialResult, Validated, ValidationResult, Workpiece
from taskforge.resources.grading import GradeCandidate
from taskforge.resources.rollouts import SolverRollout
from taskforge.resources.runtime import Resources
from taskforge.stages.adversary import adversary_result
from taskforge.stages.classify import grade_cause, grader_infra_unavailable, trial_cause


async def control_result(ctx: Context, spec: TaskRolloutSpec, index: int, control: Control) -> ControlResult:
    grade = await ctx.emit(GradeCandidate(spec, control.candidate))
    cause = grade_cause(grade, spec.task)
    return ControlResult(index, grade, cause is None and control.expected.met_by(grade), cause)


async def solver_result(ctx: Context, spec: TaskRolloutSpec, trial: int, attempt: int) -> TrialResult:
    for retry in range(2):
        result = None
        try:
            result = await ctx.emit(SolverRollout(spec, trial, attempt))
        except* OutputBudgetExhausted:
            ctx.notify(Note(f"Solver {trial}: output budget exhausted on attempt {retry + 1} of 2"))
        if result is not None:
            return TrialResult(trial, result.grade, trial_cause(result, spec.task))
    return TrialResult(trial, GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, "output budget exhausted"))


async def validate(ctx: Context, workpiece: Workpiece, config: TaskforgeConfig, resources: Resources) -> Validated:
    """Lower the current submission and run controls, solver trials, and adversaries."""
    submission = workpiece.submission
    if submission is None:
        raise ValueError("Validation requires a submission")
    settings = lowering_settings(config.policy)
    try:
        spec = lower(submission.task, settings, resources.factories).model_copy(update={"trace": TraceMode.MESSAGES})
    except (ValueError, NotImplementedError) as error:
        return Validated(
            ValidationResult(
                submission.digest,
                (),
                (),
                (),
                lowering_error=str(error),
                lowering_cause=Cause.INVALID_TASK if isinstance(error, InvalidTaskSpec) else Cause.GRADER_INFRA,
            )
        )
    k = config.policy.settings.solver.k
    async with ctx.scope("validate", bills=Billing.SOLVER):
        ctx.observe(Resolved, grader_infra_unavailable)
        async with asyncio.TaskGroup() as group:
            controls = [
                group.create_task(control_result(ctx, spec, index, control))
                for index, control in enumerate(submission.controls)
            ]
            solver = [group.create_task(solver_result(ctx, spec, trial, len(workpiece.evidence))) for trial in range(k)]
            adversary = [
                group.create_task(adversary_result(ctx, workpiece, config, resources, spec, name))
                for name in config.policy.settings.adversary.roster
            ]
        return Validated(
            ValidationResult(
                submission.digest,
                tuple(trial.result() for trial in solver),
                tuple(control.result() for control in controls),
                tuple(result.result() for result in adversary),
            )
        )
