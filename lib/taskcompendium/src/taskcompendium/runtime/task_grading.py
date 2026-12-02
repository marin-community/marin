# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a captured attempt with whatever grader the task declares."""

import asyncio
from contextlib import AbstractContextManager, nullcontext

from shellbox.context import ShellboxContext
from shellbox.machine import MachineFactory, MachineSpec
from verifyit.modes.grade_judge import JudgeConnection

from taskcompendium.grading import grade_answer, grade_remote_judge_answer
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    AgentMachine,
    GradingAttempt,
    NoGrader,
    TaskSpec,
    VerifyitGrader,
    grades_with_judge,
)
from taskcompendium.runtime.environment import sandbox_context, validate_machine_spec
from taskcompendium.runtime.grading import grade_empty_in_sandbox, grade_in_sandbox


def grade_task(
    task: TaskSpec,
    attempt: GradingAttempt,
    *,
    machine_factory: MachineFactory | None = None,
    machine_spec: MachineSpec | None = None,
    judge_connection: JudgeConnection | None = None,
) -> GradeResult:
    """Grade with an explicit judge connection, in process, or in a fresh grading machine.

    A ``NoGrader`` task is unavailable. Judge and machine failures become infrastructure errors, as does a
    grader placed in the agent's machine, which ended with its attempt.
    """
    grader = task.grader
    if isinstance(grader, NoGrader):
        return GradeResult(Outcome.UNAVAILABLE, None, grader.reason)
    if isinstance(grader, VerifyitGrader) and grades_with_judge(grader):
        return grade_remote_judge_answer(task, attempt, judge_connection)
    if grader.placement is None:
        return grade_answer(task, attempt)
    if isinstance(grader.placement, AgentMachine):
        return GradeResult(Outcome.INFRA_ERROR, None, "Grading in the agent's machine requires the live task machine")
    if machine_factory is None or machine_spec is None:
        return GradeResult(Outcome.INFRA_ERROR, None, "Sandbox grading requires a machine factory and specification")
    validate_machine_spec(grader.placement.environment, machine_factory, machine_spec)
    machines = nullcontext(sandbox_context(task, machine_factory, machine_spec))
    return asyncio.run(sandbox_grade(task, attempt, machines, judge_connection=judge_connection))


async def sandbox_grade(
    task: TaskSpec,
    attempt: GradingAttempt | None,
    machines: AbstractContextManager[ShellboxContext],
    *,
    timeout: float | None = None,
    judge_connection: JudgeConnection | None = None,
) -> GradeResult:
    """Grade a submission or run the empty control, reporting machine failures as infrastructure errors."""
    try:
        with machines as context:
            if attempt is None:
                return await grade_empty_in_sandbox(task, context, timeout=timeout, judge_connection=judge_connection)
            return await grade_in_sandbox(task, attempt, context, timeout=timeout, judge_connection=judge_connection)
    except (RuntimeError, OSError) as error:
        return GradeResult(Outcome.INFRA_ERROR, None, str(error))
