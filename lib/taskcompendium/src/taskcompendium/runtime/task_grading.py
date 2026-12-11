# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a captured attempt with whatever grader the task declares."""

import asyncio

from shellbox.context import ShellboxContext
from shellbox.machine import Machine, MachineSpec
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
from taskcompendium.runtime.grading import grade_empty_in_sandbox, grade_in_sandbox


def grade_task(
    task: TaskSpec,
    attempt: GradingAttempt,
    *,
    machines: ShellboxContext | None = None,
    request: MachineSpec | None = None,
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
    if machines is None or request is None:
        return GradeResult(Outcome.INFRA_ERROR, None, "Sandbox grading requires a deployment and machine request")
    return asyncio.run(sandbox_grade(task, attempt, machines, request, judge_connection=judge_connection))


async def sandbox_grade(
    task: TaskSpec,
    attempt: GradingAttempt | None,
    machines: ShellboxContext,
    request: MachineSpec,
    *,
    task_machine: Machine | None = None,
    timeout: float | None = None,
    judge_connection: JudgeConnection | None = None,
) -> GradeResult:
    """Grade a submission or run the empty control, reporting machine failures as infrastructure errors."""
    try:
        if attempt is None:
            return await grade_empty_in_sandbox(
                task, machines, request, task_machine=task_machine, timeout=timeout, judge_connection=judge_connection
            )
        return await grade_in_sandbox(
            task,
            attempt,
            machines,
            request,
            task_machine=task_machine,
            timeout=timeout,
            judge_connection=judge_connection,
        )
    except (RuntimeError, OSError) as error:
        return GradeResult(Outcome.INFRA_ERROR, None, str(error))
