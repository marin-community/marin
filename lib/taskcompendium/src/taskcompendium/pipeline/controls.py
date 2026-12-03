# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a source's control submissions through its configured grading boundary."""

import asyncio
import os
from collections.abc import Callable
from contextlib import AsyncExitStack
from functools import partial
from typing import Any, Protocol

from shellbox.context import ShellboxContext
from shellbox.machine import Command, MachineSpec
from shellbox.users import setup_user
from verifyit.grade import positive_candidate
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import ExactSpec, MathSpec, McqSpec, NumericSpec, StructureClosureSpec

from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    AgentMachine,
    ConversationTrace,
    EnvironmentRequirements,
    GradingAttempt,
    NoGrader,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    grader_environment,
    grades_in_process,
    grades_with_judge,
    verifyit_spec,
)
from taskcompendium.pipeline.fingerprints import callable_identity
from taskcompendium.pipeline.models import (
    CheckResult,
    CheckStatus,
    CheckSuite,
    Controls,
    ControlSubmission,
    OracleCommand,
    Reply,
    VerificationReport,
    WorkspaceFiles,
)
from taskcompendium.pipeline.verification import answer_event, control_result
from taskcompendium.runtime.environment import Sandbox, resolve_host_environment
from taskcompendium.runtime.output_capture import captured_output_files
from taskcompendium.runtime.shell import upload_resources
from taskcompendium.runtime.task_grading import grade_task, sandbox_grade

CONTROLS_REVISION = "21"
ORACLE_TIMEOUT = 600.0
ORACLE_OUTPUT_LIMIT_BYTES = 1_048_576
FILE_SUBMISSION_MESSAGE = TextMessage(role="assistant", content="The submission is in the workspace.")
"""The final message of a file submission; the grader reads the captured files."""


class GradingMachines(Protocol):
    """Fresh grading machines for a campaign's verification backends."""

    def identity(self) -> dict[str, Any]:
        """Backends, worker image and other settings that can change a control's outcome."""
        ...

    def context(self) -> ShellboxContext:
        """Open the campaign deployment for the control."""
        ...

    def machine_spec(self, environment: EnvironmentRequirements, memory_mb: int, /) -> MachineSpec:
        """Bind the control's resource budget to its environment."""
        ...


type ControlSandbox = Callable[[EnvironmentRequirements, int], Sandbox]


class OracleFailed(Exception):
    """The oracle command ran and did not produce a submission."""


def answer_reply(task: TaskSpec, answer: str) -> Reply:
    """A final assistant reply carrying ``answer`` in the task's answer format."""
    return Reply(answer_event(task, answer))


def reference_reply(task: TaskSpec) -> Reply | None:
    """The in-process grader's own reference answer as a reply, when its mode has one."""
    grader = task.grader
    if not isinstance(grader, VerifyitGrader):
        return None
    spec = verifyit_spec(grader)
    if isinstance(spec, MathSpec):
        return answer_reply(task, rf"\boxed{{{spec.expected}}}")
    if isinstance(spec, NumericSpec | McqSpec):
        return answer_reply(task, spec.expected)
    if isinstance(spec, StructureClosureSpec):
        return answer_reply(task, spec.expected[len(spec.prefix) :])
    if isinstance(spec, ExactSpec):
        candidate = positive_candidate(spec)
        return answer_reply(task, candidate) if candidate is not None else None
    return None


def controls_identity(controls: Controls) -> dict[str, Any]:
    """The control code and machine size that can change a control's outcome."""
    return {
        "revision": CONTROLS_REVISION,
        "golden": callable_identity(controls.golden) if controls.golden is not None else None,
        "negative": callable_identity(controls.negative) if controls.negative is not None else None,
        "negative_reward": callable_identity(controls.negative_reward) if controls.negative_reward is not None else None,
        "memory_mb": controls.memory_mb,
    }


def control_suite(
    controls: Controls,
    machines: GradingMachines | None,
    judge_connection: JudgeConnection | None = None,
) -> CheckSuite:
    """Check each sampled task with a declared positive or negative submission, falling back to empty."""
    return CheckSuite(
        id="controls",
        revision=CONTROLS_REVISION,
        parameters=controls_identity(controls),
        runtime_parameters={
            **(machines.identity() if machines is not None else {}),
            **({"judge_base_url": judge_connection.base_url} if judge_connection is not None else {}),
        },
        reuse_trials=judge_connection is None,
        run=partial(run_controls, controls=controls, machines=machines, judge_connection=judge_connection),
    )


def run_controls(
    task: TaskSpec,
    *,
    controls: Controls,
    machines: GradingMachines | None,
    judge_connection: JudgeConnection | None = None,
) -> VerificationReport:
    return asyncio.run(_control_checks(task, controls, machines, judge_connection))


def _empty_submission(task: TaskSpec) -> ControlSubmission:
    """The empty submission for an in-process grader, which scores it without a machine."""
    if task.answer_type in CONVERSATION_ANSWERS:
        return Reply(TextMessage(role="assistant", content=""))
    return WorkspaceFiles({})


async def _control_checks(
    task: TaskSpec,
    controls: Controls,
    machines: GradingMachines | None,
    judge_connection: JudgeConnection | None,
) -> VerificationReport:
    grader = task.grader
    if isinstance(grader, NoGrader):
        return VerificationReport(
            [
                CheckResult(
                    check="grader", status=CheckStatus.UNSUPPORTED, detail=f"A {grader.kind} grader has no controls"
                )
            ]
        )
    if isinstance(grader.placement, AgentMachine):
        return VerificationReport(
            [
                CheckResult(
                    check="grader",
                    status=CheckStatus.UNSUPPORTED,
                    detail="Controls do not run graders placed in the agent's machine",
                )
            ]
        )
    judge_task = grades_with_judge(task.grader)
    if judge_task and judge_connection is None:
        raise ValueError("Judge controls require an explicit remote connection")
    async with AsyncExitStack() as owned:
        sandbox: ControlSandbox | None = None
        if not grades_in_process(grader) and not (judge_task and isinstance(grader, VerifyitGrader)):
            if machines is None:
                raise ValueError("Sandbox controls require grading machines")
            context = await owned.enter_async_context(machines.context())

            def request(environment: EnvironmentRequirements, memory_mb: int) -> Sandbox:
                return Sandbox(context, machines.machine_spec(environment, memory_mb))

            sandbox = request
        golden = controls.golden(task) if controls.golden is not None else None
        if golden is not None:
            check = await _control(task, "golden", golden, 1.0, sandbox, controls.memory_mb, judge_connection)
        elif controls.negative is not None and (negative := controls.negative(task)) is not None:
            expected = controls.negative_reward(task) if controls.negative_reward is not None else 0.0
            check = await _control(task, "negative", negative, expected, sandbox, controls.memory_mb, judge_connection)
        elif sandbox is not None:
            grade = await _sandbox_grade(task, None, sandbox, controls.memory_mb, judge_connection)
            check = control_result(grade, "empty", 0.0)
        else:
            check = await _control(
                task, "empty", _empty_submission(task), 0.0, None, controls.memory_mb, judge_connection
            )
        return VerificationReport([check])


def _oracle_environment(task: TaskSpec) -> EnvironmentRequirements:
    """Use the agent's requirements, falling back to the grader only for an empty agent environment."""
    if task.environment_requirements != EnvironmentRequirements():
        return task.environment_requirements
    environment = grader_environment(task.grader)
    if environment is None:
        raise ValueError("An oracle requires a grader environment")
    return environment


async def _control(
    task: TaskSpec,
    name: str,
    submission: ControlSubmission,
    expected: float,
    sandbox: ControlSandbox | None,
    memory_mb: int,
    judge_connection: JudgeConnection | None,
) -> CheckResult:
    if isinstance(submission, OracleCommand):
        if sandbox is None:
            raise ValueError("An oracle command requires a sandbox grader")
        environment = _oracle_environment(task)
        try:
            request = sandbox(environment, memory_mb)
            attempt = await _oracle_attempt(task, submission, request, environment)
        except OracleFailed as error:
            return CheckResult(check=name, status=CheckStatus.FAIL, detail=str(error))
        except (RuntimeError, OSError) as error:
            return CheckResult(check=name, status=CheckStatus.INFRA_ERROR, detail=str(error))
    elif isinstance(submission, Reply):
        attempt = GradingAttempt(ConversationTrace(events=(*task.context.events, submission.event)))
    else:
        attempt = GradingAttempt(
            ConversationTrace(events=(*task.context.events, FILE_SUBMISSION_MESSAGE)), dict(submission.files)
        )
    if sandbox is None:
        grade = grade_task(task, attempt, judge_connection=judge_connection)
    else:
        grade = await _sandbox_grade(task, attempt, sandbox, memory_mb, judge_connection)
    if (
        grades_with_judge(task.grader)
        and grade.status in {Outcome.GRADED, Outcome.SUBMISSION_FAILURE}
        and "model" not in (grade.detail or {})
    ):
        return CheckResult(
            check=name,
            status=CheckStatus.FAIL,
            detail=f"Judge control was decided by a local gate without a remote verdict: {grade.detail}",
        )
    return control_result(grade, name, expected)


async def _sandbox_grade(
    task: TaskSpec,
    attempt: GradingAttempt | None,
    request: ControlSandbox,
    memory_mb: int,
    judge_connection: JudgeConnection | None,
) -> GradeResult:
    environment = grader_environment(task.grader)
    assert environment is not None
    try:
        sandbox = request(environment, memory_mb)
    except (RuntimeError, OSError) as error:
        return GradeResult(Outcome.INFRA_ERROR, None, str(error))
    return await sandbox_grade(task, attempt, sandbox, judge_connection=judge_connection)


async def _oracle_attempt(
    task: TaskSpec,
    command: OracleCommand,
    context: Sandbox,
    environment: EnvironmentRequirements,
) -> GradingAttempt:
    """Stage the worker and oracle files and execute the oracle in a fresh machine."""

    async with AsyncExitStack() as lifetime:
        async with asyncio.timeout(context.spec.startup_timeout):
            request = await asyncio.to_thread(resolve_host_environment, environment, context.spec, dict(os.environ))
            lease = context.context.allocate_machine(request)
            machine = await lifetime.enter_async_context(lease)
        workspace = request.workdir
        user = setup_user(request)
        await upload_resources(
            machine,
            (*task.resources.all, *task.resources.worker, *task.resources.oracle),
            ORACLE_TIMEOUT,
            user=user,
        )
        commands = [Command(("mkdir", "-p", workspace), timeout=ORACLE_TIMEOUT)] if workspace else []
        commands.extend(
            Command(("sh", "-c", setup), cwd=workspace or None, timeout=ORACLE_TIMEOUT, user=user)
            for setup in environment.setup_commands
        )
        commands.append(
            Command(
                (
                    "/bin/bash",
                    "-lc",
                    command.command,
                ),
                cwd=workspace or None,
                timeout=ORACLE_TIMEOUT,
                output_limit_bytes=ORACLE_OUTPUT_LIMIT_BYTES,
                user=environment.execution_user,
            )
        )
        for step in commands:
            result = await machine.run(step)
            if result.exit_code != 0:
                raise OracleFailed(
                    f"Oracle command exited {result.exit_code}: {result.stderr.decode(errors='replace')[-2000:]}"
                )
        if command.answer_file is None:
            files = await captured_output_files(
                machine, task.output_paths, timeout=ORACLE_TIMEOUT, limit_bytes=ORACLE_OUTPUT_LIMIT_BYTES
            )
            return GradingAttempt(ConversationTrace(events=(*task.context.events, FILE_SUBMISSION_MESSAGE)), files)
        # Relative answers are read from the same workspace as the oracle command.
        answer = await machine.run(
            Command(
                ("cat", command.answer_file),
                cwd=workspace or None,
                timeout=ORACLE_TIMEOUT,
                output_limit_bytes=ORACLE_OUTPUT_LIMIT_BYTES,
                user=environment.execution_user,
            )
        )
        if answer.exit_code != 0 or answer.stdout_truncated:
            raise OracleFailed(f"Oracle wrote no readable answer file {command.answer_file}")
        reply = TextMessage(role="assistant", content=answer.stdout.decode(errors="replace"))
        return GradingAttempt(ConversationTrace(events=(*task.context.events, reply)))
