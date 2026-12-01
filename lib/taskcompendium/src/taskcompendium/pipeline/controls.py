# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a source's control submissions through its configured grading boundary."""

import asyncio
import os
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Protocol

from shellbox.machine import Command, Machine, MachineFactory, MachineSpec
from verifyit.grade import positive_candidate
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import ExactSpec, MathSpec, McqSpec, NumericSpec, StructureClosureSpec

from taskcompendium.chat import CONTROL_REPLY_STATUS
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    ConversationTrace,
    EnvironmentRequirements,
    GradingAttempt,
    NoGrader,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    grades_in_process,
    grades_with_judge,
    require_resolved_environment,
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
from taskcompendium.runtime.environment import prepare_machine_spec, setup_user, validate_machine_spec
from taskcompendium.runtime.grading import grade_empty_in_sandbox
from taskcompendium.runtime.oracle import (
    OracleAnswerError,
    oracle_answer_attempt,
    oracle_environment,
    read_oracle_answer,
    run_oracle_command,
)
from taskcompendium.runtime.shell import ShellEnvironment, upload_resources
from taskcompendium.runtime.task_grading import grade_task, sandbox_grade

CONTROLS_REVISION = "23"
ORACLE_TIMEOUT = 600.0
ORACLE_OUTPUT_LIMIT_BYTES = 1_048_576
FILE_SUBMISSION_MESSAGE = TextMessage(role="assistant", content="The submission is in the workspace.")
"""The final message of a file submission; the grader reads the captured files."""


class GradingMachines(Protocol):
    """Fresh grading machines for a campaign's verification backends."""

    def identity(self) -> dict[str, Any]:
        """Backends, worker image and other settings that can change a control's outcome."""
        ...

    def machine(self, environment: EnvironmentRequirements, memory_mb: int) -> tuple[MachineFactory, MachineSpec]:
        """A selected factory and specification for ``environment``, with network access denied."""
        ...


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
        "negative_ceiling": (
            callable_identity(controls.negative_ceiling) if controls.negative_ceiling is not None else None
        ),
        "golden_floor": callable_identity(controls.golden_floor) if controls.golden_floor is not None else None,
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
        parameters={
            **(machines.identity() if machines is not None else {}),
            **controls_identity(controls),
            **({"judge_base_url": judge_connection.base_url} if judge_connection is not None else {}),
        },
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
    require_resolved_environment(task.environment_requirements)
    grader = task.grader
    if isinstance(grader, NoGrader):
        return VerificationReport(
            [
                CheckResult(
                    check="grader", status=CheckStatus.UNSUPPORTED, detail=f"A {grader.kind} grader has no controls"
                )
            ]
        )
    judge_task = grades_with_judge(task.grader)
    if judge_task and judge_connection is None:
        raise ValueError("Judge controls require an explicit remote connection")
    sandbox = None
    if not grades_in_process(grader) and not (judge_task and isinstance(grader, VerifyitGrader)):
        environment = grader.environment
        assert environment is not None
        require_resolved_environment(environment)
        if machines is None:
            raise ValueError("Sandbox controls require grading machines")
        sandbox = _Sandbox(
            machines,
            controls.memory_mb,
            _selected_machine(machines, environment, controls.memory_mb),
        )
    golden = controls.golden(task) if controls.golden is not None else None
    if golden is not None:
        floor = controls.golden_floor(task) if controls.golden_floor is not None else None
        check = await _control(task, "golden", golden, 1.0, sandbox, judge_connection, floor=floor)
    elif controls.negative is not None and (negative := controls.negative(task)) is not None:
        expected = controls.negative_reward(task) if controls.negative_reward is not None else 0.0
        ceiling = controls.negative_ceiling(task) if controls.negative_ceiling is not None else None
        check = await _control(task, "negative", negative, expected, sandbox, judge_connection, ceiling=ceiling)
    elif sandbox is not None:
        check = await _empty_sandbox_control(task, sandbox, judge_connection)
    else:
        check = await _control(task, "empty", _empty_submission(task), 0.0, None, judge_connection)
    return VerificationReport([check])


def _selected_machine(
    machines: GradingMachines, environment: EnvironmentRequirements, memory_mb: int
) -> tuple[MachineFactory, MachineSpec]:
    """Validate a selected machine without building its environment."""
    require_resolved_environment(environment)
    factory, spec = machines.machine(environment, memory_mb)
    validate_machine_spec(environment, factory, spec)
    return factory, spec


@dataclass(frozen=True)
class _Sandbox:
    """Where a sandbox-graded task's controls run."""

    machines: GradingMachines
    memory_mb: int
    grader: tuple[MachineFactory, MachineSpec]


def _empty_arm_fail_closed(name: str, grade: GradeResult) -> bool:
    """Whether the noop arm's local grade is itself the fail-closed proof.

    The source-judge-substitution ruling (coordinator, 2026-11-30): an empty reply
    scored 0 locally, or rejected at submission, IS the empty arm's fail-closed
    proof — a judge grades nothing on an empty candidate, so the remote-verdict
    demand applies only to non-empty judged submissions. A nonzero local score on
    the empty arm is not a fail-closed zero and still refuses.
    """
    if name != "empty":
        return False
    return grade.status == Outcome.SUBMISSION_FAILURE or (grade.status == Outcome.GRADED and grade.reward == 0.0)


async def _control(
    task: TaskSpec,
    name: str,
    submission: ControlSubmission,
    expected: float,
    sandbox: _Sandbox | None,
    judge_connection: JudgeConnection | None,
    ceiling: float | None = None,
    floor: float | None = None,
) -> CheckResult:
    if isinstance(submission, OracleCommand):
        if sandbox is None:
            raise ValueError("An oracle command requires a sandbox grader")
        environment = oracle_environment(task, submission)
        factory, spec = _selected_machine(sandbox.machines, environment, sandbox.memory_mb)
        try:
            attempt = await _oracle_attempt(task, submission, factory, spec, environment)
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
    if task.completion_protocol == "tool_free_single":
        attempt = replace(attempt, reply_status=CONTROL_REPLY_STATUS)
    grade = (
        grade_task(task, attempt, judge_connection=judge_connection)
        if sandbox is None
        else await sandbox_grade(task, attempt, *sandbox.grader, judge_connection=judge_connection)
    )
    if (
        grades_with_judge(task.grader)
        and grade.status in {Outcome.GRADED, Outcome.SUBMISSION_FAILURE}
        and "model" not in (grade.detail or {})
        and not _empty_arm_fail_closed(name, grade)
    ):
        return CheckResult(
            check=name,
            status=CheckStatus.FAIL,
            detail=f"Judge control was decided by a local gate without a remote verdict: {grade.detail}",
        )
    return control_result(grade, name, expected, ceiling=ceiling, floor=floor)


async def _empty_sandbox_control(
    task: TaskSpec, sandbox: _Sandbox, judge_connection: JudgeConnection | None
) -> CheckResult:
    """Run the grader on an empty answer in a fresh grader machine; it must run cleanly.

    A zero reward or a rejected submission passes; a positive reward marks the task defective.
    """
    try:
        grade = await grade_empty_in_sandbox(task, *sandbox.grader, judge_connection=judge_connection)
    except (RuntimeError, OSError) as error:
        return CheckResult(check="empty", status=CheckStatus.INFRA_ERROR, detail=str(error))
    return control_result(grade, "empty", 0.0)


async def oracle_attempt_on_machine(
    task: TaskSpec,
    command: OracleCommand,
    machine: Machine,
    *,
    workspace: str,
    timeout: float = ORACLE_TIMEOUT,
) -> GradingAttempt:
    """Run the oracle command on a running machine and capture its submission attempt.

    The machine must already carry the task's resources (``upload_resources``) and,
    for a fresh oracle machine, its environment setup. A nonzero oracle exit or an
    unreadable answer file is an ``OracleFailed``; the caller decides how a control
    reports it.
    """
    result = await run_oracle_command(
        machine, command, cwd=workspace, timeout=timeout, output_limit_bytes=ORACLE_OUTPUT_LIMIT_BYTES
    )
    if result.exit_code != 0:
        raise OracleFailed(f"Oracle command exited {result.exit_code}: {result.stderr.decode(errors='replace')[-2000:]}")
    if command.answer_file is None:
        evidence = await ShellEnvironment(machine, task.output_paths, timeout, ORACLE_OUTPUT_LIMIT_BYTES).evidence()
        return GradingAttempt(ConversationTrace(events=(*task.context.events, FILE_SUBMISSION_MESSAGE)), evidence.files)
    try:
        answer = await read_oracle_answer(
            machine,
            command.answer_file,
            cwd=workspace,
            timeout=timeout,
            output_limit_bytes=ORACLE_OUTPUT_LIMIT_BYTES,
        )
    except OracleAnswerError as error:
        raise OracleFailed(str(error)) from error
    return oracle_answer_attempt(task, answer)


async def _oracle_attempt(
    task: TaskSpec,
    command: OracleCommand,
    factory: MachineFactory,
    spec: MachineSpec,
    environment: EnvironmentRequirements,
) -> GradingAttempt:
    """Run the oracle in a fresh machine from ``factory`` with the worker and oracle files mounted."""
    async with asyncio.timeout(spec.startup_timeout):
        prepared = await asyncio.to_thread(
            prepare_machine_spec,
            environment,
            factory,
            spec,
            dict(os.environ),
        )
        machine = await factory.create(prepared)
    workspace = prepared.workdir
    try:
        await upload_resources(
            machine,
            (*task.resources.all, *task.resources.worker, *task.resources.oracle),
            ORACLE_TIMEOUT,
            user=setup_user(factory.backend),
        )
        commands = [Command(("mkdir", "-p", workspace), timeout=ORACLE_TIMEOUT)] if workspace else []
        commands.extend(
            Command(("sh", "-c", setup), cwd=workspace, timeout=ORACLE_TIMEOUT, user=setup_user(factory.backend))
            for setup in environment.setup_commands
        )
        for step in commands:
            result = await machine.run(step)
            if result.exit_code != 0:
                raise OracleFailed(
                    f"Oracle command exited {result.exit_code}: {result.stderr.decode(errors='replace')[-2000:]}"
                )
        return await oracle_attempt_on_machine(task, command, machine, workspace=workspace)
    finally:
        await machine.close()
