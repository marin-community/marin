# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a source's control submissions through its configured grading boundary."""

import asyncio
import os
from collections.abc import Callable
from contextlib import AsyncExitStack, nullcontext
from dataclasses import replace
from functools import partial
from typing import Any

from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.machine import (
    DEFAULT_MACHINE_WORKDIR,
    Command,
    MachineCapability,
    MachineSpec,
    NetworkPolicy,
    UnsupportedMachineSpec,
)
from shellbox.requirements import machine_spec, resource_capabilities
from verifyit.grade import positive_candidate
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import ExactSpec, MathSpec, McqSpec, Mode, NumericSpec, StructureClosureSpec

from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    DEFAULT_WORKSPACE,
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
from taskcompendium.pipeline.verification import answer_event, control_result, math_answer_controls
from taskcompendium.runtime.environment import resolve_host_environment, setup_commands
from taskcompendium.runtime.output_capture import captured_output_files
from taskcompendium.runtime.task_grading import grade_task, sandbox_grade

CONTROLS_REVISION = "22"
ORACLE_TIMEOUT = 600.0
ORACLE_OUTPUT_LIMIT_BYTES = 1_048_576
CONTROL_IMAGE_CPUS = 4
FILE_SUBMISSION_MESSAGE = TextMessage(role="assistant", content="The submission is in the workspace.")
"""The final message of a file submission; the grader reads the captured files."""


def control_machine_spec(environment: EnvironmentRequirements, memory_mb: int) -> MachineSpec:
    """Apply curation's offline resource budget to the declared environment."""
    if environment.network is NetworkPolicy.ALLOW:
        raise UnsupportedMachineSpec("Curation controls run with network access denied")
    spec = machine_spec(environment, package_workspace=DEFAULT_WORKSPACE)
    simulated = MachineCapability.SHELL_SIMULATOR in spec.capabilities
    image = environment.docker_image is not None or environment.docker_build is not None
    return replace(
        spec,
        workdir=DEFAULT_MACHINE_WORKDIR if simulated and environment.working_directory is None else spec.workdir,
        cpus=CONTROL_IMAGE_CPUS if image and spec.cpus is None else spec.cpus,
        memory_mb=memory_mb if (image or simulated) and spec.memory_mb is None else spec.memory_mb,
    )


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
    if isinstance(spec, NumericSpec | McqSpec):
        return answer_reply(task, spec.expected)
    if isinstance(spec, StructureClosureSpec):
        return answer_reply(task, spec.expected[len(spec.prefix) :])
    if isinstance(spec, ExactSpec | MathSpec):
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
        "image_cpus": CONTROL_IMAGE_CPUS,
    }


def control_suite(
    controls: Controls,
    deployment: ShellboxConfig | None,
    judge_connection: JudgeConnection | None = None,
) -> CheckSuite:
    """Run the recipe control and any Verifyit math answer controls on each sampled task."""
    return CheckSuite(
        id="controls",
        revision=CONTROLS_REVISION,
        parameters=controls_identity(controls),
        runtime_parameters={
            **({"deployment": deployment.model_dump(mode="json")} if deployment is not None else {}),
            **({"judge_base_url": judge_connection.base_url} if judge_connection is not None else {}),
        },
        reuse_trials=judge_connection is None,
        run=partial(
            _control_trial,
            controls=controls,
            open_machines=None if deployment is None else deployment.context,
            judge_connection=judge_connection,
        ),
    )


def _control_trial(
    task: TaskSpec,
    *,
    controls: Controls,
    open_machines: Callable[[], ShellboxContext] | None,
    judge_connection: JudgeConnection | None,
) -> VerificationReport:
    return asyncio.run(_control_checks(task, controls, open_machines, judge_connection))


def run_controls(
    task: TaskSpec,
    *,
    controls: Controls,
    machines: ShellboxContext | None,
    judge_connection: JudgeConnection | None = None,
) -> VerificationReport:
    """Run one control trial and close the context when sandbox grading uses it."""
    return _control_trial(
        task,
        controls=controls,
        open_machines=None if machines is None else lambda: machines,
        judge_connection=judge_connection,
    )


def _empty_submission(task: TaskSpec) -> ControlSubmission:
    """The empty submission for an in-process grader, which scores it without a machine."""
    if task.answer_type in CONVERSATION_ANSWERS:
        return Reply(TextMessage(role="assistant", content=""))
    return WorkspaceFiles({})


async def _control_checks(
    task: TaskSpec,
    controls: Controls,
    open_machines: Callable[[], ShellboxContext] | None,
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
    if grades_in_process(grader) or (judge_task and isinstance(grader, VerifyitGrader)):
        machines = None
    elif open_machines is None:
        raise ValueError("Sandbox controls require grading machines")
    else:
        machines = open_machines()
    async with machines if machines is not None else nullcontext():
        return VerificationReport(await _submission_checks(task, controls, machines, judge_connection))


async def _submission_checks(
    task: TaskSpec,
    controls: Controls,
    machines: ShellboxContext | None,
    judge_connection: JudgeConnection | None,
) -> list[CheckResult]:
    submission = controls.golden(task) if controls.golden is not None else None
    if submission is not None:
        name, expected_reward = "golden", 1.0
    elif controls.negative is not None and (submission := controls.negative(task)) is not None:
        name = "negative"
        expected_reward = controls.negative_reward(task) if controls.negative_reward is not None else 0.0
    else:
        name, expected_reward = "empty", 0.0

    primary = submission if submission is not None else _empty_submission(task)
    if machines is not None and submission is None:
        grade = await _sandbox_grade(task, None, machines, controls.memory_mb, judge_connection)
        check = control_result(grade, name, expected_reward)
    else:
        check = await _control(task, name, primary, expected_reward, machines, controls.memory_mb, judge_connection)

    checks = [check]
    grader = task.grader
    if (
        not isinstance(grader, VerifyitGrader)
        or grader.mode != Mode.MATH
        or task.answer_type not in CONVERSATION_ANSWERS
    ):
        return checks

    verifier = verifyit_spec(grader)
    assert isinstance(verifier, MathSpec)
    for control in math_answer_controls(task, verifier):
        reply = answer_reply(task, control.answer)
        if reply == primary and control.expected_reward == expected_reward:
            continue
        checks.append(
            await _control(
                task, control.name, reply, control.expected_reward, machines, controls.memory_mb, judge_connection
            )
        )
    return checks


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
    machines: ShellboxContext | None,
    memory_mb: int,
    judge_connection: JudgeConnection | None,
) -> CheckResult:
    if isinstance(submission, OracleCommand):
        if machines is None:
            raise ValueError("An oracle command requires a sandbox grader")
        environment = _oracle_environment(task)
        try:
            request = control_machine_spec(environment, memory_mb)
            attempt = await _oracle_attempt(task, submission, machines, request, environment)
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
    if machines is None:
        grade = grade_task(task, attempt, judge_connection=judge_connection)
    else:
        grade = await _sandbox_grade(task, attempt, machines, memory_mb, judge_connection)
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
    machines: ShellboxContext,
    memory_mb: int,
    judge_connection: JudgeConnection | None,
) -> GradeResult:
    environment = grader_environment(task.grader)
    assert environment is not None
    request = control_machine_spec(environment, memory_mb)
    return await sandbox_grade(task, attempt, machines, request, judge_connection=judge_connection)


async def _oracle_attempt(
    task: TaskSpec,
    command: OracleCommand,
    machines: ShellboxContext,
    request: MachineSpec,
    environment: EnvironmentRequirements,
) -> GradingAttempt:
    """Stage the worker and oracle files and execute the oracle in a fresh machine."""

    resources = task.resources.all + task.resources.worker + task.resources.oracle
    request = replace(request, capabilities=request.capabilities | resource_capabilities(resources))
    machines.check(request)
    async with AsyncExitStack() as lifetime:
        async with asyncio.timeout(request.startup_timeout):
            request = await asyncio.to_thread(resolve_host_environment, environment, request, dict(os.environ))
            machine = await lifetime.enter_async_context(machines.allocate_machine(request))
        workspace = request.workdir
        async with asyncio.timeout(ORACLE_TIMEOUT):
            for resource in resources:
                await machine.upload_resource(resource)
        commands = [Command(("mkdir", "-p", workspace), timeout=ORACLE_TIMEOUT)] if workspace else []
        commands.extend(setup_commands(environment, request, timeout=ORACLE_TIMEOUT))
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
