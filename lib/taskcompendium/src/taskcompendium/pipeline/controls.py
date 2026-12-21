# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a source's control submissions through its configured grading boundary."""

import asyncio
import os
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from rigging.task_errors import setup_exit_is_task_failure
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.machine import (
    DEFAULT_MACHINE_WORKDIR,
    Command,
    ExitReason,
    Machine,
    MachineCapability,
    MachineSpec,
    NetworkPolicy,
    UnsupportedMachineSpec,
    finish_setup,
)
from shellbox.requirements import machine_spec, resource_capabilities
from verifyit.grade import positive_candidate
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import ExactSpec, MathSpec, McqSpec, NumericSpec, StructureClosureSpec

from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    DEFAULT_WORKSPACE,
    ConversationTrace,
    EnvironmentRequirements,
    GradingAttempt,
    NoGrader,
    TaskResource,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    grader_environment,
    grades_in_agent_machine,
    grades_in_process,
    grades_with_judge,
    verifyit_spec,
)
from taskcompendium.pipeline.fingerprints import callable_identity
from taskcompendium.pipeline.models import (
    AuthoredControlPair,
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
from taskcompendium.runtime.environment import resolve_host_environment, setup_commands
from taskcompendium.runtime.grading import (
    grade_empty_in_agent_machine,
    grade_in_agent_machine,
    grader_requires_task_machine,
    required_verifier_capabilities,
)
from taskcompendium.runtime.output_capture import captured_output_files
from taskcompendium.runtime.task_grading import grade_task, sandbox_grade

CONTROLS_REVISION = "23"
ORACLE_TIMEOUT = 600.0
ORACLE_OUTPUT_LIMIT_BYTES = 1_048_576
CONTROL_STDERR_TAIL_CHARS = 2000
CONTROL_IMAGE_CPUS = 4
FILE_SUBMISSION_MESSAGE = TextMessage(role="assistant", content="The submission is in the workspace.")
"""The final message of a file submission; the grader reads the captured files."""


def control_machine_spec(environment: EnvironmentRequirements, controls: Controls) -> MachineSpec:
    """Apply curation's offline resource budget to the declared environment.

    A task whose network is only for setup runs its setup online and its oracle and grader offline.
    """
    if environment.network is NetworkPolicy.ALLOW and not environment.offline_after_setup:
        raise UnsupportedMachineSpec("Curation controls run with network access denied")
    spec = machine_spec(environment, package_workspace=DEFAULT_WORKSPACE)
    simulated = MachineCapability.SHELL_SIMULATOR in spec.capabilities
    image = environment.docker_image is not None or environment.docker_build is not None
    return replace(
        spec,
        workdir=DEFAULT_MACHINE_WORKDIR if simulated and environment.working_directory is None else spec.workdir,
        cpus=CONTROL_IMAGE_CPUS if image and spec.cpus is None else spec.cpus,
        memory_mb=controls.memory_mb if (image or simulated) and spec.memory_mb is None else spec.memory_mb,
        storage_mb=controls.storage_mb if image and spec.storage_mb is None else spec.storage_mb,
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
        **({"authored": callable_identity(controls.authored)} if controls.authored is not None else {}),
        "memory_mb": controls.memory_mb,
        "image_cpus": CONTROL_IMAGE_CPUS,
        # Preserve cached control results for sources that leave disk sizing to the backend.
        **({"storage_mb": controls.storage_mb} if controls.storage_mb is not None else {}),
    }


def control_suite(
    controls: Controls,
    deployment: ShellboxConfig | None,
    judge_connection: JudgeConnection | None = None,
) -> CheckSuite:
    """Check each sampled task with authored controls or the recipe's fallback."""
    run = partial(
        _control_trial,
        controls=controls,
        open_machines=None if deployment is None else deployment.context,
        judge_connection=judge_connection,
    )
    return CheckSuite(
        id="controls",
        revision=CONTROLS_REVISION,
        parameters=controls_identity(controls),
        runtime_parameters={
            **({"deployment": deployment.model_dump(mode="json")} if deployment is not None else {}),
            **({"judge_base_url": judge_connection.base_url} if judge_connection is not None else {}),
        },
        reuse_trials=judge_connection is None and controls.authored is None,
        run=run,
        run_row=run if controls.authored is not None else None,
    )


def _control_trial(
    task: TaskSpec,
    source_data: Mapping[str, Any] | None = None,
    *,
    controls: Controls,
    open_machines: Callable[[], ShellboxContext] | None,
    judge_connection: JudgeConnection | None,
) -> VerificationReport:
    authored = (
        controls.authored(task, source_data) if controls.authored is not None and source_data is not None else None
    )
    return asyncio.run(_control_checks(task, controls, open_machines, judge_connection, authored))


def run_controls(
    task: TaskSpec,
    *,
    controls: Controls,
    machines: ShellboxContext | None,
    judge_connection: JudgeConnection | None = None,
    source_data: Mapping[str, Any] | None = None,
) -> VerificationReport:
    """Run one control trial and close the context when sandbox grading uses it."""
    return _control_trial(
        task,
        source_data,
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
    authored: AuthoredControlPair | None,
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
    machines = _control_machines(task, open_machines, judge_connection)
    async with machines if machines is not None else nullcontext():
        if authored is not None:
            return VerificationReport(
                [
                    await _control(task, "golden", authored.golden, 1.0, machines, controls, judge_connection),
                    await _control(
                        task,
                        "negative",
                        authored.negative,
                        0.0,
                        machines,
                        controls,
                        judge_connection,
                        require_rejection=authored.negative_requires_rejection,
                    ),
                ]
            )
        golden = controls.golden(task) if controls.golden is not None else None
        if golden is not None:
            check = await _control(task, "golden", golden, 1.0, machines, controls, judge_connection)
        elif controls.negative is not None and (negative := controls.negative(task)) is not None:
            expected = controls.negative_reward(task) if controls.negative_reward is not None else 0.0
            check = await _control(task, "negative", negative, expected, machines, controls, judge_connection)
        elif machines is not None:
            try:
                grade = await _grade_in_sandbox_control(task, None, machines, controls, judge_connection)
            except _TaskSetupFailed as error:
                check = CheckResult(check="empty", status=CheckStatus.FAIL, detail=str(error))
            else:
                check = control_result(grade, "empty", 0.0)
        else:
            check = await _control(task, "empty", _empty_submission(task), 0.0, None, controls, judge_connection)
        return VerificationReport([check])


def _control_machines(
    task: TaskSpec,
    open_machines: Callable[[], ShellboxContext] | None,
    judge_connection: JudgeConnection | None,
) -> ShellboxContext | None:
    judge_task = grades_with_judge(task.grader)
    if judge_task and judge_connection is None:
        raise ValueError("Judge controls require an explicit remote connection")
    if grades_in_process(task.grader) or (judge_task and isinstance(task.grader, VerifyitGrader)):
        return None
    if open_machines is None:
        raise ValueError("Sandbox controls require grading machines")
    return open_machines()


def replay_control_reply(
    task: TaskSpec,
    reply: Reply,
    *,
    controls: Controls,
    open_machines: Callable[[], ShellboxContext] | None = None,
) -> GradeResult:
    """Replay one exact recorded reply for selection, with no model endpoint."""
    if isinstance(task.grader, NoGrader) or grades_with_judge(task.grader):
        raise UnsupportedMachineSpec("Authored reply replay requires a deterministic grader")
    return asyncio.run(_replay_control_reply(task, reply, open_machines, controls))


async def _replay_control_reply(
    task: TaskSpec, reply: Reply, open_machines: Callable[[], ShellboxContext] | None, controls: Controls
) -> GradeResult:
    machines = _control_machines(task, open_machines, None)
    async with machines if machines is not None else nullcontext():
        return await _grade_static_submission(task, reply, machines, controls, None)


class _TaskSetupFailed(Exception):
    """A task machine setup step exited with a task-failure exit code."""


@dataclass(frozen=True)
class _TaskMachine:
    machine: Machine
    environment: EnvironmentRequirements
    request: MachineSpec


def _task_machine_environment(task: TaskSpec) -> EnvironmentRequirements:
    """Use the agent's requirements, falling back to the grader only for an empty agent environment."""
    if task.environment_requirements != EnvironmentRequirements():
        return task.environment_requirements
    environment = grader_environment(task.grader)
    if environment is None:
        raise ValueError("A task machine requires an agent or grader environment")
    return environment


async def _grade_with_task_machine(
    task: TaskSpec,
    attempt: GradingAttempt | None,
    machines: ShellboxContext,
    controls: Controls,
    judge_connection: JudgeConnection | None,
    task_machine: Machine,
) -> GradeResult:
    if grades_in_agent_machine(task.grader):
        if attempt is None:
            return await grade_empty_in_agent_machine(task, task_machine, judge_connection=judge_connection)
        return await grade_in_agent_machine(task, attempt, task_machine, judge_connection=judge_connection)
    return await _sandbox_grade(task, attempt, machines, controls, judge_connection, task_machine=task_machine)


async def _grade_in_sandbox_control(
    task: TaskSpec,
    attempt: GradingAttempt | None,
    machines: ShellboxContext,
    controls: Controls,
    judge_connection: JudgeConnection | None,
    *,
    workspace_files: Mapping[str, bytes] | None = None,
) -> GradeResult:
    if not grades_in_agent_machine(task.grader) and not grader_requires_task_machine(task):
        return await _sandbox_grade(task, attempt, machines, controls, judge_connection)
    resources = task.resources.all + task.resources.worker
    try:
        async with _open_task_machine(task, machines, controls, resources=resources) as task_machine:
            if workspace_files:
                await _upload_workspace_files(task_machine.machine, workspace_files)
            return await _grade_with_task_machine(
                task, attempt, machines, controls, judge_connection, task_machine.machine
            )
    except (RuntimeError, OSError) as error:
        return GradeResult(Outcome.INFRA_ERROR, None, str(error))


async def _grade_oracle_control(
    task: TaskSpec,
    command: OracleCommand,
    machines: ShellboxContext,
    controls: Controls,
    judge_connection: JudgeConnection | None,
) -> GradeResult:
    resources = task.resources.all + task.resources.worker + task.resources.oracle
    async with _open_task_machine(task, machines, controls, resources=resources) as task_machine:
        attempt = await _run_oracle_on_machine(task, command, task_machine)
        if grades_in_agent_machine(task.grader) or grader_requires_task_machine(task):
            return await _grade_with_task_machine(
                task, attempt, machines, controls, judge_connection, task_machine.machine
            )
    return await _sandbox_grade(task, attempt, machines, controls, judge_connection)


def _static_attempt(task: TaskSpec, submission: Reply | WorkspaceFiles) -> GradingAttempt:
    if isinstance(submission, Reply):
        return GradingAttempt(ConversationTrace(events=(*task.context.events, submission.event)))
    return GradingAttempt(
        ConversationTrace(events=(*task.context.events, FILE_SUBMISSION_MESSAGE)), dict(submission.files)
    )


async def _grade_static_submission(
    task: TaskSpec,
    submission: Reply | WorkspaceFiles,
    machines: ShellboxContext | None,
    controls: Controls,
    judge_connection: JudgeConnection | None,
) -> GradeResult:
    attempt = _static_attempt(task, submission)
    if machines is None:
        return grade_task(task, attempt, judge_connection=judge_connection)
    workspace_files = submission.files if isinstance(submission, WorkspaceFiles) else None
    try:
        return await _grade_in_sandbox_control(
            task, attempt, machines, controls, judge_connection, workspace_files=workspace_files
        )
    except _TaskSetupFailed as error:
        return GradeResult(Outcome.INVALID_TASK, None, str(error))


async def _control(
    task: TaskSpec,
    name: str,
    submission: ControlSubmission,
    expected: float,
    machines: ShellboxContext | None,
    controls: Controls,
    judge_connection: JudgeConnection | None,
    *,
    require_rejection: bool = False,
) -> CheckResult:
    if isinstance(submission, OracleCommand):
        if machines is None:
            raise ValueError("An oracle command requires a sandbox grader")
        try:
            grade = await _grade_oracle_control(task, submission, machines, controls, judge_connection)
        except (OracleFailed, _TaskSetupFailed) as error:
            return CheckResult(check=name, status=CheckStatus.FAIL, detail=str(error))
        except (RuntimeError, OSError) as error:
            return CheckResult(check=name, status=CheckStatus.INFRA_ERROR, detail=str(error))
    else:
        grade = await _grade_static_submission(task, submission, machines, controls, judge_connection)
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
    result = control_result(grade, name, expected)
    if require_rejection and grade.status == Outcome.GRADED and result.status == CheckStatus.PASS:
        return CheckResult(check=name, status=CheckStatus.FAIL, detail="Expected the submission to be rejected")
    return result


async def _sandbox_grade(
    task: TaskSpec,
    attempt: GradingAttempt | None,
    machines: ShellboxContext,
    controls: Controls,
    judge_connection: JudgeConnection | None,
    *,
    task_machine: Machine | None = None,
) -> GradeResult:
    environment = grader_environment(task.grader)
    assert environment is not None
    request = control_machine_spec(environment, controls)
    return await sandbox_grade(
        task, attempt, machines, request, task_machine=task_machine, judge_connection=judge_connection
    )


async def _upload_workspace_files(machine: Machine, files: Mapping[str, bytes]) -> None:
    with TemporaryDirectory(prefix="taskcompendium-control-files-") as directory:
        for index, (target, content) in enumerate(files.items()):
            local = Path(directory) / f"file-{index}"
            local.write_bytes(content)
            await machine.upload(local, target)


@asynccontextmanager
async def _open_task_machine(
    task: TaskSpec,
    machines: ShellboxContext,
    controls: Controls,
    *,
    resources: tuple[TaskResource, ...],
) -> AsyncIterator[_TaskMachine]:
    """Boot a fresh task machine with ``resources`` staged and environment setup run."""
    environment = _task_machine_environment(task)
    request = control_machine_spec(environment, controls)
    capabilities = request.capabilities | resource_capabilities(resources)
    if grades_in_agent_machine(task.grader):
        capabilities |= required_verifier_capabilities(task)
    request = replace(request, capabilities=capabilities)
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
        for step in commands:
            result = await machine.run(step)
            if result.reason is ExitReason.EXITED and result.exit_code == 0:
                continue
            detail = result.stderr.decode(errors="replace")[-CONTROL_STDERR_TAIL_CHARS:]
            if result.reason is ExitReason.EXITED and setup_exit_is_task_failure(result.exit_code or 0):
                raise _TaskSetupFailed(f"Task machine setup exited {result.exit_code}: {detail}")
            if result.reason is ExitReason.TIMED_OUT:
                raise RuntimeError(f"Task machine setup timed out: {detail}")
            raise RuntimeError(f"Task machine setup exited {result.exit_code}: {detail}")
        await finish_setup(machine, request)
        yield _TaskMachine(machine=machine, environment=environment, request=request)


async def _run_oracle_on_machine(
    task: TaskSpec,
    command: OracleCommand,
    task_machine: _TaskMachine,
) -> GradingAttempt:
    machine, environment, request = task_machine.machine, task_machine.environment, task_machine.request
    workspace = request.workdir
    result = await machine.run(
        Command(
            ("/bin/bash", "-lc", command.command),
            cwd=workspace or None,
            timeout=ORACLE_TIMEOUT,
            output_limit_bytes=ORACLE_OUTPUT_LIMIT_BYTES,
            user=environment.execution_user,
        )
    )
    if result.exit_code != 0:
        detail = result.stderr.decode(errors="replace")[-CONTROL_STDERR_TAIL_CHARS:]
        raise OracleFailed(f"Oracle command exited {result.exit_code}: {detail}")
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
