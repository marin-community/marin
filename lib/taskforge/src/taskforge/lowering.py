# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lower authored tasks to Taskforge machine factories and RolloutEngine limits."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import override

import shellsim
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from pydantic_core import core_schema
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.shell import DEFAULT_SHELL_TOOL, ShellHarness
from rolloutengine.models import MachineRuntimeSpec, RolloutLimits, TaskRolloutSpec
from rolloutengine.validation import task_machine_reason
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import Backend, MachineFactory, NetworkPolicy, PackageSpec
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    CommandSemantics,
    EnvironmentRequirements,
    Grader,
    ScriptGrader,
    TaskSpec,
    VerifyitGrader,
    grades_with_judge,
    judge_spec,
)
from taskcompendium.runtime.shell import resolve_shell_tool
from taskcompendium.submission import require_submission_compatibility
from verifyit.grade import InvalidTask
from verifyit.judge_contract import validate_judge_spec
from verifyit.modes.grade_judge import JudgeConnection

from taskforge.models import CONTROL, DEFAULT_WORKDIR, Candidate
from taskforge.policy import GRADER_BASE_IMAGE, Policy

SHELL_CAPABILITY = "shell"
TOOL_HARNESS = "tools"
"""Harness selected by every Taskforge rollout spec."""

SANDBOX_SCHEDULING_TIMEOUT = 1800
"""Scheduling budget for Iris sandboxes at fleet scale."""
IN_PROCESS_GRADER_TIMEOUT = 300.0
"""Deadline for graders without a declared command timeout."""
MACHINE_PREPARATION_TIMEOUT = 300.0


class InvalidTaskSpec(ValueError):
    """Authored task requirements are inconsistent or unsupported."""


def shellsim_factory(*, output_budget_mb: int = 128) -> MachineFactory:
    """Create a ShellSim machine factory with the configured cumulative output budget."""
    return ShellSimMachineFactory(
        context=shellsim.Context(pypi_catalog=shellsim.DEFAULT_PYPI_CATALOG),
        output=output_budget_mb * 1024 * 1024,
    )


def grading_environment(task: TaskSpec) -> EnvironmentRequirements | None:
    """Return the grader's machine requirements, or ``None`` for host-only graders."""
    grader = task.grader
    if isinstance(grader, ScriptGrader) or (isinstance(grader, VerifyitGrader) and not grades_with_judge(grader)):
        return grader.environment
    return None


class _AuthorTaskSchema(GenerateJsonSchema):
    allow_decision_model: bool = False

    @override
    def tagged_union_schema(self, schema: core_schema.TaggedUnionSchema) -> JsonSchemaValue:
        if not self.allow_decision_model and "decision_model" in schema["choices"]:
            choices = {k: v for k, v in schema["choices"].items() if k != "decision_model"}
            schema = {**schema, "choices": choices}
        return super().tagged_union_schema(schema)


class _DecisionModelAuthorSchema(_AuthorTaskSchema):
    allow_decision_model: bool = True


def authored_task_schema(*, allow_decision_model: bool = False) -> str:
    """Compact JSON schema of ``TaskSpec`` and ``Control`` matching ``check_authored``."""
    generator = _DecisionModelAuthorSchema if allow_decision_model else _AuthorTaskSchema
    schema = TaskSpec.model_json_schema(schema_generator=generator)
    return json.dumps({"TaskSpec": schema, "Control": CONTROL.json_schema()}, sort_keys=True, separators=(",", ":"))


def check_authored(task: TaskSpec) -> None:
    """Validate authored task invariants before machine admission."""
    try:
        judge = judge_spec(task.grader)
        if judge is not None:
            validate_judge_spec(judge)
        resolve_shell_tool(task, DEFAULT_SHELL_TOOL)
        if task.answer_type in CONVERSATION_ANSWERS:
            require_submission_compatibility(task)
    except (ValueError, InvalidTask) as error:
        raise InvalidTaskSpec(str(error)) from error
    if SHELL_CAPABILITY not in task.environment_requirements.capabilities and (reason := task_machine_reason(task)):
        raise InvalidTaskSpec(reason)


@dataclass(frozen=True, slots=True)
class MachineLimits:
    """Machine resource limits; ``None`` defers to the factory default."""

    memory_mb: int | None = None
    cpus: int | None = None
    storage_mb: int | None = None
    gpus: int = 0


@dataclass(frozen=True, slots=True)
class MachineSettings:
    """Backend-independent machine settings lowered into ``MachineRuntimeSpec``."""

    network: NetworkPolicy
    limits: MachineLimits
    user: str | None
    startup_timeout: float | None
    cleanup_timeout: float | None


GRADING_MACHINE = MachineSettings(
    NetworkPolicy.DENY,
    MachineLimits(),
    None,
    SANDBOX_SCHEDULING_TIMEOUT + MACHINE_PREPARATION_TIMEOUT,
    None,
)


def requirements(
    *,
    image: str | None,
    packages: Sequence[str] = (),
    setup: Sequence[str] = (),
    workdir: str = DEFAULT_WORKDIR,
    env: Mapping[str, str] | None = None,
) -> EnvironmentRequirements:
    """Build environment requirements for an author, adversary, or task machine."""
    if image is not None and packages:
        raise ValueError("A task machine names an image or packages, not both")
    if packages:
        semantics = CommandSemantics.LINUX_PROCESS
        package_spec: PackageSpec | None = PackageSpec(pypi_packages=tuple(packages))
    elif image is None:
        semantics = CommandSemantics.SHELL_SIMULATOR
        package_spec = PackageSpec(pypi_packages=())
    else:
        semantics = CommandSemantics.LINUX_PROCESS
        package_spec = None
    return EnvironmentRequirements(
        capabilities=(SHELL_CAPABILITY, "filesystem"),
        command_semantics=semantics,
        docker_image=image,
        package_spec=package_spec,
        working_directory=workdir,
        setup_commands=tuple(setup),
        environment_variables=dict(env or {}),
    )


def verifier_timeout(grader: Grader) -> float:
    """Compute verifier timeout covering scheduling plus script execution."""
    return SANDBOX_SCHEDULING_TIMEOUT + grader.timeout if isinstance(grader, ScriptGrader) else IN_PROCESS_GRADER_TIMEOUT


def rollout_engine(factories: Mapping[str, MachineFactory], *, command_timeout: float | None) -> RolloutEngine:
    """Build a ``RolloutEngine`` with the shell harness registered under ``TOOL_HARNESS``."""
    return RolloutEngine(factories, {TOOL_HARNESS: ShellHarness(command_timeout=command_timeout)})


def lower(
    task: TaskSpec,
    *,
    task_machine: MachineSettings | None,
    verifier_machine: MachineSettings | None,
    limits: RolloutLimits,
    factories: Mapping[str, MachineFactory],
    judge_connection: JudgeConnection | None = None,
) -> TaskRolloutSpec:
    """Lower ``task`` into a validated ``TaskRolloutSpec`` against ``factories``."""
    if (task_machine is None) != (SHELL_CAPABILITY not in task.environment_requirements.capabilities):
        raise ValueError("A task machine is given exactly when the task has the shell capability")
    if (verifier_machine is None) != (grading_environment(task) is None):
        raise ValueError("A verifier machine is given exactly when the task's grader has an environment")
    task = _hosted_task(task)
    grading = grading_environment(task)
    spec = TaskRolloutSpec(
        task=task,
        harness=TOOL_HARNESS,
        judge_connection=judge_connection,
        task_machine=None if task_machine is None else machine_runtime(task_machine, task.environment_requirements),
        verifier_machine=(
            None if verifier_machine is None or grading is None else machine_runtime(verifier_machine, grading)
        ),
        limits=limits,
    )
    rollout_engine(factories, command_timeout=None).check(spec)
    return spec


def machine_runtime(settings: MachineSettings, env_requirements: EnvironmentRequirements) -> MachineRuntimeSpec:
    """Convert ``MachineSettings`` and ``env_requirements`` into a ``MachineRuntimeSpec``."""
    backend = machine_backend(env_requirements)
    return MachineRuntimeSpec(
        backend=backend.value,
        network=settings.network,
        cpus=None if backend is Backend.SHELLSIM else settings.limits.cpus,
        memory_mb=settings.limits.memory_mb,
        storage_mb=settings.limits.storage_mb,
        gpus=settings.limits.gpus,
        user=settings.user,
        startup_timeout=settings.startup_timeout,
        cleanup_timeout=settings.cleanup_timeout,
    )


def machine_backend(env_requirements: EnvironmentRequirements) -> Backend:
    """Select gVisor on Iris for container images and ShellSim for simulated commands."""
    if env_requirements.docker_image is not None:
        return Backend.GVISOR
    if env_requirements.command_semantics == CommandSemantics.LINUX_PROCESS:
        raise InvalidTaskSpec("Linux process requirements need a container image on Iris")
    return Backend.SHELLSIM


def host_requirements(env_requirements: EnvironmentRequirements) -> EnvironmentRequirements:
    """Normalize an empty working directory to ``DEFAULT_WORKDIR``."""
    if env_requirements.command_semantics is not None and not env_requirements.working_directory:
        return env_requirements.model_copy(update={"working_directory": DEFAULT_WORKDIR})
    return env_requirements


def _hosted_task(task: TaskSpec) -> TaskSpec:
    update: dict[str, object] = {"environment_requirements": host_requirements(task.environment_requirements)}
    grading = grading_environment(task)
    if grading is not None:
        update["grader"] = task.grader.model_copy(update={"environment": host_requirements(grading)})
    return task.model_copy(update=update)


@dataclass(frozen=True, slots=True)
class LoweringSettings:
    task_machine: MachineSettings
    verifier_machine: MachineSettings
    limits: RolloutLimits
    judge_model: str = ""
    judge_wait: float = 0.0


def lowering_settings(policy: Policy) -> LoweringSettings:
    """Derive shared machine limits and rollout timeouts from ``policy.settings``."""
    cfg = policy.settings
    solver = cfg.solver
    # ModelClient enforces solver.time_limit as a sustained-generation clock starting at first token;
    # leaving model_turn_timeout=None prevents RolloutEngine from cutting off provider.unavailable_wait.
    limits = RolloutLimits(
        max_turns=None,
        max_total_tokens=None,
        model_turn_timeout=None,
        tool_turn_timeout=solver.tool_timeout,
        total_turn_timeout=None,
        attempt_timeout=solver.attempt_timeout,
        verifier_timeout=None,
        cleanup_timeout=solver.cleanup_timeout,
    )
    machine = replace(GRADING_MACHINE, limits=MachineLimits(memory_mb=cfg.sandbox.memory_mb, cpus=1))
    judge_wait = max(cfg.provider.unavailable_wait + cfg.provider.stall_timeout, solver.time_limit)
    return LoweringSettings(machine, machine, limits, cfg.judge.model, judge_wait)


def lower_with_settings(
    task: TaskSpec, settings: LoweringSettings, factories: Mapping[str, MachineFactory]
) -> TaskRolloutSpec:
    """Lower ``task`` with shared budgets and only the machines required by the task."""
    check_authored(task)
    judge = judge_spec(task.grader)
    connection = None
    if judge is not None:
        if isinstance(task.grader, ScriptGrader):
            raise InvalidTaskSpec("Script judge graders are not supported: use a host VerifyitGrader with mode=judge")
        if not settings.judge_model:
            raise InvalidTaskSpec("Judge grading is disabled: set policy judge.model or submit a deterministic grader")
        if judge.model and judge.model != settings.judge_model:
            raise InvalidTaskSpec(
                f"Judge model must be empty or {settings.judge_model!r}, as selected by policy judge.model"
            )
        connection = JudgeConnection(
            "http://forge-judge.invalid/v1", "inference-effect", default_model=settings.judge_model
        )
    grader = grading_environment(task)
    if grader is not None and grader.docker_image not in (None, GRADER_BASE_IMAGE):
        raise InvalidTaskSpec(
            f"grader image must be {GRADER_BASE_IMAGE} or null for ShellSim; got {grader.docker_image}"
        )
    timeout = verifier_timeout(task.grader)
    if judge is not None:
        timeout = max(timeout, settings.judge_wait)
    limits = settings.limits.model_copy(update={"verifier_timeout": timeout})
    return lower(
        task,
        task_machine=settings.task_machine if SHELL_CAPABILITY in task.environment_requirements.capabilities else None,
        verifier_machine=settings.verifier_machine if grader is not None else None,
        limits=limits,
        factories=factories,
        judge_connection=connection,
    )


def check_candidates(task: TaskSpec, candidates: Sequence[Candidate]) -> None:
    """Reject candidate files when lowering provides no solver task machine."""
    if SHELL_CAPABILITY not in task.environment_requirements.capabilities and any(
        candidate.files for candidate in candidates
    ):
        raise ValueError("Candidate files require a task machine")
