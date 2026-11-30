# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind authored tasks to Taskforge's machine factories, judge contract, and RolloutEngine limits."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import override

import shellsim
from pydantic import TypeAdapter
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from pydantic_core import core_schema
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.shell import DEFAULT_SHELL_TOOL, ShellHarness
from rolloutengine.models import MachineRuntimeSpec, RolloutLimits, TaskRolloutSpec
from rolloutengine.validation import task_machine_reason
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import Backend, MachineFactory, NetworkPolicy, PackageSpec
from taskcompendium.decision_model import DecisionModelConnection, DecisionModelRequest
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    CommandSemantics,
    DecisionModelGrader,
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
from verifyit.modes.grade_judge import CALLBACK_FIXED_SETTINGS, CALLBACK_JUDGE_RUBRICS, JudgeConnection
from verifyit.spec import JudgeSpec

from taskforge.llm.policy import ReasoningEffort
from taskforge.models import CONTROL, DEFAULT_WORKDIR, Candidate
from taskforge.policy import GRADER_BASE_IMAGE, Policy

SHELL_CAPABILITY = "shell"
TOOL_HARNESS = "tools"
SANDBOX_SCHEDULING_TIMEOUT = 1800
_HIDDEN_JUDGE_FIELDS = frozenset((*CALLBACK_FIXED_SETTINGS, "request_timeout", "transport_attempts", "transport_budget"))
JUDGE_RUBRICS = tuple(sorted(CALLBACK_JUDGE_RUBRICS))
IN_PROCESS_GRADER_TIMEOUT = 300.0
MACHINE_PREPARATION_TIMEOUT = 300.0
GRADING_MACHINE = MachineRuntimeSpec(
    backend=Backend.GVISOR.value,
    network=NetworkPolicy.DENY,
    cpus=None,
    memory_mb=None,
    storage_mb=None,
    gpus=0,
    user=None,
    startup_timeout=SANDBOX_SCHEDULING_TIMEOUT + MACHINE_PREPARATION_TIMEOUT,
    cleanup_timeout=None,
)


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


class InvalidTaskSpec(ValueError):
    """Authored task requirements are inconsistent or unsupported; return them to the author."""


class _AuthorTaskSchema(GenerateJsonSchema):
    allow_decision_model: bool = False

    @override
    def tagged_union_schema(self, schema: core_schema.TaggedUnionSchema) -> JsonSchemaValue:
        if not self.allow_decision_model and "decision_model" in schema["choices"]:
            choices = {k: v for k, v in schema["choices"].items() if k != "decision_model"}
            schema = {**schema, "choices": choices}
        return super().tagged_union_schema(schema)

    @override
    def model_schema(self, schema: core_schema.ModelSchema) -> JsonSchemaValue:
        result = super().model_schema(schema)
        if schema.get("cls") is ScriptGrader and isinstance(properties := result.get("properties"), dict):
            result = {**result, "properties": {k: v for k, v in properties.items() if k != "judge"}}
        return result

    @override
    def dataclass_schema(self, schema: core_schema.DataclassSchema) -> JsonSchemaValue:
        result = super().dataclass_schema(schema)
        if schema.get("cls") is JudgeSpec and isinstance(properties := result.get("properties"), dict):
            filtered = {k: v for k, v in properties.items() if k not in _HIDDEN_JUDGE_FIELDS}
            if isinstance(rubric := filtered.get("rubric"), dict):
                filtered["rubric"] = {**rubric, "enum": list(JUDGE_RUBRICS)}
            if isinstance(effort := filtered.get("reasoning_effort"), dict):
                filtered["reasoning_effort"] = {**effort, "enum": ["", *(item.value for item in ReasoningEffort)]}
            result = {**result, "properties": filtered}
        return result


class _DecisionModelAuthorSchema(_AuthorTaskSchema):
    allow_decision_model: bool = True


_JUDGE_SPEC = TypeAdapter(JudgeSpec)


def authored_task_schema(*, allow_decision_model: bool = False) -> str:
    """Compact JSON schema of ``TaskSpec``, ``JudgeSpec``, and ``Control`` matching ``check_authored``."""
    generator = _DecisionModelAuthorSchema if allow_decision_model else _AuthorTaskSchema
    schema = TaskSpec.model_json_schema(schema_generator=generator)
    judge_schema = _JUDGE_SPEC.json_schema(schema_generator=generator)
    return json.dumps(
        {"TaskSpec": schema, "JudgeSpec": judge_schema, "Control": CONTROL.json_schema()},
        sort_keys=True,
        separators=(",", ":"),
    )


def check_authored(task: TaskSpec) -> None:
    """Raise ``InvalidTaskSpec`` for authored defects before machine admission."""
    try:
        judge = judge_spec(task.grader)
        if judge is not None:
            validate_judge_spec(judge)
            if fixed := [name for name, value in CALLBACK_FIXED_SETTINGS.items() if getattr(judge, name) != value]:
                raise ValueError(
                    f"Leave judge {', '.join(fixed)} unset: the Taskforge judge samples greedily and takes no chat "
                    "template arguments"
                )
            if judge.reasoning_effort and judge.reasoning_effort not in ReasoningEffort:
                raise ValueError(f"Leave judge reasoning_effort unset or use one of {', '.join(ReasoningEffort)}")
            if judge.rubric not in JUDGE_RUBRICS:
                raise ValueError(
                    f"The Taskforge judge cannot grade the {judge.rubric} rubric: it samples at the judge's default "
                    f"rather than greedily; use one of {list(JUDGE_RUBRICS)}"
                )
        resolve_shell_tool(task, DEFAULT_SHELL_TOOL)
        if task.answer_type in CONVERSATION_ANSWERS:
            require_submission_compatibility(task)
    except (ValueError, InvalidTask) as error:
        raise InvalidTaskSpec(str(error)) from error
    if SHELL_CAPABILITY not in task.environment_requirements.capabilities and (reason := task_machine_reason(task)):
        raise InvalidTaskSpec(reason)


def check_candidates(task: TaskSpec, candidates: Sequence[Candidate]) -> None:
    """Reject authored candidate files when lowering would provide no solver task machine."""
    if SHELL_CAPABILITY not in task.environment_requirements.capabilities and any(c.files for c in candidates):
        raise ValueError("Candidate files require a task machine")


def requirements(
    *,
    image: str | None,
    packages: Sequence[str] = (),
    setup: Sequence[str] = (),
    workdir: str = DEFAULT_WORKDIR,
    env: Mapping[str, str] | None = None,
) -> EnvironmentRequirements:
    """Declare an author, adversary, or task environment."""
    if image is not None and packages:
        raise ValueError("A task machine names an image or packages, not both")
    if packages:
        semantics, package_spec = CommandSemantics.LINUX_PROCESS, PackageSpec(pypi_packages=tuple(packages))
    elif image is None:
        semantics, package_spec = CommandSemantics.SHELL_SIMULATOR, PackageSpec(pypi_packages=())
    else:
        semantics, package_spec = CommandSemantics.LINUX_PROCESS, None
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
    """Allow scheduling plus grader command timeout for script graders, or the in-process budget."""
    return SANDBOX_SCHEDULING_TIMEOUT + grader.timeout if isinstance(grader, ScriptGrader) else IN_PROCESS_GRADER_TIMEOUT


def rollout_engine(factories: Mapping[str, MachineFactory], *, command_timeout: float | None) -> RolloutEngine:
    """Build a ``RolloutEngine`` on ``factories`` with the shell harness registered as ``TOOL_HARNESS``."""
    return RolloutEngine(factories, {TOOL_HARNESS: ShellHarness(command_timeout=command_timeout)})


def machine_backend(env: EnvironmentRequirements) -> Backend:
    """Choose gVisor on Iris for container images and ShellSim for simulated commands."""
    if env.docker_image is not None:
        return Backend.GVISOR
    if env.command_semantics == CommandSemantics.LINUX_PROCESS:
        raise InvalidTaskSpec("Linux process requirements need a container image on Iris")
    return Backend.SHELLSIM


def machine_runtime(template: MachineRuntimeSpec, env: EnvironmentRequirements) -> MachineRuntimeSpec:
    """Bind ``template`` to the backend for ``env``, omitting host CPU allocation on ShellSim."""
    backend = machine_backend(env)
    return template.model_copy(
        update={"backend": backend.value, "cpus": None if backend is Backend.SHELLSIM else template.cpus}
    )


def host_requirements(env: EnvironmentRequirements) -> EnvironmentRequirements:
    """Normalize the working directory without changing the requested software."""
    if env.command_semantics is not None and not env.working_directory:
        return env.model_copy(update={"working_directory": DEFAULT_WORKDIR})
    return env


@dataclass(frozen=True, slots=True)
class LoweringSettings:
    """Shared machine templates, rollout budgets, and host judge configuration."""

    task_machine: MachineRuntimeSpec
    verifier_machine: MachineRuntimeSpec
    limits: RolloutLimits
    judge_model: str = ""
    judge_wait: float = 0.0
    decision_model: str = ""
    decision_model_wait: float = 0.0


async def _unbound_read(request: DecisionModelRequest) -> float:
    raise RuntimeError(f"Decision-model read for {request.model} was not bound to a DecisionModelRead effect")


def lowering_settings(policy: Policy) -> LoweringSettings:
    """Build shared machine templates and rollout budgets from policy."""
    cfg = policy.settings
    limits = RolloutLimits(
        max_turns=None,
        max_total_tokens=None,
        model_turn_timeout=None,
        tool_turn_timeout=cfg.solver.tool_timeout,
        total_turn_timeout=None,
        attempt_timeout=cfg.solver.attempt_timeout,
        verifier_timeout=None,
        cleanup_timeout=cfg.solver.cleanup_timeout,
    )
    machine = GRADING_MACHINE.model_copy(update={"memory_mb": cfg.sandbox.memory_mb, "cpus": 1})
    judge_wait = max(cfg.provider.unavailable_wait + cfg.provider.stall_timeout, cfg.solver.time_limit)
    return LoweringSettings(
        machine,
        machine,
        limits,
        cfg.judge.model,
        judge_wait,
        cfg.decision_model.model,
        cfg.decision_model.unavailable_wait,
    )


def lower(task: TaskSpec, settings: LoweringSettings, factories: Mapping[str, MachineFactory]) -> TaskRolloutSpec:
    """Validate and lower ``task`` in a single pass onto ``factories`` under ``TOOL_HARNESS``."""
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
    decision_model = None
    if isinstance(task.grader, DecisionModelGrader):
        if not settings.decision_model:
            raise InvalidTaskSpec(
                "Decision-model grading is disabled: set policy decision_model.model or use another grader"
            )
        decision_model = DecisionModelConnection(settings.decision_model, _unbound_read)
    task_update: dict[str, object] = {"environment_requirements": host_requirements(task.environment_requirements)}
    grading = grading_environment(task)
    if grading is not None:
        if grading.docker_image not in (None, GRADER_BASE_IMAGE):
            raise InvalidTaskSpec(
                f"grader image must be {GRADER_BASE_IMAGE} or null for ShellSim; got {grading.docker_image}"
            )
        grading = host_requirements(grading)
        task_update["grader"] = task.grader.model_copy(update={"environment": grading})
    hosted = task.model_copy(update=task_update)
    timeout = verifier_timeout(hosted.grader)
    if judge is not None:
        timeout = max(timeout, settings.judge_wait)
    if decision_model is not None:  # the read's typed outage window, then the grade's finalisation
        timeout += settings.decision_model_wait
    has_shell = SHELL_CAPABILITY in hosted.environment_requirements.capabilities
    spec = TaskRolloutSpec(
        task=hosted,
        harness=TOOL_HARNESS,
        judge_connection=connection,
        decision_model=decision_model,
        task_machine=machine_runtime(settings.task_machine, hosted.environment_requirements) if has_shell else None,
        verifier_machine=machine_runtime(settings.verifier_machine, grading) if grading is not None else None,
        limits=settings.limits.model_copy(update={"verifier_timeout": timeout}),
    )
    rollout_engine(factories, command_timeout=None).check(spec)
    return spec
