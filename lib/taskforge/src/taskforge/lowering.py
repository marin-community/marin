# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Source: Taskforge integration 9807c5cfb3, spec/draft.py.

"""Bind authored tasks to Taskforge's machine factories and RolloutEngine limits."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from rolloutengine.agents.pi.agent import PI_HARNESS
from rolloutengine.agents.pi.worker import WORKER_PI_HARNESS
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.core import Harness
from rolloutengine.harness.exact_chat import EXACT_CHAT_HARNESS, ExactChatHarness
from rolloutengine.harness.shell import DEFAULT_SHELL_TOOL, ShellHarness
from rolloutengine.models import RolloutLimits, TaskRolloutSpec
from rolloutengine.validation import UnsupportedAnswerType, task_machine_reason
from shellbox.context import ShellboxContext
from shellbox.machine import DEFAULT_MACHINE_WORKDIR, CommandSemantics, NetworkPolicy, PackageSpec
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    AnswerType,
    EnvironmentRequirements,
    Grader,
    GraderMachine,
    ScriptGrader,
    TaskSpec,
    VerifyitGrader,
    grader_environment,
    grades_with_judge,
    judge_spec,
    verifyit_spec,
)
from taskcompendium.runtime.shell import resolve_shell_tool
from taskcompendium.submission import require_submission_compatibility
from verifyit.grade import InvalidTask
from verifyit.judge_contract import validate_judge_spec
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import MODE_DESCRIPTORS, JudgeSpec, Mode, StdioSpec

from taskforge.model.controls import CANDIDATE_REPLAY_HARNESS, Candidate
from taskforge.model.quality import QualityFinding
from taskforge.policy import GRADER_BASE_IMAGE, SOURCE_IMAGES, SOURCE_TASK_ID, SOURCE_TASK_SOURCE, Policy

VERIFYIT_MODES = "quality.verifyit_modes"
SCRIPT_JUSTIFICATION = "verifyit_script_justification"
WORKSPACE_STATE_MODE = "workspace_state"
SANDBOX_SCHEDULING_TIMEOUT = 1800
SHELL_CAPABILITY = "shell"


def grading_environment(task: TaskSpec) -> EnvironmentRequirements | None:
    grader = task.grader
    if isinstance(grader, VerifyitGrader) and grades_with_judge(grader):
        return None
    return grader_environment(grader)


class InvalidTaskSpec(ValueError):
    """Authored task requirements are inconsistent or unsupported; return them to the author."""


def script_justification_valid(task: TaskSpec, modes: tuple[str, ...]) -> bool:
    """Require a reason for each considered standard mode and for the declarative alternative."""
    raw = task.labels.get(SCRIPT_JUSTIFICATION)
    if raw is None:
        return False
    try:
        document = json.loads(raw)
    except json.JSONDecodeError:
        return False
    if not isinstance(document, dict) or set(document) != {"standard_modes", "declarative_mode"}:
        return False
    standard = document["standard_modes"]
    declarative = document["declarative_mode"]
    return (
        isinstance(standard, dict)
        and bool(standard)
        and set(modes) - {Mode.SCRIPT} <= standard.keys()
        and all(
            mode in MODE_DESCRIPTORS and mode != Mode.SCRIPT and isinstance(reason, str) and bool(reason.strip())
            for mode, reason in standard.items()
        )
        and isinstance(declarative, str)
        and bool(declarative.strip())
    )


def verifyit_mode_findings(task: TaskSpec, modes: tuple[str, ...]) -> tuple[QualityFinding, ...]:
    """Require an approved registry mode and evidence for last-resort scripts."""
    if set(modes) - MODE_DESCRIPTORS.keys():
        raise ValueError("VerifyIt policy must name registered modes")
    grader = task.grader
    if not isinstance(grader, VerifyitGrader) or grader.mode not in modes:
        return (QualityFinding("verifyit_mode_required", ", ".join(modes)),)
    if grader.mode == WORKSPACE_STATE_MODE and not isinstance(grader.placement, GraderMachine):
        return (QualityFinding("verifyit_workspace_needs_fresh_grader", "grader.placement"),)
    if grader.mode == Mode.SCRIPT and not script_justification_valid(task, modes):
        return (QualityFinding("verifyit_script_needs_justification", f"labels.{SCRIPT_JUSTIFICATION}"),)
    spec = verifyit_spec(grader)
    if grader.mode == Mode.MATH and grader.parameters.get("reject_conflicting_boxes") is not True:
        return (QualityFinding("math_conflicting_boxes", "grader.parameters.reject_conflicting_boxes"),)
    if isinstance(spec, JudgeSpec):
        if spec.model:
            return (QualityFinding("verifyit_judge_uses_counterpart", "grader.parameters.model"),)
        if any(
            resource.path.endswith((".py", ".sh", ".bash", ".js", ".pl", ".rb")) for resource in task.resources.verifier
        ):
            return (QualityFinding("verifyit_judge_has_executable_resources", "resources.verifier"),)
        if not spec.require_committed_answer:
            return (QualityFinding("verifyit_judge_commitment_required", "grader.parameters.require_committed_answer"),)
    if isinstance(spec, StdioSpec) and spec.special_judge is not None:
        return (QualityFinding("verifyit_custom_scorer", "grader.parameters.special_judge"),)
    return ()


def check_authored(task: TaskSpec) -> None:
    """Raise ``InvalidTaskSpec`` for the authored defects RolloutEngine reports only as ``ValueError``.

    Runs before machine admission, so the defect returns to the author instead of holding the stage.
    """
    try:
        judge = judge_spec(task.grader)
        if judge is not None:
            validate_judge_spec(judge)
        resolve_shell_tool(task, DEFAULT_SHELL_TOOL)
        if task.answer_type in CONVERSATION_ANSWERS:
            require_submission_compatibility(task)
    except (ValueError, InvalidTask) as error:
        raise InvalidTaskSpec(str(error)) from error
    environment = task.environment_requirements
    if SHELL_CAPABILITY in environment.capabilities:
        if environment.command_semantics is None:
            raise InvalidTaskSpec("The task machine needs explicit environment_requirements.command_semantics")
        if environment.command_semantics is CommandSemantics.LINUX_PROCESS and not any(
            (environment.docker_image, environment.docker_build, environment.packages_lock, environment.package_spec)
        ):
            raise InvalidTaskSpec(
                "A Linux task machine needs a pinned image, build context, package lock, or package spec"
            )
    elif reason := task_machine_reason(task):
        raise InvalidTaskSpec(reason)


def requirements(
    *,
    image: str | None,
    packages: Sequence[str] = (),
    setup: Sequence[str] = (),
    workdir: str = DEFAULT_MACHINE_WORKDIR,
    env: Mapping[str, str] | None = None,
) -> EnvironmentRequirements:
    """Declare an author, adversary or task environment."""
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


IN_PROCESS_GRADER_TIMEOUT = 300.0
"""Deadline for graders without a declared command timeout; script graders own their timeout."""
MACHINE_PREPARATION_TIMEOUT = 300.0


def verifier_timeout(grader: Grader) -> float:
    """Allow the verifier's scheduling budget and its own command timeout before ending grading."""
    return SANDBOX_SCHEDULING_TIMEOUT + grader.timeout if isinstance(grader, ScriptGrader) else IN_PROCESS_GRADER_TIMEOUT


def rollout_engine(
    machines: ShellboxContext,
    *,
    command_timeout: float | None,
    agents: Mapping[str, Harness] | None = None,
) -> RolloutEngine:
    """Build the rollout engine used by Taskforge's shell tasks.

    ``command_timeout`` bounds each shell command of a turn; ``None`` leaves it to the turn deadlines.
    ``RolloutEngine.check`` requires it to be shorter than a spec's ``tool_turn_timeout`` when both are set.
    """
    return RolloutEngine(
        machines,
        {
            CANDIDATE_REPLAY_HARNESS: ShellHarness(command_timeout=command_timeout),
            EXACT_CHAT_HARNESS: ExactChatHarness(),
            **(agents or {}),
        },
    )


def machine_runtime(runtime: MachineRuntimeSpec, requirements: EnvironmentRequirements) -> MachineRuntimeSpec:
    """Apply Taskforge's host CPU request only to Linux processes."""
    if requirements.command_semantics is CommandSemantics.SHELL_SIMULATOR:
        return runtime.model_copy(update={"cpus": None})
    return runtime


def host_requirements(requirements: EnvironmentRequirements) -> EnvironmentRequirements:
    """Normalize the working directory without changing the requested software."""
    if requirements.command_semantics is not None and not requirements.working_directory:
        return requirements.model_copy(update={"working_directory": DEFAULT_MACHINE_WORKDIR})
    return requirements


def _hosted_task(task: TaskSpec) -> TaskSpec:
    """Normalize task and grader working directories."""
    update: dict[str, object] = {"environment_requirements": host_requirements(task.environment_requirements)}
    grading = grading_environment(task)
    if grading is not None:
        grader = task.grader
        assert isinstance(grader, ScriptGrader | VerifyitGrader) and isinstance(grader.placement, GraderMachine)
        placement = grader.placement.model_copy(update={"environment": host_requirements(grading)})
        update["grader"] = grader.model_copy(update={"placement": placement})
    return task.model_copy(update=update)


@dataclass(frozen=True, slots=True)
class LoweringSettings:
    """Machine settings and budgets shared by every lowering of a run.

    Attributes:
        source_images: The container images a task from another source brings, from policy
            ``sandbox.source_images``, which the driver sets from the source task. Its task and grader
            machines may use them besides the pinned image and ShellSim; empty for generated tasks.
        source_identity: A source task's ``id`` and its ``source`` as JSON, from policy ``source.task_id``
            and ``source.task_source``, which the driver sets; a revision must keep both, since they join
            it back to its source. ``None`` for generated tasks.
    """

    runtime: MachineRuntimeSpec
    limits: RolloutLimits
    judge_model: str = ""
    source_images: frozenset[str] = frozenset()
    source_identity: tuple[str, str] | None = None
    verifyit_modes: tuple[str, ...] = ()
    task_images: frozenset[str] = frozenset()
    agent_harness: str = CANDIDATE_REPLAY_HARNESS
    pi_images: frozenset[str] = frozenset()


def lowering_settings(policy: Policy) -> LoweringSettings:
    """Share machine selection and attempt budgets between author grading and validation."""
    limits = RolloutLimits(
        max_turns=None,
        max_total_tokens=None,
        model_turn_timeout=policy.setting("solver.turn_timeout", float),
        tool_turn_timeout=policy.setting("solver.tool_timeout", float),
        total_turn_timeout=None,
        attempt_timeout=policy.setting("solver.attempt_timeout", float),
        verifier_timeout=None,
        cleanup_timeout=policy.setting("solver.cleanup_timeout", float),
    )
    memory_mb = policy.setting("sandbox.memory_mb", int)
    if memory_mb <= 0:
        raise ValueError("sandbox.memory_mb must be positive")
    runtime = MachineRuntimeSpec(
        network=NetworkPolicy.DENY,
        cpus=1,
        memory_mb=memory_mb,
        storage_mb=None,
        gpus=0,
        startup_timeout=SANDBOX_SCHEDULING_TIMEOUT + MACHINE_PREPARATION_TIMEOUT,
        cleanup_timeout=None,
    )
    task_id = policy.setting(SOURCE_TASK_ID, str)
    images = frozenset(policy.setting("sandbox.task_images", tuple))
    if any(not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", image) for image in images):
        raise ValueError("sandbox.task_images must contain only pinned image references")
    agent_harness = policy.setting("sandbox.agent_harness", str)
    if agent_harness not in (CANDIDATE_REPLAY_HARNESS, WORKER_PI_HARNESS):
        raise ValueError(f"Unknown default task-machine harness: {agent_harness}")
    pi_images = frozenset(policy.setting("sandbox.pi_images", tuple))
    if not pi_images.issubset(images) or (pi_images and agent_harness != WORKER_PI_HARNESS):
        raise ValueError("sandbox.pi_images requires worker-pi and must be a subset of sandbox.task_images")
    return LoweringSettings(
        runtime,
        limits,
        policy.setting("judge.model", str),
        frozenset(policy.setting(SOURCE_IMAGES, tuple)),
        (task_id, policy.setting(SOURCE_TASK_SOURCE, str)) if task_id else None,
        policy.setting(VERIFYIT_MODES, tuple),
        images,
        agent_harness,
        pi_images,
    )


def check_identity(task: TaskSpec, settings: LoweringSettings) -> None:
    """Refuse a revision of a source task that changes its ``id`` or ``source``."""
    if settings.source_identity is None:
        return
    task_id, source = settings.source_identity
    if (task.id, task.source.model_dump_json()) != (task_id, source):
        raise InvalidTaskSpec(
            f"A task from another source keeps its id {task_id!r} and its source {source}; "
            f"this task has id {task.id!r} and source {task.source.model_dump_json()}"
        )


def admitted_images(source_images: frozenset[str], task_images: frozenset[str]) -> frozenset[str]:
    """Return the image choices shared by authoring and lowering."""
    if source_images and task_images:
        return source_images & task_images
    return source_images or task_images or frozenset({GRADER_BASE_IMAGE})


def check_images(task: TaskSpec, settings: LoweringSettings) -> None:
    """Enforce source and run image pins for both task and verifier machines."""
    admitted = admitted_images(settings.source_images, settings.task_images)
    grader = grading_environment(task)
    if isinstance(task.grader, VerifyitGrader) and task.grader.mode == Mode.WORKSPACE_STATE:
        if grader is None or grader.docker_image != GRADER_BASE_IMAGE:
            raise InvalidTaskSpec(f"VerifyIt workspace_state requires a fresh grader on {GRADER_BASE_IMAGE}")
    elif grader is not None and grader.docker_image not in (None, *admitted):
        raise InvalidTaskSpec(
            f"grader image must be {' or '.join(sorted(admitted))}, or null for ShellSim; got {grader.docker_image}"
        )
    image = task.environment_requirements.docker_image
    if (settings.source_images or settings.task_images) and image not in (None, *admitted):
        raise InvalidTaskSpec(f"task image must be {' or '.join(sorted(admitted))}, or null for ShellSim; got {image}")


def lower(
    task: TaskSpec,
    settings: LoweringSettings,
    machines: ShellboxContext,
    *,
    engine: RolloutEngine | None = None,
) -> TaskRolloutSpec:
    """Lower with shared budgets and only the machines the task requires."""
    if settings.verifyit_modes and (findings := verifyit_mode_findings(task, settings.verifyit_modes)):
        raise InvalidTaskSpec(
            f"VerifyIt contract violation: {findings[0].rule}. Allowed modes: {settings.verifyit_modes}"
        )
    check_authored(task)
    judge = judge_spec(task.grader)
    connection = None
    if judge is not None:
        if isinstance(task.grader, ScriptGrader):
            raise InvalidTaskSpec("Script judge graders are not supported: use a host VerifyitGrader with mode=judge")
        if task.answer_type is AnswerType.FILE and len(task.output_paths) != 1:
            raise InvalidTaskSpec("A hosted VerifyIt judge needs exactly one output path for a file answer")
        if not settings.judge_model:
            raise InvalidTaskSpec("Judge grading is disabled: set policy judge.model or submit a deterministic grader")
        if judge.model and judge.model != settings.judge_model:
            raise InvalidTaskSpec(
                f"Judge model must be empty or {settings.judge_model!r}, as selected by policy judge.model"
            )
        connection = JudgeConnection(
            "http://forge-judge.invalid/v1", "inference-effect", default_model=settings.judge_model
        )
    check_identity(task, settings)
    check_images(task, settings)
    timeout = verifier_timeout(task.grader)
    if judge is not None:
        timeout = max(timeout, settings.limits.model_turn_timeout or 0)
    task = _hosted_task(task)
    environment = task.environment_requirements
    grading = grading_environment(task)
    if settings.runtime.network is NetworkPolicy.DENY and any(
        item is not None and item.network is NetworkPolicy.ALLOW for item in (environment, grading)
    ):
        raise InvalidTaskSpec("The solver and verifier must run without network access under this policy")
    task_machine = (
        machine_runtime(settings.runtime, environment) if SHELL_CAPABILITY in environment.capabilities else None
    )
    if task_machine is None:
        task = task.model_copy(update={"resources": task.resources.model_copy(update={"oracle": ()})})
        harness = EXACT_CHAT_HARNESS
    elif environment.docker_image in settings.pi_images:
        harness = PI_HARNESS
    else:
        harness = settings.agent_harness
    spec = TaskRolloutSpec(
        task=task,
        harness=harness,
        judge_connection=connection,
        task_machine=task_machine,
        verifier_machine=None if grading is None else machine_runtime(settings.runtime, grading),
        limits=settings.limits.model_copy(update={"verifier_timeout": timeout}),
    )
    try:
        (engine or rollout_engine(machines, command_timeout=None)).check(spec)
    except UnsupportedAnswerType as error:
        raise InvalidTaskSpec(str(error)) from error
    return spec


def check_candidates(task: TaskSpec, candidates: Sequence[Candidate]) -> None:
    """Reject authored files when lowering would provide no solver task machine."""
    if SHELL_CAPABILITY not in task.environment_requirements.capabilities and any(
        candidate.files for candidate in candidates
    ):
        raise ValueError("Candidate files require a task machine")
