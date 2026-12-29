# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from functools import partial
from pathlib import Path

import pytest
from rolloutengine.test_support import arithmetic_task, machine_runtime, rollout_limits
from shellbox.backends.gvisor.machine import GvisorMachineFactory
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from shellbox.machine import CommandSemantics, NetworkPolicy, UnsupportedMachineSpec
from shellbox.requirements import machine_spec
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    AnswerType,
    ArtifactKind,
    ConversationInput,
    EnvironmentRequirements,
    FinalAction,
    FunctionDefinition,
    GraderMachine,
    NoGrader,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    ShellToolBinding,
    StdoutReward,
    TextMessage,
    VerifierArtifact,
    grader_environment,
)
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import JudgeSpec, MathSpec, WorkspaceStateSpec

from taskforge.effects.context import Context
from taskforge.effects.log import EventLog
from taskforge.harness.protocol import ToolResult
from taskforge.harness.tools.submit import SubmitTool
from taskforge.harness.tools.validate import ValidateTool
from taskforge.lowering import (
    SANDBOX_SCHEDULING_TIMEOUT,
    InvalidTaskSpec,
    LoweringSettings,
    lower,
    lowering_settings,
    requirements,
)
from taskforge.model.controls import CONTROLS, Candidate, Control, ControlKind, RewardBand
from taskforge.model.quality import QualityProfile
from taskforge.policy import GRADER_BASE_IMAGE, load_policy
from taskforge.resources.env import ReadFile
from taskforge.stages.quality_contract import grader_contract_findings
from taskforge.wiring import submit_gate

SOURCE_IMAGE = "docker.io/swerebench/sweb.eval.x86_64.astropy_1776_astropy-12907@sha256:" + "b" * 64


def test_authored_linux_packages_follow_shellbox_admission() -> None:
    task = arithmetic_task(environment_requirements=requirements(image=None, packages=("pytest",)))
    settings = LoweringSettings(machine_runtime(), rollout_limits())
    with pytest.raises(UnsupportedMachineSpec):
        lower(task, settings, ShellboxContext((GvisorMachineFactory(),)))
    lower(task, settings, ShellboxContext((LocalMachineFactory(),)))


SOURCE_GRADER_IMAGE = "ghcr.io/marin-community/source-grader@sha256:" + "d" * 64
OTHER_IMAGE = "registry.example.com/other@sha256:" + "c" * 64


@pytest.mark.parametrize(
    "source_images,task_image,grader_image,refused",
    [
        ((), SOURCE_IMAGE, SOURCE_IMAGE, "grader image"),
        ((SOURCE_IMAGE,), SOURCE_IMAGE, SOURCE_IMAGE, None),
        ((SOURCE_IMAGE, SOURCE_GRADER_IMAGE), SOURCE_IMAGE, SOURCE_GRADER_IMAGE, None),
        ((SOURCE_IMAGE, SOURCE_GRADER_IMAGE), SOURCE_IMAGE, OTHER_IMAGE, "grader image"),
        ((SOURCE_IMAGE, SOURCE_GRADER_IMAGE), OTHER_IMAGE, SOURCE_GRADER_IMAGE, "task image"),
        # The pinned image is admitted for a source task only when its source used it.
        ((SOURCE_IMAGE,), SOURCE_IMAGE, GRADER_BASE_IMAGE, "grader image"),
        ((SOURCE_IMAGE, GRADER_BASE_IMAGE), SOURCE_IMAGE, GRADER_BASE_IMAGE, None),
    ],
)
def test_source_images_admit_only_the_source_tasks_own_images(
    source_images: tuple[str, ...], task_image: str, grader_image: str, refused: str | None
) -> None:
    task = arithmetic_task(
        environment_requirements=requirements(image=task_image, workdir="/testbed"),
        grader=ScriptGrader(
            argv=("sh", "-c", "echo 1"),
            reward=StdoutReward(),
            placement=GraderMachine(environment=requirements(image=grader_image, workdir="/testbed")),
            answer_path=None,
            timeout=1,
        ),
    )
    settings = LoweringSettings(machine_runtime(), rollout_limits(), source_images=frozenset(source_images))
    factories = ShellboxContext((GvisorMachineFactory(),))
    if refused is not None:
        with pytest.raises(InvalidTaskSpec, match=f"{refused} must be"):
            lower(task, settings, factories)
        return
    lowered = lower(task, settings, factories)
    assert lowered.task_machine is not None
    assert lowered.verifier_machine is not None
    assert lowered.task.environment_requirements.docker_image == task_image
    environment = grader_environment(lowered.task.grader)
    assert environment is not None and environment.docker_image == grader_image


def test_workspace_state_admits_only_the_pinned_fresh_grader_without_changing_the_solver() -> None:
    spec = WorkspaceStateSpec(workspace="/workspace/results")
    settings = LoweringSettings(machine_runtime(), rollout_limits(), source_images=frozenset({SOURCE_IMAGE}))
    machines = ShellboxContext((GvisorMachineFactory(),))
    solver = requirements(image=SOURCE_IMAGE, workdir="/testbed")
    artifacts = (VerifierArtifact(source="/testbed/results", target="/workspace/results", kind=ArtifactKind.DIRECTORY),)
    shared_image = verifyit_package(spec, placement=GraderMachine(environment=solver, artifacts=artifacts)).grader
    task = arithmetic_task(environment_requirements=solver, grader=shared_image, answer_type=AnswerType.WORKSPACE_STATE)
    with pytest.raises(InvalidTaskSpec, match="requires a fresh grader"):
        lower(task, settings, machines)

    placement = GraderMachine(
        environment=requirements(image=GRADER_BASE_IMAGE, workdir="/workspace/results"), artifacts=artifacts
    )
    approved = task.model_copy(update={"grader": verifyit_package(spec, placement=placement).grader})
    lowered = lower(approved, settings, machines)
    assert lowered.task.environment_requirements.docker_image == SOURCE_IMAGE
    assert grader_environment(lowered.task.grader) == placement.environment


def test_offline_lowering_rejects_network_before_machine_admission() -> None:
    environment = requirements(image=SOURCE_IMAGE, workdir="/testbed").model_copy(
        update={"network": NetworkPolicy.ALLOW}
    )
    runtime = machine_runtime().model_copy(update={"network": NetworkPolicy.DENY})
    settings = LoweringSettings(runtime, rollout_limits())
    task = arithmetic_task(environment_requirements=environment)
    with pytest.raises(InvalidTaskSpec, match="must run without network access"):
        lower(task, settings, ShellboxContext())


@pytest.mark.parametrize("directory", [None, "/custom"])
def test_missing_workdir_resolves_before_machine_creation(directory: str | None) -> None:
    declared = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=GRADER_BASE_IMAGE, working_directory=directory
    )
    policy = load_policy(Path(__file__).parents[1] / "src/taskforge/policy/defaults")
    task = arithmetic_task(environment_requirements=declared.model_copy(update={"capabilities": ("shell",)}))
    spec = lower(task, lowering_settings(policy), ShellboxContext((GvisorMachineFactory(),)))
    assert spec.task.environment_requirements.working_directory == (directory or "/workspace")
    assert spec.task_machine is not None
    assert machine_spec(spec.task.environment_requirements, package_workspace="/workspace").workdir == (
        directory or "/workspace"
    )
    assert machine_spec(declared, package_workspace="/workspace").workdir == (directory or "")


def test_policy_memory_and_actual_grader_timeout_reach_both_machine_specs() -> None:
    memory_mb = 16384
    policy = load_policy(Path(__file__).parents[1] / "src/taskforge/policy/defaults")
    policy = policy.overlaid({"sandbox.memory_mb": memory_mb})
    settings = lowering_settings(policy)
    package = ScriptGrader(
        argv=("true",),
        reward=StdoutReward(),
        placement=GraderMachine(environment=requirements(image=GRADER_BASE_IMAGE)),
        answer_path=None,
        timeout=900,
    )
    task = arithmetic_task(grader=package, environment_requirements=requirements(image=GRADER_BASE_IMAGE))
    spec = lower(task, settings, ShellboxContext((GvisorMachineFactory(),)))
    assert spec.task_machine is not None and spec.verifier_machine is not None
    assert spec.task_machine.memory_mb == spec.verifier_machine.memory_mb == memory_mb
    assert spec.task_machine.cpus == spec.verifier_machine.cpus == 1
    assert spec.limits.verifier_timeout == SANDBOX_SCHEDULING_TIMEOUT + 900


def test_shellsim_binding_omits_host_cpu_allocation() -> None:
    policy = load_policy(Path(__file__).parents[1] / "src/taskforge/policy/defaults")
    task = arithmetic_task(environment_requirements=requirements(image=None))
    spec = lower(task, lowering_settings(policy), ShellboxContext((ShellSimMachineFactory(),)))
    assert spec.task_machine is not None and spec.task_machine.cpus is None


@pytest.mark.parametrize("tool_type", [SubmitTool, ValidateTool])
# Full S 20261108 d01.discrete.graph-analysis/06 (also cardinality-analysis/04 and optimization.formulation/04):
# a missing judge reference must return author feedback during parsing and programmatic preflight.
@pytest.mark.parametrize("defect", ["shell", "final_action", "reference", "blank_reference", "checklist"])
async def test_authored_interface_errors_return_tool_feedback(
    tool_type: type[SubmitTool] | type[ValidateTool], defect: str
) -> None:
    task = arithmetic_task(
        answer_format=FinalAction(normal_submission=PlainText()), grader=NoGrader(reason="interface preflight")
    )
    message = "final action requires at least one final tool"
    if defect == "shell":
        definition = FunctionDefinition(
            name="Bash",
            description="Run",
            parameters={
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
        )
        task = arithmetic_task(
            environment_requirements=requirements(image=None),
            interaction_tools=(definition,),
            tool_bindings={"Bash": ShellToolBinding(command_parameter="cmd")},
        )
        message = "Shell tools require exactly one required string argument and no additional properties"
    if defect in {"reference", "blank_reference", "checklist"}:
        judge = JudgeSpec(
            rubric="checklist" if defect == "checklist" else "reference",
            references=(" ",) if defect == "blank_reference" else (),
        )
        grader = ScriptGrader(argv=("true",), placement=GraderMachine(environment=requirements(image=None))).model_copy(
            update={"judge": judge}
        )
        task = arithmetic_task().model_copy(update={"grader": grader})
        message = "needs non-empty criteria" if defect == "checklist" else "needs non-empty reference answers"
    settings = LoweringSettings(machine_runtime(), rollout_limits())
    controls = (Control(Candidate("12"), RewardBand(Outcome.GRADED, 1), ControlKind.POSITIVE),)
    files = {"/task.json": task.model_dump_json().encode(), "/controls.json": CONTROLS.dump_json(controls)}

    async def read(event: ReadFile) -> bytes:
        return files[str(event.path)]

    ctx = Context(log=EventLog())
    ctx.handle(ReadFile, read)
    gate = partial(submit_gate, settings=settings, machines=ShellboxContext())
    tool = tool_type(gate, "/task.json", "/controls.json")
    result = await tool(ctx, {})
    assert isinstance(result, ToolResult) and message in result.content
    await ctx.drain()


@pytest.mark.parametrize(
    ("input_path", "artifact_source", "worker_path", "expected"),
    [
        ("/workspace/data.txt", "/workspace", "workspace/data.txt", set()),
        (
            "/app/data.txt",
            "/workspace",
            "workspace/data.txt",
            {"workspace_prompt_outside_worker_root", "workspace_input_not_staged"},
        ),
        (
            "/workspace/data.txt",
            "/workspace/results",
            "workspace/data.txt",
            {"workspace_artifact_must_cover_worker_root"},
        ),
        ("/workspace/data.txt", "/workspace", None, {"workspace_input_not_staged"}),
        ("/workspace/data.txt", "/workspace", "data.txt", {"workspace_input_not_staged"}),
        ("data.txt", "/workspace", "workspace/data.txt", {"workspace_input_not_staged"}),
    ],
)
def test_workspace_quality_matches_the_prompt_inputs_and_artifact_source(
    input_path: str, artifact_source: str, worker_path: str | None, expected: set[str]
) -> None:
    placement = GraderMachine(
        environment=requirements(image=GRADER_BASE_IMAGE, workdir="/workspace/results"),
        artifacts=(VerifierArtifact(source=artifact_source, target="/workspace/results", kind=ArtifactKind.DIRECTORY),),
    )
    worker = (inline_resource(worker_path, b"seed"),) if worker_path is not None else ()
    task = arithmetic_task(
        context=ConversationInput(
            events=(TextMessage(role="user", content=f"Read {input_path} and write /workspace/result.json."),)
        ),
        environment_requirements=EnvironmentRequirements(working_directory="/workspace", network=NetworkPolicy.DENY),
        labels={"workspace_inputs": json.dumps([input_path])},
        resources=ResourceGroups(worker=worker, oracle=(inline_resource("solution/oracle.sh", b"exit 0"),)),
        grader=verifyit_package(WorkspaceStateSpec(workspace="/workspace/results"), placement=placement).grader,
        answer_type=AnswerType.WORKSPACE_STATE,
    )
    findings = grader_contract_findings(task, QualityProfile.WORKSPACE_STATE)
    assert {finding.rule for finding in findings} == expected


@pytest.mark.parametrize(
    "spec, resources, finding",
    [
        (MathSpec("4"), ResourceGroups(), "math_conflicting_boxes"),
        (JudgeSpec(references=("4",), model="fixed-endpoint"), ResourceGroups(), "verifyit_judge_uses_counterpart"),
        (
            JudgeSpec(references=("4",)),
            ResourceGroups(verifier=(inline_resource("grader.py", b"print(1)"),)),
            "verifyit_judge_has_executable_resources",
        ),
    ],
)
def test_verifyit_policy_rejects_noncompliant_drafts_before_lowering(
    spec: JudgeSpec | MathSpec, resources: ResourceGroups, finding: str
) -> None:
    task = arithmetic_task(grader=verifyit_package(spec).grader, resources=resources)
    settings = LoweringSettings(machine_runtime(), rollout_limits(), verifyit_modes=("math", "judge"))
    with pytest.raises(InvalidTaskSpec, match=finding):
        lower(task, settings, ShellboxContext())
