# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from functools import partial
from pathlib import Path

import pytest
from lib.taskforge.tests.stage_fakes import OTHER_IMAGE, SWE_IMAGE, AvailableFactory
from rolloutengine.machines import _machine_spec
from rolloutengine.test_support import arithmetic_task, machine_runtime, rollout_limits
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import Backend
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    CommandSemantics,
    EnvironmentRequirements,
    FinalAction,
    FunctionDefinition,
    GraderMachine,
    NoGrader,
    PlainText,
    ScriptGrader,
    ShellToolBinding,
    StdoutReward,
    TaskSpec,
)
from verifyit.spec import JudgeSpec

from taskforge.effects.context import Context
from taskforge.effects.log import EventLog
from taskforge.harness.protocol import ToolResult
from taskforge.harness.tools.submit import SubmitTool
from taskforge.harness.tools.validate import ValidateTool
from taskforge.lowering import (
    GRADING_MACHINE,
    InvalidTaskSpec,
    LoweringSettings,
    lower_with_settings,
    lowering_settings,
    requirements,
)
from taskforge.model.controls import CONTROLS, Candidate, Control, ControlKind, RewardBand
from taskforge.model.proposal import TaskProposal
from taskforge.model.workpiece import Generated, Repaired, Submission
from taskforge.policy import GRADER_BASE_IMAGE, load_policy, resolution_lines
from taskforge.resources.env import ReadFile
from taskforge.resources.sandbox.factories import SANDBOX_SCHEDULING_TIMEOUT, shellsim_factory
from taskforge.wiring import submit_gate


@pytest.mark.parametrize(
    "image",
    [
        None,
        GRADER_BASE_IMAGE,
        "registry.example.com/python@sha256:" + "a" * 64,
    ],
)
def test_grader_image_precheck_respects_available_host_factories(proposal: TaskProposal, image: str | None) -> None:
    task = arithmetic_task(
        grader=ScriptGrader(
            argv=("sh", "-c", "echo 1"),
            reward=StdoutReward(),
            placement=GraderMachine(environment=requirements(image=image)),
            answer_path=None,
            timeout=1,
        )
    )
    origin = Generated(proposal)
    settings = LoweringSettings(GRADING_MACHINE, GRADING_MACHINE, rollout_limits())
    factories = {backend.value: AvailableFactory(backend) for backend in (Backend.GVISOR, Backend.SHELLSIM)}
    if image not in (None, GRADER_BASE_IMAGE):
        with pytest.raises(ValueError, match="grader image must be") as raised:
            lower_with_settings(task, origin, settings, factories)
        assert image in str(raised.value) and GRADER_BASE_IMAGE in str(raised.value)
    else:
        lowered = lower_with_settings(task, origin, settings, factories)
        assert lowered.verifier_machine is not None
        assert lowered.verifier_machine.backend == (Backend.SHELLSIM if image is None else Backend.GVISOR)


SOURCE_GRADER_IMAGE = "ghcr.io/marin-community/source-grader@sha256:" + "d" * 64


@pytest.mark.parametrize(
    "source_task_image,source_grader_image,task_image,grader_image,refused",
    [
        (None, None, SWE_IMAGE, SWE_IMAGE, "grader image"),
        (SWE_IMAGE, SWE_IMAGE, SWE_IMAGE, SWE_IMAGE, None),
        (SWE_IMAGE, SOURCE_GRADER_IMAGE, SWE_IMAGE, SOURCE_GRADER_IMAGE, None),
        (SWE_IMAGE, SOURCE_GRADER_IMAGE, SWE_IMAGE, OTHER_IMAGE, "grader image"),
        (SWE_IMAGE, SOURCE_GRADER_IMAGE, OTHER_IMAGE, SOURCE_GRADER_IMAGE, "task image"),
        # The pinned image is admitted for a source task only when its source used it.
        (SWE_IMAGE, SWE_IMAGE, SWE_IMAGE, GRADER_BASE_IMAGE, "grader image"),
        (SWE_IMAGE, GRADER_BASE_IMAGE, SWE_IMAGE, GRADER_BASE_IMAGE, None),
    ],
)
def test_source_images_admit_only_the_source_tasks_own_images(
    proposal: TaskProposal,
    source_task_image: str | None,
    source_grader_image: str | None,
    task_image: str,
    grader_image: str,
    refused: str | None,
) -> None:
    def container_task(env_image: str, verifier_image: str) -> TaskSpec:
        return arithmetic_task(
            environment_requirements=requirements(image=env_image, workdir="/testbed"),
            grader=ScriptGrader(
                argv=("sh", "-c", "echo 1"),
                reward=StdoutReward(),
                placement=GraderMachine(environment=requirements(image=verifier_image, workdir="/testbed")),
                answer_path=None,
                timeout=1,
            ),
        )

    origin = (
        Repaired(Submission(container_task(source_task_image, source_grader_image), (), "source task"))
        if source_task_image is not None and source_grader_image is not None
        else Generated(proposal)
    )
    task = container_task(task_image, grader_image)
    settings = LoweringSettings(GRADING_MACHINE, GRADING_MACHINE, rollout_limits())
    factories = {backend.value: AvailableFactory(backend) for backend in (Backend.GVISOR, Backend.SHELLSIM)}
    if refused is not None:
        with pytest.raises(InvalidTaskSpec, match=f"{refused} must be"):
            lower_with_settings(task, origin, settings, factories)
        return
    lowered = lower_with_settings(task, origin, settings, factories)
    assert lowered.task_machine is not None and lowered.task_machine.backend == Backend.GVISOR
    assert lowered.verifier_machine is not None and lowered.verifier_machine.backend == Backend.GVISOR


@pytest.mark.parametrize("directory", [None, "/custom"])
def test_missing_workdir_resolves_before_machine_creation(proposal: TaskProposal, directory: str | None) -> None:
    declared = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=GRADER_BASE_IMAGE, working_directory=directory
    )
    policy = load_policy(Path(__file__).parents[1] / "src/taskforge/policy/defaults")
    task = arithmetic_task(environment_requirements=declared.model_copy(update={"capabilities": ("shell",)}))
    spec = lower_with_settings(
        task, Generated(proposal), lowering_settings(policy), {"gvisor": AvailableFactory(Backend.GVISOR)}
    )
    assert spec.task.environment_requirements.working_directory == (directory or "/workspace")
    assert spec.task_machine is not None
    with _machine_spec(spec.task.environment_requirements, spec.task_machine) as runtime:
        assert runtime.workdir == (directory or "/workspace")
    with _machine_spec(declared, machine_runtime(backend="gvisor")) as runtime:
        assert runtime.workdir == (directory or "")


def test_policy_memory_and_actual_grader_timeout_reach_both_machine_specs(proposal: TaskProposal) -> None:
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
    spec = lower_with_settings(task, Generated(proposal), settings, {"gvisor": AvailableFactory(Backend.GVISOR)})
    assert spec.task_machine is not None and spec.verifier_machine is not None
    assert spec.task_machine.memory_mb == spec.verifier_machine.memory_mb == memory_mb
    assert spec.task_machine.cpus == spec.verifier_machine.cpus == 1
    assert spec.limits.verifier_timeout == SANDBOX_SCHEDULING_TIMEOUT + 900


def test_shellsim_binding_omits_host_cpu_allocation(proposal: TaskProposal) -> None:
    policy = load_policy(Path(__file__).parents[1] / "src/taskforge/policy/defaults")
    task = arithmetic_task(environment_requirements=requirements(image=None))
    spec = lower_with_settings(
        task, Generated(proposal), lowering_settings(policy), {"shellsim": ShellSimMachineFactory()}
    )
    assert spec.task_machine is not None and spec.task_machine.cpus is None


@pytest.mark.parametrize("tool_type", [SubmitTool, ValidateTool])
# Full S 20261108 d01.discrete.graph-analysis/06 (also cardinality-analysis/04 and optimization.formulation/04):
# a missing judge reference must return author feedback during parsing and programmatic preflight.
@pytest.mark.parametrize("defect", ["shell", "final_action", "reference", "blank_reference", "checklist"])
async def test_authored_interface_errors_return_tool_feedback(
    proposal: TaskProposal, tool_type: type[SubmitTool] | type[ValidateTool], defect: str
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
    origin = Generated(proposal)
    settings = LoweringSettings(GRADING_MACHINE, GRADING_MACHINE, rollout_limits())
    factories = {"shellsim": AvailableFactory(Backend.SHELLSIM)}
    with pytest.raises(InvalidTaskSpec, match=message):
        lower_with_settings(task, origin, settings, factories)
    controls = (Control(Candidate("12"), RewardBand(Outcome.GRADED, 1), ControlKind.POSITIVE),)
    files = {"/task.json": task.model_dump_json().encode(), "/controls.json": CONTROLS.dump_json(controls)}

    async def read(event: ReadFile) -> bytes:
        return files[str(event.path)]

    ctx = Context(log=EventLog())
    ctx.handle(ReadFile, read)
    tool = tool_type(
        partial(submit_gate, origin=origin, settings=settings, factories=factories), "/task.json", "/controls.json"
    )
    result = await tool(ctx, {})
    assert isinstance(result, ToolResult) and message in result.content
    await ctx.drain()


def test_shellsim_output_budget_is_declared_and_resolved_without_changing_shared_default() -> None:
    declared = load_policy(Path(__file__).parents[1] / "src/taskforge/policy/defaults")
    resolved = declared.overlaid({"sandbox.output_budget_mb": 512})
    assert "POLICY sandbox.output_budget_mb declared=1024 resolved=512" in resolution_lines(declared, resolved)
    factory = shellsim_factory(output_budget_mb=resolved.setting("sandbox.output_budget_mb", int))
    assert isinstance(factory, ShellSimMachineFactory)
    assert factory.output == 512 * 1024 * 1024
    assert ShellSimMachineFactory().output == 128 * 1024 * 1024
