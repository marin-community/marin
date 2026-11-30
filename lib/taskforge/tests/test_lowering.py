# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, override

import pytest
from rolloutengine.machines import _machine_spec
from rolloutengine.models import LENGTH_STOP_REASON, TraceMode
from rolloutengine.test_support import arithmetic_task, machine_runtime, rollout_limits
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import Backend, ExecutionRequirements, Machine, MachineFactory, MachineSpec
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    CommandSemantics,
    EnvironmentRequirements,
    FinalAction,
    FunctionDefinition,
    NoGrader,
    PlainText,
    ScriptGrader,
    ShellToolBinding,
    StdoutReward,
)
from verifyit.spec import JudgeSpec

from taskforge.effects.context import Context
from taskforge.harness.protocol import ToolResult
from taskforge.harness.tools.submit import SubmitTool
from taskforge.llm.client import CONFIRMATION_INTERVAL, ModelClient, Progress, RetryPolicy
from taskforge.lowering import (
    GRADING_MACHINE,
    SANDBOX_SCHEDULING_TIMEOUT,
    InvalidTaskSpec,
    LoweringSettings,
    lower_with_settings,
    lowering_settings,
    requirements,
    rollout_engine,
    shellsim_factory,
)
from taskforge.models import CONTROLS, Candidate, Completion, Control, ControlKind, FinishReason, RewardBand
from taskforge.policy import DEFAULT_POLICY, GRADER_BASE_IMAGE
from taskforge.resources.env import ReadFile
from taskforge.test_support import VirtualClock
from taskforge.wiring import policy_sampling, solver_turn, submit_gate


@dataclass(frozen=True, slots=True)
class AvailableFactory(MachineFactory):
    backend: Backend

    @override
    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        """Factory supports this fixture without starting a machine."""

    @override
    async def create(self, spec: MachineSpec) -> Machine:
        raise AssertionError("Lowering must not create a machine")


@pytest.mark.parametrize("image", [None, GRADER_BASE_IMAGE, "registry.example.com/python@sha256:" + "a" * 64])
def test_grader_image_precheck_respects_available_host_factories(image: str | None) -> None:
    task = arithmetic_task(
        grader=ScriptGrader(
            argv=("sh", "-c", "echo 1"),
            reward=StdoutReward(),
            environment=requirements(image=image),
            answer_path=None,
            timeout=1,
        )
    )
    settings = LoweringSettings(GRADING_MACHINE, GRADING_MACHINE, rollout_limits())
    factories = {backend.value: AvailableFactory(backend) for backend in (Backend.GVISOR, Backend.SHELLSIM)}
    if image not in (None, GRADER_BASE_IMAGE):
        with pytest.raises(ValueError, match="grader image must be") as raised:
            lower_with_settings(task, settings, factories)
        assert image in str(raised.value) and GRADER_BASE_IMAGE in str(raised.value)
    else:
        lowered = lower_with_settings(task, settings, factories)
        assert lowered.verifier_machine is not None
        assert lowered.verifier_machine.backend == (Backend.SHELLSIM if image is None else Backend.GVISOR)


@pytest.mark.parametrize("directory", [None, "/custom"])
def test_missing_workdir_resolves_before_machine_creation(directory: str | None) -> None:
    declared = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=GRADER_BASE_IMAGE, working_directory=directory
    )
    task = arithmetic_task(environment_requirements=declared.model_copy(update={"capabilities": ("shell",)}))
    spec = lower_with_settings(task, lowering_settings(DEFAULT_POLICY), {"gvisor": AvailableFactory(Backend.GVISOR)})
    assert spec.task.environment_requirements.working_directory == (directory or "/workspace")
    assert spec.task_machine is not None
    assert _machine_spec(spec.task.environment_requirements, spec.task_machine).workdir == (directory or "/workspace")
    assert _machine_spec(declared, machine_runtime(backend="gvisor")).workdir == (directory or "")


def test_policy_memory_and_actual_grader_timeout_reach_both_machine_specs() -> None:
    memory_mb = 16384
    policy = DEFAULT_POLICY.overlaid({"sandbox.memory_mb": memory_mb})
    settings = lowering_settings(policy)
    package = ScriptGrader(
        argv=("true",),
        reward=StdoutReward(),
        environment=requirements(image=GRADER_BASE_IMAGE),
        answer_path=None,
        timeout=900,
    )
    task = arithmetic_task(grader=package, environment_requirements=requirements(image=GRADER_BASE_IMAGE))
    spec = lower_with_settings(task, settings, {"gvisor": AvailableFactory(Backend.GVISOR)})
    assert spec.task_machine is not None and spec.verifier_machine is not None
    assert spec.task_machine.memory_mb == spec.verifier_machine.memory_mb == memory_mb
    assert spec.task_machine.cpus == spec.verifier_machine.cpus == 1
    assert spec.limits.verifier_timeout == SANDBOX_SCHEDULING_TIMEOUT + 900


def test_shellsim_binding_omits_host_cpu_allocation() -> None:
    task = arithmetic_task(environment_requirements=requirements(image=None))
    spec = lower_with_settings(task, lowering_settings(DEFAULT_POLICY), {"shellsim": ShellSimMachineFactory()})
    assert spec.task_machine is not None and spec.task_machine.cpus is None


@pytest.mark.parametrize("defect", ["shell", "final_action", "reference", "blank_reference", "checklist"])
async def test_authored_interface_errors_return_tool_feedback(defect: str) -> None:
    task = arithmetic_task(
        answer_format=FinalAction(normal_submission=PlainText()), grader=NoGrader(reason="interface preflight")
    )
    message = "final action requires at least one final tool"
    if defect == "shell":
        definition = FunctionDefinition(
            name="Bash",
            description="Run",
            parameters={"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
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
        grader = ScriptGrader(argv=("true",), environment=requirements(image=None)).model_copy(update={"judge": judge})
        task = arithmetic_task().model_copy(update={"grader": grader})
        message = "needs non-empty criteria" if defect == "checklist" else "needs non-empty reference answers"
    settings = LoweringSettings(GRADING_MACHINE, GRADING_MACHINE, rollout_limits())
    factories = {"shellsim": AvailableFactory(Backend.SHELLSIM)}
    with pytest.raises(InvalidTaskSpec, match=message):
        lower_with_settings(task, settings, factories)
    controls = (Control(Candidate("12"), RewardBand(Outcome.GRADED, 1), ControlKind.POSITIVE),)
    files = {"/task.json": task.model_dump_json().encode(), "/controls.json": CONTROLS.dump_json(controls)}

    async def read(event: ReadFile) -> bytes:
        return files[str(event.path)]

    ctx = Context()
    ctx.handle(ReadFile, read)
    tool = SubmitTool(partial(submit_gate, settings=settings, factories=factories), "/task.json", "/controls.json")
    result = await tool(ctx, "{}")
    assert isinstance(result, ToolResult) and message in result.content
    await ctx.drain()


async def test_generation_timed_out_settles_as_length_through_rollout_engine() -> None:
    spec = lower_with_settings(arithmetic_task(), lowering_settings(DEFAULT_POLICY), {}).model_copy(
        update={"trace": TraceMode.MESSAGES}
    )
    assert spec.limits.model_turn_timeout is None
    clock = VirtualClock()

    class _SlowProvider:
        model = "glm-5.3"

        async def stream(self, body: Mapping[str, Any], progress: Progress) -> Completion:
            del body
            for step in (0.0, 10.0, CONFIRMATION_INTERVAL):
                clock.now += step
                progress.on_chunk({"choices": [{"delta": {"content": "x"}}]})
            return Completion("xxx", (), FinishReason.STOP)

        async def no_workers(self) -> bool:
            return False

    client = ModelClient(
        _SlowProvider(), RetryPolicy(60.0, 1.0, 5.0, 2.0, time_limit=5.0), role="solver", clock=clock, sleep=clock.sleep
    )
    model = partial(solver_turn, client, policy_sampling(DEFAULT_POLICY))
    graded = await rollout_engine({}, command_timeout=None).run_task(spec, model, run_id="t0")
    assert graded.rollout.stop_reason == LENGTH_STOP_REASON


def test_shellsim_output_budget_is_declared_and_resolved_without_changing_shared_default() -> None:
    resolved = DEFAULT_POLICY.overlaid({"sandbox.output_budget_mb": 512})
    factory = shellsim_factory(output_budget_mb=resolved.settings.sandbox.output_budget_mb)
    assert isinstance(factory, ShellSimMachineFactory)
    assert factory.output == 512 * 1024 * 1024
    assert ShellSimMachineFactory().output == 128 * 1024 * 1024
