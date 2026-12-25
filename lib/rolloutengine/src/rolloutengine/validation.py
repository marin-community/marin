# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reject a spec that no harness can run, before an attempt acquires resources."""

from shellbox.context import ShellboxContext
from shellbox.machine import MachineCapability
from shellbox.requirements import machine_spec, resource_capabilities
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    AnswerType,
    EnvironmentRequirements,
    GraderMachine,
    NoGrader,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    grader_collects_task_machine,
    grades_in_agent_machine,
    grades_with_judge,
)
from taskcompendium.runtime.grading import required_verifier_capabilities

from rolloutengine.grading import judge_connection
from rolloutengine.models import (
    DESKTOP_ACTION_INTERFACE,
    DESKTOP_INTERACTION_MODE,
    INTERACTION_MODE_LABEL,
    TaskRolloutSpec,
)

WORKSPACE_ANSWERS = frozenset({AnswerType.FILE, AnswerType.STATE, AnswerType.WORKSPACE_STATE})


def task_requires_image_observations(task: TaskSpec) -> bool:
    """Whether the task's tool contract produces image observations the model must receive."""
    if task.labels.get(INTERACTION_MODE_LABEL) == DESKTOP_INTERACTION_MODE:
        return True
    return any(
        requirement.action_interface == DESKTOP_ACTION_INTERFACE
        for requirement in task.environment_requirements.tool_providers.values()
    )


def task_requires_image_transport(task: TaskSpec) -> bool:
    """Whether any image reaches the model: a tool provider's observations or a context image input."""
    if task_requires_image_observations(task):
        return True
    return any(isinstance(event, TextMessage) and event.image_inputs for event in task.context.events)


def task_machine_reason(task: TaskSpec) -> str | None:
    """Why ``task`` runs only with a task machine, or ``None`` when it runs without one.

    Tool providers run on the host, so they do not need a machine. A workspace answer needs one only
    when the engine grades it: nothing reads a ``NoGrader`` task's workspace.
    """
    grader = task.grader
    if task.environment_requirements.model_copy(update={"tool_providers": {}}) != EnvironmentRequirements():
        return "Environment requirements need a selected machine"
    if task.resources.all + task.resources.worker:
        return "Task resources require a task machine"
    if task.tool_bindings:
        return "A shell binding requires a task machine"
    if task.output_paths:
        return "Output paths require a task machine"
    if not isinstance(grader, NoGrader) and task.answer_type in WORKSPACE_ANSWERS:
        return "Workspace tasks require a task machine"
    if grader_collects_task_machine(grader):
        return "Artifact grading requires a task machine"
    if grades_in_agent_machine(grader):
        return "Grading in the agent's machine requires a task machine"
    return None


def agent_verifier_capabilities(task: TaskSpec) -> MachineCapability:
    """Return the capabilities to install verifier resources in the agent machine."""
    if grades_in_agent_machine(task.grader):
        return resource_capabilities(task.resources.verifier)
    return MachineCapability.NONE


def validate_spec(
    spec: TaskRolloutSpec,
    machines: ShellboxContext,
    *,
    required_capabilities: MachineCapability = MachineCapability.NONE,
) -> None:
    """Check the machine selections against the task's environments, resources, and grader."""
    task = spec.task
    grader = task.grader
    judge = grades_with_judge(grader)
    host_judge = judge and isinstance(grader, VerifyitGrader)
    placement = None if isinstance(grader, NoGrader) or host_judge else grader.placement
    grader_environment = placement.environment if isinstance(placement, GraderMachine) else None
    if judge:
        judge_connection(spec)
        if task.answer_type not in CONVERSATION_ANSWERS | {AnswerType.FILE}:
            raise NotImplementedError(
                f"The engine grades a judge only on a conversation or file answer, not {task.answer_type}"
            )
    if task.answer_type == AnswerType.STATE and not isinstance(grader, NoGrader):
        raise NotImplementedError("The engine does not capture a state answer, so it cannot grade one")
    if grader_environment is not None and spec.verifier_machine is None:
        raise ValueError("A grader with an environment requires a verifier machine")
    if grader_environment is None and spec.verifier_machine is not None:
        raise ValueError("The task's grader does not use a verifier machine")
    if required_capabilities and spec.task_machine is None:
        raise ValueError("The harness requires a task machine")
    if spec.task_machine is not None:
        machines.check(
            machine_spec(
                task.environment_requirements,
                spec.task_machine,
                required_capabilities=required_capabilities | agent_verifier_capabilities(task),
                resources=task.resources.all + task.resources.worker,
            )
        )
    if grader_environment is not None:
        machines.check(
            machine_spec(
                grader_environment,
                spec.verifier_machine,
                required_capabilities=required_verifier_capabilities(task),
            )
        )
    if spec.task_machine is None and (reason := task_machine_reason(task)) is not None:
        raise ValueError(reason)
