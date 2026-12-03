# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reject a spec that no harness can run, before an attempt acquires resources."""

from shellbox.context import ShellboxContext
from shellbox.machine import CommandSemantics, MachineCapability
from shellbox.requirements import machine_spec
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    AgentMachine,
    AnswerType,
    EnvironmentRequirements,
    GraderMachine,
    NoGrader,
    ScriptGrader,
    TaskSpec,
    VerifyitGrader,
    grades_with_judge,
)
from taskcompendium.runtime.grading import required_verifier_capabilities

from rolloutengine.grading import judge_connection
from rolloutengine.models import TaskRolloutSpec

WORKSPACE_ANSWERS = frozenset({AnswerType.FILE, AnswerType.STATE, AnswerType.WORKSPACE_STATE})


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
    placement = None if isinstance(grader, NoGrader) else grader.placement
    if isinstance(placement, GraderMachine) and (placement.collect or placement.artifacts):
        return "Artifact grading requires a task machine"
    if isinstance(placement, AgentMachine):
        return "Grading in the agent's machine requires a task machine"
    return None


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
    task_resources = task.resources.all + task.resources.worker
    staged = task.resources.verifier if isinstance(placement, AgentMachine) else ()
    if required_capabilities and spec.task_machine is None:
        raise ValueError("The harness requires a task machine")
    selections = [(spec.task_machine, task.environment_requirements, task_resources + staged, required_capabilities)]
    if grader_environment is not None and isinstance(grader, ScriptGrader | VerifyitGrader):
        selections.append(
            (
                spec.verifier_machine,
                grader_environment,
                task_resources + task.resources.verifier,
                required_verifier_capabilities(grader),
            )
        )
    for selection, requirements, resources, capabilities in selections:
        if selection is None:
            continue
        machines.check(machine_spec(requirements, selection, required_capabilities=capabilities))
        if requirements.command_semantics == CommandSemantics.SHELL_SIMULATOR and any(
            resource.mtime_ns is not None for resource in resources
        ):
            raise NotImplementedError("The built-in filesystem cannot preserve resource timestamps")
    if spec.task_machine is None and (reason := task_machine_reason(task)) is not None:
        raise ValueError(reason)
