# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lower source rows and session settings into rollout specifications.

A source row carries a prompt, the private session inputs a grader or episode reads, and provenance. A
session name and its settings become the spec's harness identifier plus rollout limits. The private
inputs travel in the task's `NoGrader` contract and in one `config.json` verifier resource, so the
published task never exposes them to a solver.
"""

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, JsonValue
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.chat import chat_input
from taskcompendium.grader import GRADER_CONFIG_PATH, grader_config
from taskcompendium.models import (
    SUBSET_LABEL,
    AnswerType,
    EnvironmentRequirements,
    NoGrader,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
)
from taskcompendium.runtime.resources import inline_resource
from taskcompendium.runtime.shell import ShellToolConfig

from rolloutengine.harness.shell import SHELLBOX_HARNESS, encode_shell_harness
from rolloutengine.models import RolloutLimits, TaskRolloutSpec, TraceMode


class SessionParameters(BaseModel):
    """The private inputs one task session reads from its own task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    extras: dict[str, JsonValue]
    config: dict[str, JsonValue]


def session_parameters(task: TaskSpec) -> SessionParameters:
    return SessionParameters.model_validate(grader_config(task))


def source_task(
    prompt: list[dict[str, Any]],
    extras: dict[str, Any],
    config: dict[str, Any],
    source: Source,
    *,
    grading_reason: str,
    environment: EnvironmentRequirements | None = None,
) -> TaskSpec:
    """Preserve source semantics without selecting a session or machine backend.

    ``grading_reason`` is the published explanation of why the task carries no grader of its own; it is
    part of the task's identity, so a caller must keep the wording stable across rebuilds.
    """
    parameters = SessionParameters(extras=extras, config=config)
    subset_id = extras.get(SUBSET_LABEL)
    return TaskSpec(
        id=f"{source.dataset}:{source.row}",
        context=chat_input(prompt),
        environment_requirements=EnvironmentRequirements() if environment is None else environment,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=NoGrader(reason=grading_reason, contract=parameters.model_dump()),
        resources=ResourceGroups(verifier=(inline_resource(GRADER_CONFIG_PATH, parameters.model_dump_json().encode()),)),
        source=source,
        labels={SUBSET_LABEL: subset_id} if isinstance(subset_id, str) and subset_id else {},
    )


def rollout_spec(
    task: TaskSpec,
    session: Mapping[str, Any],
    *,
    task_machine: MachineRuntimeSpec | None = None,
    verifier_machine: MachineRuntimeSpec | None = None,
) -> TaskRolloutSpec:
    """Separate harness selection from rollout limits in the published task spec."""
    settings = dict(session)
    harness = settings.pop("task_session")
    shell_tool = settings.pop("shell_tool", {})
    command_timeout = settings.pop("command_timeout", None)
    trace = TraceMode(settings.pop("trace", TraceMode.EXACT_TOKENS))
    if harness == SHELLBOX_HARNESS:
        harness = encode_shell_harness(command_timeout, ShellToolConfig.model_validate(shell_tool))
    return TaskRolloutSpec(
        task=task,
        harness=harness,
        task_machine=task_machine,
        verifier_machine=verifier_machine,
        limits=RolloutLimits.model_validate(settings),
        trace=trace,
    )
