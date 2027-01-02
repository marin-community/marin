# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Construct conversation and shell workspace tasks with packaged graders."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import PurePosixPath
from typing import Any

from shellbox.image import TaskResource
from verifyit.spec import PytestSpec, Spec

from taskcompendium.convert.answers import evidence_resource
from taskcompendium.grader import GraderPackage, verifyit_package
from taskcompendium.models import (
    AnswerType,
    BaseAnswerFormat,
    ConversationEvent,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    PlainText,
    ResourceGroups,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.models import RawRow

SHELL_CAPABILITIES = ("shell", "filesystem")


def shell_environment(environment: EnvironmentRequirements) -> EnvironmentRequirements:
    """Add the shell contract while retaining the required software and workspace."""
    return environment.model_copy(
        update={
            "capabilities": tuple(dict.fromkeys((*environment.capabilities, *SHELL_CAPABILITIES))),
        }
    )


def _pytest_candidate_modules(spec: PytestSpec, output_paths: tuple[str, ...]) -> tuple[str, ...]:
    workspace = PurePosixPath(spec.workspace)
    modules = dict.fromkeys(spec.candidate_modules)
    for output in map(PurePosixPath, output_paths):
        if not output.is_relative_to(workspace):
            continue
        relative = output.relative_to(workspace)
        if relative.suffix != ".py":
            continue
        parts = relative.with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1] or (workspace.name,)
        if all(part.isidentifier() for part in parts):
            modules[".".join(parts)] = None
    return tuple(modules)


def workspace_task(
    row: RawRow,
    *,
    instruction: str,
    spec: Spec | None = None,
    package: GraderPackage | None = None,
    environment: EnvironmentRequirements,
    grader_environment: EnvironmentRequirements | None = None,
    output_paths: tuple[str, ...],
    verifier: tuple[TaskResource, ...] = (),
    worker: tuple[TaskResource, ...] = (),
    oracle: tuple[TaskResource, ...] = (),
    tags: tuple[str, ...] = (),
) -> TaskSpec:
    """A shell task in the declared environment whose ``spec`` or ``package`` grades the declared files and directories.

    The grader runs in a fresh machine of ``grader_environment`` (or ``package``'s declared placement). ``verifier``
    files are installed under ``/tests`` for the grader only; ``worker`` files are mounted for the agent and ``oracle``
    files for the grader controls.
    """
    if (spec is None) == (package is None):
        raise ValueError("workspace_task requires exactly one of spec or package")
    if spec is not None:
        if grader_environment is None:
            raise ValueError("workspace_task with spec requires grader_environment")
        if isinstance(spec, PytestSpec):
            spec = replace(spec, candidate_modules=_pytest_candidate_modules(spec, output_paths))
        resolved_package = verifyit_package(spec, verifier, placement=GraderMachine(environment=grader_environment))
        verifier_resources = resolved_package.resources
    else:
        assert package is not None
        resolved_package = package
        verifier_resources = (*package.resources, *verifier)
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=instruction),)),
        environment_requirements=shell_environment(environment),
        resources=ResourceGroups(worker=worker, oracle=oracle, verifier=verifier_resources),
        output_paths=output_paths,
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        grader=resolved_package.grader,
        tags=tags,
    )


def conversation_task(
    row: RawRow,
    *,
    events: Sequence[ConversationEvent],
    package: GraderPackage,
    evidence: Mapping[str, Any] | None = None,
    answer_format: BaseAnswerFormat | None = None,
) -> TaskSpec:
    """A task whose plain-text reply to ``events`` the packaged grader scores.

    ``evidence`` is source material kept beside the grader for review, never shown to the solver.
    ``answer_format`` defaults to ``PlainText``; a source whose own text states the answer contract
    passes ``StatedFormat`` so the runtime appends no competing instruction.
    """
    verifier = (*package.resources, *((evidence_resource(evidence),) if evidence else ()))
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=tuple(events)),
        environment_requirements=EnvironmentRequirements(),
        resources=ResourceGroups(verifier=verifier),
        answer_type=AnswerType.TEXT,
        answer_format=answer_format or PlainText(),
        grader=package.grader,
    )
