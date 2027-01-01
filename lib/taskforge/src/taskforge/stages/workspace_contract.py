# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the worker paths, private verifier resources, and control rewards for workspace tasks."""

import json
import re
from pathlib import PurePosixPath

from shellbox.machine import NetworkPolicy
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    WORKSPACE_STATE_ROOTS,
    ArtifactKind,
    GraderMachine,
    MissingArtifactPolicy,
    ResourceGroups,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    verifyit_spec,
)
from taskcompendium.runtime.resources import resource_bytes
from verifyit.grade import InvalidTask
from verifyit.modes.grade_workspace_state import read_assertions
from verifyit.spec import Mode, WorkspaceStateSpec

from taskforge.model.controls import Control
from taskforge.model.quality import QualityFinding
from taskforge.resources.grading import WORKSPACE_ORACLE_PATH

WORKSPACE_INPUTS = "workspace_inputs"
WORKSPACE_PATH = re.compile(r"(?<![/\w])/(?:app|workspace)(?:/[\w.-]+)*")
PROMPT_INPUT = re.compile(
    r"\b(?:read|load|input(?: file| directory)?(?: is| at)?|provided (?:file|directory))\s+"
    r"[\x60'\" ]*(/(?:app|workspace)(?:/[\w.-]+)+)",
    re.IGNORECASE,
)


def declared_workspace_inputs(task: TaskSpec) -> tuple[PurePosixPath, ...] | None:
    """Read the author-supplied input paths used by the workspace contract."""
    try:
        declared = json.loads(task.labels.get(WORKSPACE_INPUTS, "null"))
    except json.JSONDecodeError:
        return None
    if not isinstance(declared, list) or any(not isinstance(path, str) for path in declared):
        return None
    return tuple(PurePosixPath(path) for path in declared)


def place_workspace_inputs(task: TaskSpec) -> TaskSpec:
    """Place exact worker-relative fixture paths at their declared workspace locations."""
    grader = task.grader
    base = task.environment_requirements.working_directory
    if (
        not isinstance(grader, VerifyitGrader)
        or grader.mode != Mode.WORKSPACE_STATE
        or base not in WORKSPACE_STATE_ROOTS
    ):
        return task
    assert base is not None
    declared = declared_workspace_inputs(task)
    if not declared:
        return task
    root = PurePosixPath(base)
    staged = {PurePosixPath("/") / file.path for file in (*task.resources.all, *task.resources.worker)}
    misplaced = {}
    for path in declared:
        if root == path or not path.is_relative_to(root) or ".." in path.parts:
            continue
        relative = path.relative_to(root)
        if PurePosixPath("/") / relative in declared or any(file.is_relative_to(path) for file in staged):
            continue
        misplaced[str(relative)] = str(path.relative_to("/"))
    worker = tuple(
        resource.model_copy(update={"path": misplaced[resource.path]}) if resource.path in misplaced else resource
        for resource in task.resources.worker
    )
    if worker == task.resources.worker:
        return task
    resources = ResourceGroups(
        all=task.resources.all, worker=worker, oracle=task.resources.oracle, verifier=task.resources.verifier
    )
    return task.model_copy(update={"resources": resources})


def workspace_control_findings(task: TaskSpec, controls: tuple[Control, ...]) -> tuple[QualityFinding, ...]:
    """Reject authored expectations that neither binary workspace reward can meet."""
    if not isinstance(task.grader, VerifyitGrader) or task.grader.mode != Mode.WORKSPACE_STATE:
        return ()
    return tuple(
        QualityFinding("workspace_control_requires_binary_reward", f"controls[{index}].expected")
        for index, control in enumerate(controls)
        if control.expected.status is Outcome.GRADED
        and not any(control.expected.met_by(GradeResult(Outcome.GRADED, reward)) for reward in (0.0, 1.0))
    )


def workspace_contract_findings(task: TaskSpec) -> tuple[QualityFinding, ...]:
    """Require one worker root, staged inputs, and a fresh artifact-based grader."""
    grader = task.grader
    if not isinstance(grader, VerifyitGrader) or grader.mode != Mode.WORKSPACE_STATE:
        return ()
    spec = verifyit_spec(grader)
    assert isinstance(spec, WorkspaceStateSpec)
    environment, placement = task.environment_requirements, grader.placement
    base = environment.working_directory
    if base is None or base not in WORKSPACE_STATE_ROOTS:
        return (QualityFinding("workspace_requires_explicit_root", "environment_requirements.working_directory"),)
    if (
        environment.network != NetworkPolicy.DENY
        or environment.environment_variables
        or not isinstance(placement, GraderMachine)
        or placement.collect
    ):
        return (QualityFinding("workspace_requires_offline_artifact_placement", "grader.placement"),)

    root = PurePosixPath(base)
    findings = []
    prompts = tuple(event.content for event in task.context.events if isinstance(event, TextMessage))
    if any(
        not PurePosixPath(path).is_relative_to(root) for prompt in prompts for path in WORKSPACE_PATH.findall(prompt)
    ):
        findings.append(QualityFinding("workspace_prompt_outside_worker_root", "context"))
    if (
        len(placement.artifacts) != 1
        or placement.artifacts[0].source != base
        or placement.artifacts[0].target != spec.workspace
        or placement.artifacts[0].kind != ArtifactKind.DIRECTORY
        or placement.artifacts[0].exclude
        or placement.artifacts[0].missing != MissingArtifactPolicy.ERROR
    ):
        findings.append(QualityFinding("workspace_artifact_must_cover_worker_root", "grader.placement.artifacts"))
    if not any(resource.path == WORKSPACE_ORACLE_PATH for resource in task.resources.oracle):
        findings.append(QualityFinding("workspace_reference_solution_missing", WORKSPACE_ORACLE_PATH))

    private_files = {resource.path: resource for resource in task.resources.verifier}

    def read_private(path: PurePosixPath) -> bytes:
        resource = private_files.get(str(path))
        if resource is None:
            raise FileNotFoundError(f"missing private verifier resource {path}")
        return resource_bytes(resource)

    try:
        read_assertions(spec.manifest, read_private)
    except InvalidTask as error:
        findings.append(QualityFinding("workspace_invalid_manifest", str(error)))

    declared = declared_workspace_inputs(task)
    if declared is None:
        findings.append(QualityFinding("workspace_input_manifest_required", f"labels.{WORKSPACE_INPUTS}"))
        return tuple(findings)
    named_inputs = {PurePosixPath(path) for prompt in prompts for path in PROMPT_INPUT.findall(prompt)}
    staged = {PurePosixPath("/") / item.path for item in (*task.resources.all, *task.resources.worker)}
    for candidate in sorted(set(declared) | named_inputs):
        if (
            not candidate.is_relative_to(root)
            or ".." in candidate.parts
            or not any(resource.is_relative_to(candidate) for resource in staged)
        ):
            findings.append(QualityFinding("workspace_input_not_staged", str(candidate)))
    return tuple(findings)
