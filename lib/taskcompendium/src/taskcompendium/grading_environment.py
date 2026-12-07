# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Assess whether a task's declared grader preserves the state its contract reads."""

import base64
import tomllib
from collections import Counter
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, computed_field

from taskcompendium.integrity import (
    MultiSweDeliveryContract,
    RootDeliveryContract,
    SharedIntegrityContract,
)
from taskcompendium.integrity import SharedDependencyState as SharedDependencyState
from taskcompendium.models import (
    AnswerType,
    ArtifactKind,
    InlineFile,
    NoGrader,
    ScriptGrader,
    TaskSpec,
    VerifyitGrader,
)

SHARED_INTEGRITY_MISSING = "shared_integrity_contract_missing"


class GradingEnvironmentMode(StrEnum):
    SHARED = "shared"
    SEPARATE = "separate"


class GradingEnvironmentStatus(StrEnum):
    MATCHED = "matched"
    MISMATCH = "mismatch"
    UNAVAILABLE = "unavailable"


class SharedGradingPolicy(BaseModel):
    """An explicit choice for new shared specifications; there is no dependency-state default."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    dependency_state: SharedDependencyState


class GradingEnvironmentAssessment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    required: GradingEnvironmentMode
    declared: GradingEnvironmentMode | None
    reason: str

    @computed_field
    @property
    def status(self) -> GradingEnvironmentStatus:
        if self.declared is None:
            return GradingEnvironmentStatus.UNAVAILABLE
        if self.required is GradingEnvironmentMode.SHARED and self.declared is GradingEnvironmentMode.SEPARATE:
            return GradingEnvironmentStatus.MISMATCH
        return GradingEnvironmentStatus.MATCHED


def _verifier_documents(task: TaskSpec) -> dict[str, dict]:
    documents = {}
    for resource in task.resources.verifier:
        if resource.path not in {"task.toml", "verifier.toml", "taskcompendium-verifier.toml"}:
            continue
        if not isinstance(resource.source, InlineFile):
            raise ValueError(f"Grading assessment requires the declared configuration bytes: {resource.path}")
        documents[resource.path] = tomllib.loads(base64.b64decode(resource.source.content_base64).decode())
    return documents


def assess_grading_environment(task: TaskSpec) -> GradingEnvironmentAssessment:
    """Derive the required state boundary from the task, independently of catalog declarations.

    A SHARED result establishes the container boundary. Its explicit dependency-state
    policy and anti-tampering implementation still need qualification.
    """
    documents = _verifier_documents(task)
    native = isinstance(task.grader, NoGrader) and "task.toml" in documents
    declared = GradingEnvironmentMode.SEPARATE
    if native:
        verifier = documents["task.toml"].get("verifier", {})
        declared = GradingEnvironmentMode(
            verifier.get("environment_mode") or ("separate" if verifier.get("environment") is not None else "shared")
        )
    elif isinstance(task.grader, NoGrader):
        if not isinstance(task.integrity_contract, (RootDeliveryContract, MultiSweDeliveryContract)):
            return GradingEnvironmentAssessment(
                required=GradingEnvironmentMode.SEPARATE, declared=None, reason="No executable grader is declared"
            )

    # A delivery contract (root delivery, multi-SWE) or the shared-source
    # contract declares the SHARED boundary itself, whatever the grader kind:
    # grading reads the agent's mutated workspace in the agent's environment —
    # through delivered verifier material, or through the shared runner's
    # protected, image-enforced grading identities.
    if isinstance(task.integrity_contract, (RootDeliveryContract, MultiSweDeliveryContract, SharedIntegrityContract)):
        return GradingEnvironmentAssessment(
            required=GradingEnvironmentMode.SHARED,
            declared=GradingEnvironmentMode.SHARED,
            reason="The integrity contract grades the agent's mutated workspace in the agent's environment",
        )

    grader = task.grader
    if isinstance(grader, ScriptGrader) and (grader.collect or grader.artifacts):
        return GradingEnvironmentAssessment(
            required=GradingEnvironmentMode.SEPARATE,
            declared=declared,
            reason="The script grader consumes declared collected inputs in its separate verifier environment",
        )
    repository = (
        task.answer_type is AnswerType.WORKSPACE_STATE
        or "git_repository" in task.environment_requirements.capabilities
        or (
            isinstance(grader, ScriptGrader)
            and any(artifact.kind is ArtifactKind.DIRECTORY for artifact in grader.artifacts)
        )
    )
    if repository:
        return GradingEnvironmentAssessment(
            required=GradingEnvironmentMode.SHARED,
            declared=declared,
            reason="Repository or workspace-state grading reads state the agent can mutate",
        )
    mode = (
        grader.mode
        if isinstance(grader, VerifyitGrader)
        else next(
            (document["mode"] for name, document in documents.items() if name != "task.toml" and "mode" in document),
            None,
        )
    )
    if mode == "stdio":
        return GradingEnvironmentAssessment(
            required=GradingEnvironmentMode.SEPARATE,
            declared=declared,
            reason="Stdio grading reads the submitted program and its stdout in the declared verifier environment",
        )
    if native:
        # Native task.toml verifiers grade against the agent's live workspace; the
        # Harbor runtime delivers them through the root-delivery contract. TaskSpec
        # script graders always grade the staged captured files in their own
        # verifier environment, so their boundary is never SHARED.
        return GradingEnvironmentAssessment(
            required=GradingEnvironmentMode.SHARED,
            declared=declared,
            reason="The opaque workspace verifier does not declare a file-only grading boundary",
        )
    return GradingEnvironmentAssessment(
        required=GradingEnvironmentMode.SEPARATE,
        declared=declared,
        reason="The typed grader reads the declared submitted answer or captured files in its own environment",
    )


def count_grading_environment(counts: Counter[str], assessment: dict | None) -> None:
    """Count assessed rows and each required mode, declared mode, status and reason."""
    if assessment is None:
        return
    counts["assessed_tasks"] += 1
    for field in ("required", "declared", "status", "reason"):
        counts[f"{field}:{assessment[field] or 'unavailable'}"] += 1


def shared_integrity_issue(task: TaskSpec) -> str | None:
    """Return the admission failure when SHARED state has no typed integrity contract."""
    assessment = assess_grading_environment(task)
    if assessment.required is GradingEnvironmentMode.SHARED and task.integrity_contract is None:
        return SHARED_INTEGRITY_MISSING
    return None


def grading_environment_census(counts: Counter[str]) -> dict:
    return {
        "assessed_tasks": counts["assessed_tasks"],
        **{
            f"{field}_counts": {
                key.removeprefix(field + ":"): count for key, count in counts.items() if key.startswith(field + ":")
            }
            for field in ("required", "declared", "status", "reason")
        },
    }
