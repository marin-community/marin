# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bindings for repairs to canonical TaskSpecs and digest-keyed control evidence."""

from collections.abc import Mapping

from shellbox.context import ShellboxContext

from taskcompendium.grading_result import GradeResult
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import GradingAttempt, TaskSpec
from taskcompendium.pipeline import dropped_verifier_verdict as verdict
from taskcompendium.pipeline import pytest_missing_submission_import as pytest_import
from taskcompendium.pipeline.dropped_verifier_verdict_job import run_dropped_verifier_verdict_repair
from taskcompendium.pipeline.pytest_missing_submission_import_job import ReviewedRepair, repair_missing_import_rows
from taskcompendium.pipeline.repair_campaign import DetectedRepair, RepairIdentity, RepairStage, RepairStepResult
from taskcompendium.pipeline.repair_records import RepairFinding, RepairReceipt, RepairStatus

ROW_KIND = "task-spec"


def task_spec_repair_identity(task: TaskSpec) -> RepairIdentity:
    return RepairIdentity(task.source, canonical_sha256(task.model_dump(mode="json")))


def _held(finding: RepairFinding, status: RepairStatus, reason: str) -> RepairStepResult[TaskSpec]:
    return RepairStepResult(RepairReceipt(finding=finding, status=status, reason=reason))


def pytest_missing_import_stage(
    empty_results: Mapping[str, GradeResult],
    reviewed: Mapping[str, ReviewedRepair],
    *,
    machines: ShellboxContext | None = None,
    memory_mb: int = 2048,
    row_timeout: float = 180,
) -> RepairStage[TaskSpec]:
    """Bind saved forced-empty grades and private review inputs by canonical task digest."""

    async def detect(task: TaskSpec) -> DetectedRepair[TaskSpec] | None:
        digest = task_spec_repair_identity(task).sha256
        empty = empty_results.get(digest)
        if empty is None:
            return None
        detected = pytest_import.detect_pytest_missing_submission_import(task, empty)
        if detected is None or detected.record is None:
            return None
        finding = detected.record

        async def verify() -> RepairStepResult[TaskSpec]:
            if machines is None:
                return _held(finding, RepairStatus.UNSUPPORTED, "missing_deployment")
            review = {task.id: reviewed[digest]} if digest in reviewed else {}
            async for audit, replacement in repair_missing_import_rows(
                {task.id: task},
                {task.id: empty},
                review,
                machines=machines,
                memory_mb=memory_mb,
                row_timeout=row_timeout,
            ):
                if "receipt" in audit:
                    return RepairStepResult(RepairReceipt.model_validate(audit["receipt"]), replacement)
                return _held(finding, RepairStatus.UNSUPPORTED, audit["status"])
            raise RuntimeError("Missing audit for the detected pytest repair")

        return DetectedRepair(finding, verify)

    return RepairStage(ROW_KIND, pytest_import.REPAIR_VERSION, detect)


def dropped_verifier_verdict_stage(
    observations: Mapping[str, verdict.RewardFileObservation],
    controls: Mapping[str, tuple[GradingAttempt, GradingAttempt]],
    *,
    machines: ShellboxContext | None = None,
    memory_mb: int = 2048,
) -> RepairStage[TaskSpec]:
    """Bind saved reward observations and (correct, incorrect) controls by canonical task digest."""

    async def detect(task: TaskSpec) -> DetectedRepair[TaskSpec] | None:
        digest = task_spec_repair_identity(task).sha256
        observation = observations.get(digest)
        if observation is None:
            return None
        finding = verdict.detect_dropped_verifier_verdict(task, observation)
        if finding is None:
            return None

        async def verify() -> RepairStepResult[TaskSpec]:
            pair = controls.get(digest)
            if machines is None or pair is None:
                return _held(finding, RepairStatus.UNSUPPORTED, "missing_deployment_or_controls")
            correct, incorrect = pair
            result = await run_dropped_verifier_verdict_repair(
                task, correct=correct, incorrect=incorrect, machines=machines, memory_mb=memory_mb
            )
            if result is None:
                return _held(finding, RepairStatus.CONTROLS_FAILED, "baseline_not_reproduced")
            return RepairStepResult(result.receipt, result.task)

        return DetectedRepair(finding, verify)

    return RepairStage(ROW_KIND, verdict.REPAIR_VERSION, detect)
