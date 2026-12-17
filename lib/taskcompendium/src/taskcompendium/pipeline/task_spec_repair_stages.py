# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bindings for repairs to canonical TaskSpecs and digest-keyed control evidence."""

from collections.abc import Mapping

from shellbox.context import ShellboxContext

from taskcompendium.grading_result import GradeResult
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import GradingAttempt, TaskSpec
from taskcompendium.pipeline import dropped_verifier_verdict as verdict
from taskcompendium.pipeline import dropped_verifier_verdict_job as verdict_job
from taskcompendium.pipeline import pytest_missing_submission_import as pytest_import
from taskcompendium.pipeline import pytest_missing_submission_import_job as pytest_job
from taskcompendium.pipeline.repair_campaign import DetectedRepair, RepairIdentity, RepairStage, RepairStepResult
from taskcompendium.pipeline.repair_records import RepairFinding, RepairReceipt, RepairStatus

ROW_KIND = "task-spec"


def task_spec_repair_identity(task: TaskSpec) -> RepairIdentity:
    return RepairIdentity(task.source, canonical_sha256(task.model_dump(mode="json")))


def _held(finding: RepairFinding, status: RepairStatus, reason: str) -> RepairStepResult[TaskSpec]:
    return RepairStepResult(RepairReceipt(finding=finding, status=status, reason=reason))


def pytest_missing_import_stage(
    empty_results: Mapping[str, GradeResult],
    reviewed: Mapping[str, pytest_job.ReviewedRepair],
    *,
    machines: ShellboxContext | None = None,
    memory_mb: int = pytest_job.DEFAULT_MEMORY_MB,
    row_timeout: float = pytest_job.DEFAULT_ROW_TIMEOUT,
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
            result = await pytest_job.repair_missing_import(
                task,
                detected,
                reviewed.get(digest, pytest_job.ReviewedRepair()),
                machines=machines,
                memory_mb=memory_mb,
                row_timeout=row_timeout,
            )
            if result.receipt is None:
                return _held(finding, RepairStatus.UNSUPPORTED, result.disposition)
            return RepairStepResult(result.receipt, result.task)

        return DetectedRepair(finding, verify)

    return RepairStage(pytest_import.REPAIR_ID, ROW_KIND, pytest_import.REPAIR_VERSION, detect)


def dropped_verifier_verdict_stage(
    observations: Mapping[str, verdict.RewardFileObservation],
    controls: Mapping[str, tuple[GradingAttempt, GradingAttempt]],
    *,
    machines: ShellboxContext | None = None,
    memory_mb: int = verdict_job.DEFAULT_MEMORY_MB,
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
            result = await verdict_job.run_dropped_verifier_verdict_repair(
                task, correct=correct, incorrect=incorrect, machines=machines, memory_mb=memory_mb
            )
            if result is None:
                return _held(finding, RepairStatus.CONTROLS_FAILED, "baseline_not_reproduced")
            return RepairStepResult(result.receipt, result.task)

        return DetectedRepair(finding, verify)

    return RepairStage(verdict.REPAIR_ID, ROW_KIND, verdict.REPAIR_VERSION, detect)
