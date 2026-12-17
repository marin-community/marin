# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Detect, repair, and verify missing authored controls on pinned Taskforge release rows."""

import asyncio
import gzip
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from shellbox.context import ShellboxContext
from shellbox.machine import UnsupportedMachineSpec
from taskcompendium.grading_result import GradeResult
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import CONVERSATION_ANSWERS, AnswerType, TaskSpec, TextMessage, grades_in_process
from taskcompendium.pipeline.controls import replay_control_reply, run_controls
from taskcompendium.pipeline.conversion import convert_row
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import CheckStatus, Converter, ImportRejection, RawRow, Reply
from taskcompendium.pipeline.repair_campaign import DetectedRepair, RepairIdentity, RepairStage, RepairStepResult
from taskcompendium.pipeline.repair_records import RepairFinding, RepairReceipt, RepairStatus
from taskforge.model.controls import Control

from experiments.post_training.task_curation.datasets.taskforge import (
    MISSING_GOLDEN,
    TASKFORGE_CONTROLS,
    canonical_task,
    lowered_task,
)
from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN, LoweredSpec, MachineShape
from experiments.post_training.task_curation.prebuilt import TASK_SPEC_SHA256_COLUMN
from experiments.post_training.task_curation.taskforge_control_backfill import (
    WorkpiecePointer,
    decode_archived_controls,
    glm_main_workpiece,
    match_indexed_workpiece,
)
from experiments.post_training.task_curation.taskforge_control_selection import SelectionStatus, select_reply_controls
from experiments.post_training.task_curation.taskforge_release_controls import CONTROLS_COLUMN, released_task_payload

REPAIR_ID = "taskforge.missing-authored-controls"
REPAIR_VERSION = "1"
ROW_KIND = "taskforge-release-row"


def taskforge_release_identity(row: RawRow) -> RepairIdentity:
    return RepairIdentity(row.source, _row_digest(row))


def taskforge_controls_stage(
    *,
    read_archive: Callable[[str], bytes],
    open_machines: Callable[[], ShellboxContext] | None,
    records_root: str | None = None,
    inventory: Sequence[Mapping[str, Any]] = (),
) -> RepairStage[RawRow]:
    """Bind the Taskforge repair to one release's archive and grader resources."""

    async def detect(row: RawRow) -> DetectedRepair[RawRow] | None:
        finding = detect_missing_authored_controls(row)
        if finding is None:
            return None

        async def verify() -> RepairStepResult[RawRow]:
            result = await asyncio.to_thread(
                repair_missing_authored_controls,
                row,
                finding,
                read_archive=read_archive,
                open_machines=open_machines,
                records_root=records_root,
                inventory=inventory,
            )
            return RepairStepResult(result.receipt, result.row)

        return DetectedRepair(finding, verify)

    return RepairStage(ROW_KIND, REPAIR_VERSION, detect)


@dataclass(frozen=True)
class TaskforgeRepairResult:
    receipt: RepairReceipt
    row: RawRow | None = None


def _converter(row: RawRow) -> Converter:
    return lowered_task if LOWERED_TASK_SPEC_COLUMN in row.data else canonical_task


def _row_digest(row: RawRow) -> str:
    return canonical_sha256(dict(row.data))


def detect_missing_authored_controls(row: RawRow) -> RepairFinding | None:
    """Find only the missing-golden rejection, not invalid controls or working legacy rows."""
    if row.data.get(CONTROLS_COLUMN) is not None:
        return None
    result = convert_row(row, _converter(row), ConversionContext({}, None))
    if not isinstance(result, ImportRejection) or result.reason != MISSING_GOLDEN:
        return None
    return RepairFinding(
        repair_id=REPAIR_ID,
        repair_version=REPAIR_VERSION,
        defect=MISSING_GOLDEN,
        source=row.source,
        input_sha256=_row_digest(row),
    )


@dataclass(frozen=True)
class _PinnedArchive:
    task: TaskSpec
    pointer: WorkpiecePointer
    record_sha256: str | None = None


class _RepairBlocked(Exception):
    def __init__(self, status: RepairStatus, reason: str):
        super().__init__(reason)
        self.status = status
        self.reason = reason


def _resolve_archive(row: RawRow, records_root: str | None, inventory: Sequence[Mapping[str, Any]]) -> _PinnedArchive:
    payload, _ = released_task_payload(row.data)
    if LOWERED_TASK_SPEC_COLUMN in row.data:
        spec = LoweredSpec.from_document(json.loads(payload))
        if spec.task_machine != MachineShape() or spec.verifier_machine != MachineShape():
            raise _RepairBlocked(RepairStatus.UNSUPPORTED, "machine_shape")
        if records_root is None:
            raise _RepairBlocked(RepairStatus.SOURCE_DEFECT, "records_root_required")
        return _PinnedArchive(spec.task, glm_main_workpiece(row.data, records_root))
    # The release column hashes the emitted JSON bytes. The repair receipt
    # instead hashes the complete canonical row, including the runtime column.
    if hashlib.sha256(payload.encode()).hexdigest() != row.data.get(TASK_SPEC_SHA256_COLUMN):
        raise _RepairBlocked(RepairStatus.SOURCE_DEFECT, "task_digest_mismatch")
    task = TaskSpec.model_validate_json(payload)
    if task.id != row.data["path"] or task.source.row != task.id:
        raise _RepairBlocked(RepairStatus.SOURCE_DEFECT, "task_identity_mismatch")
    pointer, canonical_digest = match_indexed_workpiece(row.data, inventory, task.source.dataset, task.source.revision)
    return _PinnedArchive(task, pointer, canonical_digest)


def _verify_repaired_row(
    repaired: RawRow, open_machines: Callable[[], ShellboxContext] | None
) -> tuple[RepairStatus, str]:
    converted = convert_row(repaired, _converter(repaired), ConversionContext({}, None))
    if isinstance(converted, ImportRejection):
        return RepairStatus.SOURCE_DEFECT, converted.reason
    report = run_controls(
        converted.task,
        controls=TASKFORGE_CONTROLS,
        machines=open_machines() if open_machines else None,
        source_data=repaired.data,
    )
    checks = {check.check: check.status for check in report.checks}
    if CheckStatus.INFRA_ERROR in checks.values():
        return RepairStatus.INFRASTRUCTURE_ERROR, "verification_infrastructure_error"
    if CheckStatus.UNSUPPORTED in checks.values():
        return RepairStatus.UNSUPPORTED, "verification_unsupported"
    if checks != {"golden": CheckStatus.PASS, "negative": CheckStatus.PASS}:
        return RepairStatus.CONTROLS_FAILED, "verification_controls_failed"
    return RepairStatus.VERIFIED, "golden_and_negative_pass"


def repair_missing_authored_controls(
    row: RawRow,
    finding: RepairFinding,
    *,
    read_archive: Callable[[str], bytes],
    open_machines: Callable[[], ShellboxContext] | None,
    records_root: str | None = None,
    inventory: Sequence[Mapping[str, Any]] = (),
) -> TaskforgeRepairResult:
    """Apply and verify one finding, with no writer, publication, or pin mutation."""
    evidence_sha256 = None

    def result(status: RepairStatus, reason: str, repaired: RawRow | None = None) -> TaskforgeRepairResult:
        return TaskforgeRepairResult(
            RepairReceipt(
                finding=finding,
                status=status,
                reason=reason,
                output_sha256=_row_digest(repaired) if repaired is not None else None,
                evidence_sha256=evidence_sha256,
            ),
            repaired,
        )

    # Re-detect before any archive read or grader execution. A finding from one
    # version or row cannot authorize modifying another.
    if (
        finding.source != row.source
        or finding.input_sha256 != _row_digest(row)
        or finding != detect_missing_authored_controls(row)
    ):
        return result(RepairStatus.STALE_INPUT, "finding_no_longer_matches")

    try:
        pinned = _resolve_archive(row, records_root, inventory)
        task = pinned.task
        if task.answer_type not in CONVERSATION_ANSWERS or task.answer_type == AnswerType.NATIVE_ACTION:
            return result(RepairStatus.UNSUPPORTED, "answer_type")
        archive = decode_archived_controls(
            pinned.pointer, read_archive(pinned.pointer.uri), pinned_record_sha256=pinned.record_sha256
        )
    except _RepairBlocked as error:
        return result(error.status, error.reason)
    except (FileNotFoundError, gzip.BadGzipFile, KeyError, ValueError, EOFError):
        return result(RepairStatus.SOURCE_DEFECT, "archive_missing_or_invalid")
    except OSError:
        return result(RepairStatus.INFRASTRUCTURE_ERROR, "archive_read_failed")
    evidence_sha256 = archive.archive_sha256
    if open_machines is None and not grades_in_process(task.grader):
        return result(RepairStatus.UNSUPPORTED, "grader_requires_machines")

    def replay(control: Control) -> GradeResult:
        submission = Reply(TextMessage(role="assistant", content=control.candidate.reply))
        return replay_control_reply(
            task, submission, open_machines=open_machines, memory_mb=TASKFORGE_CONTROLS.memory_mb
        )

    try:
        selected, skipped_files = select_reply_controls(archive.controls, replay)
        if selected.status == SelectionStatus.INFRASTRUCTURE_ERROR:
            return result(RepairStatus.INFRASTRUCTURE_ERROR, "selection_infrastructure_error")
        if selected.controls is None:
            status = RepairStatus.UNSUPPORTED if skipped_files else RepairStatus.CONTROLS_FAILED
            reason = f"{selected.status.value}_with_file_candidates_skipped" if skipped_files else selected.status.value
            return result(status, reason)

        data = selected.controls.with_release_field(row.data, workpiece_sha256=archive.archive_sha256)
        repaired = replace(row, data=data)
        status, reason = _verify_repaired_row(repaired, open_machines)
    except UnsupportedMachineSpec:
        return result(RepairStatus.UNSUPPORTED, "replay_machine")
    except (OSError, RuntimeError):
        return result(RepairStatus.INFRASTRUCTURE_ERROR, "replay_execution_error")

    return result(status, reason, repaired if status == RepairStatus.VERIFIED else None)
