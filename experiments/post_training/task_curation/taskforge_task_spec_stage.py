# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lift a TaskSpec repair into a private Taskforge release row without losing runtime metadata."""

import hashlib
import json
from dataclasses import replace

from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.models import RawRow
from taskcompendium.pipeline.repair_campaign import BoundRepair, DetectedRepair, RepairStage, RepairStepResult
from taskcompendium.pipeline.repair_records import RepairReceipt, RepairStatus
from taskcompendium.pipeline.task_spec_repair_stages import ROW_KIND as TASK_SPEC_KIND
from taskcompendium.pipeline.task_spec_repair_stages import task_spec_repair_identity

from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN
from experiments.post_training.task_curation.prebuilt import TASK_SPEC_COLUMN, TASK_SPEC_SHA256_COLUMN
from experiments.post_training.task_curation.taskforge_controls_repair import ROW_KIND, taskforge_release_identity
from experiments.post_training.task_curation.taskforge_release_controls import CONTROLS_COLUMN, released_task_payload


def lift_task_spec_stage(repair_id: str, stage: RepairStage[TaskSpec]) -> RepairStage[RawRow]:
    """Bind findings and receipts to the full release row; never carry stale authored controls."""
    if stage.row_kind != TASK_SPEC_KIND:
        raise ValueError(f"Expected a {TASK_SPEC_KIND} repair stage")

    async def detect(row: RawRow) -> DetectedRepair[RawRow] | None:
        payload, _ = released_task_payload(row.data)
        lowered = LOWERED_TASK_SPEC_COLUMN in row.data
        if not lowered and hashlib.sha256(payload.encode()).hexdigest() != row.data.get(TASK_SPEC_SHA256_COLUMN):
            raise ValueError("Taskforge row does not match its serialized TaskSpec digest")
        envelope = json.loads(payload) if lowered else None
        task = (
            TaskSpec.model_validate(envelope["task"]) if envelope is not None else TaskSpec.model_validate_json(payload)
        )
        action = await stage.detect(task)
        if action is None:
            return None
        identity = taskforge_release_identity(row)
        finding = action.finding.model_copy(update={"source": identity.source, "input_sha256": identity.sha256})

        async def verify() -> RepairStepResult[RawRow]:
            if row.data.get(CONTROLS_COLUMN) is not None:
                return RepairStepResult(
                    RepairReceipt(
                        finding=finding, status=RepairStatus.UNSUPPORTED, reason="existing_controls_need_rebinding"
                    )
                )

            async def saved_detection(_: TaskSpec) -> DetectedRepair[TaskSpec]:
                return action

            bound = BoundRepair(repair_id, replace(stage, detect=saved_detection), task_spec_repair_identity)
            result = await bound(task, mode="repair")
            (receipt,) = result.receipts
            replacement = None
            if receipt.status == RepairStatus.VERIFIED:
                if envelope is None:
                    updated = result.row.model_dump_json()
                    data = {
                        **row.data,
                        TASK_SPEC_COLUMN: updated,
                        TASK_SPEC_SHA256_COLUMN: hashlib.sha256(updated.encode()).hexdigest(),
                    }
                else:
                    updated = json.dumps({**envelope, "task": result.row.model_dump(mode="json")}, ensure_ascii=False)
                    data = {**row.data, LOWERED_TASK_SPEC_COLUMN: updated}
                replacement = replace(row, data=data)
            return RepairStepResult(
                RepairReceipt(
                    finding=finding,
                    status=receipt.status,
                    reason=receipt.reason,
                    output_sha256=taskforge_release_identity(replacement).sha256 if replacement else None,
                    evidence_sha256=receipt.evidence_sha256,
                ),
                replacement,
            )

        return DetectedRepair(finding, verify)

    return RepairStage(ROW_KIND, stage.version, detect)
