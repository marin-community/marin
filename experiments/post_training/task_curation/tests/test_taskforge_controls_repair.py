# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import hashlib
import json
from dataclasses import dataclass, replace
from functools import partial

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rigging.filesystem.storage_path import StoragePath
from shellbox.context import ShellboxContext
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import run_controls
from taskcompendium.pipeline.conversion import convert_row
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import CheckStatus, ImportRejection, RawRow
from taskcompendium.pipeline.repair_campaign import (
    BoundRepair,
    DetectedRepair,
    RepairStage,
    RepairStepResult,
    SourceRepairPlan,
    run_repair_source,
)
from taskcompendium.pipeline.repair_records import RepairFinding, RepairReceipt, RepairStatus
from taskcompendium.pipeline.task_spec_repair_stages import ROW_KIND as TASK_SPEC_KIND
from taskcompendium.pipeline.task_spec_repair_stages import task_spec_repair_identity

from experiments.post_training.task_curation import taskforge_controls_repair as repair
from experiments.post_training.task_curation.taskforge_release_controls import CONTROLS_COLUMN
from experiments.post_training.task_curation.taskforge_task_spec_stage import lift_task_spec_stage
from experiments.post_training.task_curation.tests.taskforge_test_support import (
    CANONICAL_RELEASE,
    LOWERED_RELEASE,
    RELEASES,
    authored_workpiece,
    release_row,
    reply_task,
)
from lib.taskcompendium.tests.pipeline_stages import ShellSimImages, UnavailableImages


@dataclass(frozen=True)
class MissingControls:
    release: str
    row: RawRow
    task: TaskSpec
    archive: dict


@pytest.fixture(params=(LOWERED_RELEASE, CANONICAL_RELEASE))
def missing_controls(request):
    release = request.param
    task = reply_task()
    _, workpiece = authored_workpiece()
    records_root = "s3://fixture-test/records"
    if release == LOWERED_RELEASE:
        uri = str(StoragePath(records_root) / task.id / "task.json.gz")
        record = {"schema": "forge-task-record/1", "id": task.id, "workpiece": workpiece}
        payload = gzip.compress(json.dumps(record).encode())
        canonical_digest = canonical_sha256(record)
        inventory = ()
    else:
        uri = "s3://fixture-test/accepted/state.json"
        payload = json.dumps({"workpiece": workpiece}).encode()
        canonical_digest = hashlib.sha256(payload).hexdigest()
        inventory = (
            {"id": "unrelated/01", "state": "s3://fixture-test/accepted/unrelated.json", "sha256": "0" * 64},
            {"id": task.id, "state": uri, "sha256": canonical_digest},
        )
    update = {"revision": canonical_digest}
    if release == CANONICAL_RELEASE:
        update["dataset"] = "taskforge-workpieces"
    task = task.model_copy(update={"source": task.source.model_copy(update=update)})
    row = release_row(release, task)
    if release == CANONICAL_RELEASE:
        row = replace(row, data={**row.data, "task_sha256": hashlib.sha256(row.data["task_spec"].encode()).hexdigest()})

    def read_archive(location):
        assert location == uri
        return payload

    return MissingControls(
        release, row, task, {"read_archive": read_archive, "records_root": records_root, "inventory": inventory}
    )


def machines():
    return ShellboxContext((ShellSimImages(),))


def test_repair_reproduces_detection_and_verifies_parquet_round_trip(missing_controls):
    row = missing_controls.row
    finding = repair.detect_missing_authored_controls(row)
    assert finding is not None
    assert finding.defect == "missing_golden_control"
    assert finding.source == row.source
    result = repair.repair_missing_authored_controls(row, finding, open_machines=machines, **missing_controls.archive)
    assert result.receipt.status == RepairStatus.VERIFIED
    assert result.receipt.evidence_sha256 is not None
    assert result.row is not None
    assert {k: v for k, v in result.row.data.items() if k != CONTROLS_COLUMN} == row.data
    assert repair.detect_missing_authored_controls(result.row) is None
    assert result.receipt.output_sha256 == canonical_sha256(dict(result.row.data))
    again = repair.repair_missing_authored_controls(row, finding, open_machines=machines, **missing_controls.archive)
    assert again == result

    buf = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist([result.row.data]), buf)
    [reloaded] = pq.read_table(pa.BufferReader(buf.getvalue())).to_pylist()
    assert result.receipt.output_sha256 == canonical_sha256(reloaded)
    recipe = RELEASES[missing_controls.release].config
    assert recipe is not None and recipe.controls is not None
    imported = convert_row(RawRow(row.id, row.source, reloaded), recipe.convert, ConversionContext({}, None))
    assert not isinstance(imported, ImportRejection)
    identity_fields = {"id", "source"}
    assert imported.task.model_dump(exclude=identity_fields) == missing_controls.task.model_dump(exclude=identity_fields)
    report = run_controls(imported.task, controls=recipe.controls, machines=machines(), source_data=reloaded)
    assert {check.check: check.status for check in report.checks} == {
        "golden": CheckStatus.PASS,
        "negative": CheckStatus.PASS,
    }


@pytest.mark.asyncio
async def test_configured_taskforge_repair_preserves_the_release_envelope(missing_controls):
    row = missing_controls.row
    pin = "1" * 64
    plan = SourceRepairPlan(input_sha256=pin, row_kind=repair.ROW_KIND, repairs=(repair.REPAIR_ID,), mode="repair")
    stage = repair.taskforge_controls_stage(
        partial(repair.repair_missing_authored_controls, open_machines=machines, **missing_controls.archive)
    )
    (result,) = [
        item
        async for item in run_repair_source(
            plan,
            input_sha256=pin,
            rows=(row,),
            identify=repair.taskforge_release_identity,
            stages={repair.REPAIR_ID: stage},
        )
    ]
    (receipt,) = result.receipts
    assert receipt.status == RepairStatus.VERIFIED
    assert result.row.data[CONTROLS_COLUMN]
    assert {k: v for k, v in result.row.data.items() if k != CONTROLS_COLUMN} == row.data
    assert receipt.output_sha256 == repair.taskforge_release_identity(result.row).sha256


@pytest.mark.asyncio
@pytest.mark.parametrize("has_controls", [False, True])
async def test_embedded_task_repair_keeps_runtime_and_refuses_to_carry_stale_controls(missing_controls, has_controls):
    async def detect(task):
        identity = task_spec_repair_identity(task)
        finding = RepairFinding(
            repair_id="fixture",
            repair_version="1",
            defect="fixture",
            source=identity.source,
            input_sha256=identity.sha256,
        )
        replacement = task.model_copy(update={"tags": (*task.tags, "changed")})

        async def verify():
            assert not has_controls
            receipt = RepairReceipt(
                finding=finding,
                status=RepairStatus.VERIFIED,
                reason="checked",
                output_sha256=task_spec_repair_identity(replacement).sha256,
            )
            return RepairStepResult(receipt, replacement)

        return DetectedRepair(finding, verify)

    row = missing_controls.row
    if missing_controls.release == CANONICAL_RELEASE:
        row = replace(row, data={**row.data, "runtime": '{"task_machine":{"image":"fixture"}}'})
    if has_controls:
        row = replace(row, data={**row.data, CONTROLS_COLUMN: "private-control-payload"})
    stage = lift_task_spec_stage(RepairStage("fixture", TASK_SPEC_KIND, "1", detect))
    result = await BoundRepair(stage, repair.taskforge_release_identity)(row, mode="repair")
    (receipt,) = result.receipts
    if has_controls:
        assert receipt.status == RepairStatus.UNSUPPORTED
        assert result.row == row
        return

    assert receipt.status == RepairStatus.VERIFIED
    assert receipt.output_sha256 == repair.taskforge_release_identity(result.row).sha256
    if missing_controls.release == CANONICAL_RELEASE:
        payload = result.row.data["task_spec"]
        assert result.row.data["task_sha256"] == hashlib.sha256(payload.encode()).hexdigest()
        assert result.row.data.get("runtime") == row.data.get("runtime")
        assert "changed" in json.loads(payload)["tags"]
    else:
        before = json.loads(row.data["lowered_task_spec"])
        after = json.loads(result.row.data["lowered_task_spec"])
        assert "changed" in after.pop("task")["tags"]
        before.pop("task")
        assert after == before


def test_null_controls_can_be_detected_and_repaired(missing_controls):
    row = replace(missing_controls.row, data={**missing_controls.row.data, CONTROLS_COLUMN: None})
    finding = repair.detect_missing_authored_controls(row)
    assert finding is not None and finding.defect == "missing_golden_control"
    result = repair.repair_missing_authored_controls(row, finding, open_machines=machines, **missing_controls.archive)
    assert result.receipt.status == RepairStatus.VERIFIED
    assert result.row is not None and isinstance(result.row.data[CONTROLS_COLUMN], str)


def test_finding_is_stale_if_any_release_column_changes(missing_controls):
    row = missing_controls.row
    finding = repair.detect_missing_authored_controls(row)
    assert finding is not None

    def must_not_read(_):
        pytest.fail("stale finding must not read an archive")

    changed = replace(row, data={**row.data, "runtime": "{}"})
    result = repair.repair_missing_authored_controls(
        changed, finding, open_machines=machines, **{**missing_controls.archive, "read_archive": must_not_read}
    )
    assert result.receipt.status == RepairStatus.STALE_INPUT
    assert result.receipt.output_sha256 is None and result.row is None


def test_existing_controls_and_working_legacy_rows_are_not_findings():
    legacy = release_row(CANONICAL_RELEASE, reply_task(answer=b"7"))
    assert repair.detect_missing_authored_controls(legacy) is None
    invalid = replace(legacy, data={**legacy.data, CONTROLS_COLUMN: '{"version":0}'})
    assert repair.detect_missing_authored_controls(invalid) is None


def test_infrastructure_outage_has_no_repair_output(missing_controls):
    row = missing_controls.row
    finding = repair.detect_missing_authored_controls(row)
    assert finding is not None
    result = repair.repair_missing_authored_controls(
        row,
        finding,
        open_machines=lambda: ShellboxContext((UnavailableImages(),)),
        **missing_controls.archive,
    )
    assert result.receipt.status == RepairStatus.INFRASTRUCTURE_ERROR
    assert result.receipt.output_sha256 is None and result.row is None
