# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import zipfile

from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import ArtifactKind, FileReward, GraderMachine, ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.spreadsheet_rl import convert, sources


def _archive(tmp_path, task_id: str, *, input_bytes=b"input-book", target_bytes=b"target-book"):
    directory = tmp_path / "spreadsheets"
    directory.mkdir(exist_ok=True)
    archive_path = directory / "spreadsheets.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(f"{task_id}/input.xlsx", input_bytes)
        archive.writestr(f"{task_id}/target.xlsx", target_bytes)
    return ConversionContext(inputs={"spreadsheets": StoragePath(str(directory))}, grader_environment=None)


def _row(task_id: str = "excelforum/excel-general/task-job-1", *, split: str = "train") -> RawRow:
    data = {
        "prompt": [
            {"role": "system", "content": "Edit the workbook."},
            {"role": "user", "content": "Fill J2:J41 with decimal hours."},
        ],
        "extra_info": {"id": task_id, "answer_position": "Entries'!J2:J41,Summary'!B3:E12", "split": split},
    }
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def test_conversion_stages_workbooks_and_preserves_messages(tmp_path):
    context = _archive(tmp_path, "excelforum/excel-general/task-job-1")
    task = convert(_row(), context)
    assert isinstance(task, TaskSpec)
    assert [(event.role, event.content) for event in task.context.events] == [
        ("system", "Edit the workbook."),
        ("user", "Fill J2:J41 with decimal hours."),
    ]
    assert task.output_paths == ("/workspace/data.xlsx",)
    worker = {item.path: resource_bytes(item) for item in task.resources.worker}
    assert worker == {"setup_files/seeds/data.xlsx": b"input-book"}
    verifier = {item.path: resource_bytes(item) for item in task.resources.verifier}
    assert set(verifier) == {"grade.py", "target.xlsx", "meta.json"}
    assert verifier["target.xlsx"] == b"target-book"
    assert json.loads(verifier["meta.json"])["answer_position"] == "Entries'!J2:J41,Summary'!B3:E12"
    assert isinstance(task.grader, ScriptGrader)
    assert isinstance(task.grader.placement, GraderMachine)
    assert isinstance(task.grader.reward, FileReward)
    assert [(a.source, a.target, a.kind) for a in task.grader.placement.artifacts] == [
        ("/workspace/data.xlsx", "/workspace/data.xlsx", ArtifactKind.FILE)
    ]


def test_missing_archive_entry_and_non_train_split_are_rejected(tmp_path):
    context = _archive(tmp_path, "excelforum/excel-general/task-job-1")
    missing = convert(_row("missing/task"), context)
    assert isinstance(missing, ImportRejection) and missing.reason == "missing_spreadsheet_row"
    non_train = convert(_row(split="test"), context)
    assert isinstance(non_train, ImportRejection) and non_train.reason == "non_train_split"


def test_declared_source_carries_the_card_license_receipt():
    source = sources()[0]
    assert source.info.license_receipt is not None
    assert source.info.license_receipt.dataset_id == "Spreadsheet-RL/Spreadsheet-RL"
    source.require_license()
