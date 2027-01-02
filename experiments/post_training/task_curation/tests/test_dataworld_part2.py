# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Zhanli-Li/DataWorld-Train-2k-part2 declaration and task conversion."""

from finestore.rl.licenses import LicenseCheckVerdict, LicenseClass, check_license
from taskcompendium.models import Source, TaskSpec, verifyit_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import IntendedUse, RawRow
from verifyit.spec import JudgeSpec

from experiments.post_training.task_curation.datasets import dataworld_part2


def _manifest_row(task_dir: str = "dataworld-p000500-consequence-2", world: str = "p000500") -> dict:
    return {
        "dag_category_id": 2,
        "dag_category_name": "Customer, Pricing & Revenue",
        "kind": "consequence",
        "layer": 2,
        "path": task_dir,
        "task": task_dir,
        "world": world,
    }


def _row(data: dict) -> RawRow:
    return RawRow(
        id="dataworld-fixture",
        source=Source(
            dataset=dataworld_part2.REPO,
            revision=dataworld_part2.REVISION,
            row="manifest.jsonl:0",
            importer_revision=dataworld_part2.VERSION,
        ),
        data=data,
    )


def test_dataworld_part2_declares_only_worlds_p000500_and_above():
    (source,) = dataworld_part2.sources()
    assert source.info.id == "Zhanli-Li:DataWorld-Train-2k-part2"
    assert source.declaration.type == "RLVR"
    assert source.config.intended_use is IntendedUse.TRAIN
    assert source.info.task_format.value == "taskcompendium"
    assert source.declaration.dataset_id == "Zhanli-Li/DataWorld-Train-2k-part2"
    assert source.declaration.dataset_revision == "ecfa08c2b878485e0773afe508ab631675d01768"
    assert source.info.daytona_snapshot_count == 1
    assert dataworld_part2.select(_manifest_row(world="p000499"), ConversionContext({}, None)) is False
    assert dataworld_part2.select(_manifest_row(world="p000500"), ConversionContext({}, None)) is True
    assert dataworld_part2.select(_manifest_row(world="p001234"), ConversionContext({}, None)) is True
    source.require_license()
    receipt = source.info.license_receipt
    assert receipt is not None
    assert receipt.classification is LicenseClass.PERMISSIVE
    assert check_license(receipt).verdict is LicenseCheckVerdict.PASS


def test_dataworld_part2_task_downloads_pinned_data_and_grades_the_rubric(monkeypatch):
    instructions = "Analyse the menu data and report the findings.\nWrite the answer to `/app/answer.txt`."
    criteria = ("Deduplicates order_events on order_id.", "Reject treating bundle orders as single-item orders.")
    monkeypatch.setattr(dataworld_part2, "_task_metadata", lambda task_dir: (instructions, criteria))
    task = dataworld_part2.convert(_row(_manifest_row()), ConversionContext({}, None))
    assert isinstance(task, TaskSpec), task
    environment = task.environment_requirements
    assert environment.docker_image == dataworld_part2.IMAGE
    assert environment.working_directory == "/app"
    assert environment.network.value == "allow"
    assert environment.setup_commands and "dataworld-p000500-consequence-2" in environment.setup_commands[0]
    assert "environment/data" in environment.setup_commands[0]
    assert "/app/data" in environment.setup_commands[0]
    assert (
        "Include your complete final analysis and numerical findings in your final response."
        in task.context.events[0].content
    )
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, JudgeSpec)
    assert len(spec.criteria) == 1
    assert criteria[0] in spec.criteria[0] and criteria[1] in spec.criteria[0]
    assert spec.model == "zai-org/GLM-5.3-Flash"
    assert task.labels["task_dir"] == "dataworld-p000500-consequence-2"
    assert task.labels["world"] == "p000500"
    assert "license:apache-2.0" in task.tags
    assert "rlvr" in task.tags
    negative = dataworld_part2.negative_control(task)
    assert negative is not None and "cannot help" in negative.event.content


def test_dataworld_part2_rejects_a_malformed_task_directory(monkeypatch):
    monkeypatch.setattr(dataworld_part2, "_task_metadata", lambda task_dir: ("prompt", ("criterion",)))
    result = dataworld_part2.convert(_row(_manifest_row(task_dir="../escape")), ConversionContext({}, None))
    assert result.kind.value == "source_defect"
    assert result.reason == "invalid_task_directory"
