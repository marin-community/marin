# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import AgentMachine, AnswerType, FileReward, ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.termgrade import convert, sources


def _context(tmp_path, *, quarantined: bool = False, name: str = "tasks"):
    directory = tmp_path / name
    directory.mkdir(exist_ok=True)
    (directory / "tasks.jsonl").write_text(
        json.dumps({"task": "task_00000_3fb526", "quarantined": quarantined}) + "\n",
        encoding="utf-8",
    )
    return ConversionContext(inputs={"tasks": StoragePath(str(directory))}, grader_environment=None)


def _row(**overrides) -> RawRow:
    data = {
        "task": "task_00000_3fb526",
        "instruction": "Create /analyze_logs.py from the specification.",
        "setup_sh": "mkdir -p /var/logs\n",
        "test_sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
        "test_outputs_py": "def test_contract():\n    assert True\n",
        "expected_tests_txt": "test_contract\n",
        **overrides,
    }
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def test_conversion_stages_setup_and_hidden_verifier(tmp_path):
    task = convert(_row(), _context(tmp_path))
    assert isinstance(task, TaskSpec)
    assert task.context.events[0].content == "Create /analyze_logs.py from the specification."
    assert task.answer_type is AnswerType.WORKSPACE_STATE
    worker = {item.path: resource_bytes(item) for item in task.resources.worker}
    assert worker == {"seeds/setup.sh": b"mkdir -p /var/logs\n"}
    verifier = {item.path: resource_bytes(item) for item in task.resources.verifier}
    assert set(verifier) == {"test.sh", "test_outputs.py", "expected_tests.txt"}
    assert verifier["expected_tests.txt"] == b"test_contract\n"
    assert isinstance(task.grader, ScriptGrader)
    assert isinstance(task.grader.placement, AgentMachine)
    assert isinstance(task.grader.reward, FileReward)
    setup = task.environment_requirements.setup_commands[0]
    assert "rm -f /seeds/setup.sh /tests/*.py" in setup


def test_quarantined_and_malformed_rows_are_rejected(tmp_path):
    context = _context(tmp_path, quarantined=True)
    quarantine = convert(_row(), context)
    assert isinstance(quarantine, ImportRejection) and quarantine.reason == "quarantined_task"
    malformed = convert(_row(test_outputs_py=""), _context(tmp_path, name="clean-tasks"))
    assert isinstance(malformed, ImportRejection) and malformed.reason == "malformed_termgrade_row"


def test_declared_source_carries_the_card_license_receipt():
    source = sources()[0]
    assert source.info.license_receipt is not None
    assert source.info.license_receipt.dataset_id == "ai-and/termgrade-environments"
    source.require_license()
