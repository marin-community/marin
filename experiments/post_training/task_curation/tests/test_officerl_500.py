# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import json
import shlex

import pytest
from taskcompendium.models import AgentMachine, AnswerType, FileReward, ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.officerl_500 import convert, sources


def _row(
    *,
    seed_name: str = "deck.pptx",
    seed: bytes = b"initial-workbook",
    target: str = "deck.pptx",
) -> RawRow:
    metadata = {
        "instance_id": "instance-1",
        "app": "PPT",
        "target_name": target,
        "seed_files": [{"name": seed_name, "content_b64": base64.b64encode(seed).decode("ascii")}],
        "officerl_rules_task_json": json.dumps(
            {"rules": {"PPT": {"groups": [{"logic": "AND", "rules": [], "full_score": 1.0}]}}}
        ),
    }
    data = {
        "data_source": "office_rl",
        "prompt": [{"role": "user", "content": "Move the legend below the chart."}],
        "extra_info": {"tools_kwargs": {"task": {"name": "office_rl", "prompt": None, "metadata": metadata}}},
    }
    data["extra_info"]["tools_kwargs"]["task"]["prompt"] = data["prompt"]
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def test_conversion_stages_the_seed_document_and_scorer_contract():
    task = convert(_row(), ConversionContext({}, None))
    assert isinstance(task, TaskSpec)
    assert task.context.events[0].content == "Move the legend below the chart."
    assert task.answer_type is AnswerType.FILE
    assert task.output_paths == ("/workspace/deck.pptx",)
    worker = {item.path: resource_bytes(item) for item in task.resources.worker}
    assert worker == {"setup_files/seeds/deck.pptx": b"initial-workbook"}
    verifier = {item.path: resource_bytes(item) for item in task.resources.verifier}
    assert set(verifier) == {"grade.py", "rules.json"}
    assert json.loads(verifier["rules.json"])["rules"]["PPT"]["groups"][0]["full_score"] == 1.0
    assert isinstance(task.grader, ScriptGrader)
    assert task.grader.argv == ("python3", "/tests/grade.py", "deck.pptx")
    assert isinstance(task.grader.placement, AgentMachine)
    assert isinstance(task.grader.reward, FileReward)


def test_shell_metacharacters_in_the_target_name_stay_one_argument():
    name = "deck$(id).pptx"
    task = convert(_row(seed_name=name, target=name), ConversionContext({}, None))
    assert isinstance(task, TaskSpec)
    tokens = shlex.split(task.environment_requirements.setup_commands[0])
    assert tokens[-2:] == ["/setup_files/seeds/" + name, "/workspace/" + name]


@pytest.mark.parametrize(
    "row",
    [
        _row(seed_name="../escape.pptx", target="../escape.pptx"),
        _row(seed_name="other.pptx", target="deck.pptx"),
    ],
    ids=["target-path", "missing-seed"],
)
def test_unsafe_or_incomplete_rows_are_rejected(row: RawRow):
    assert isinstance(convert(row, ConversionContext({}, None)), ImportRejection)


def test_declared_source_carries_the_card_license_receipt():
    source = sources()[0]
    assert source.info.license_receipt is not None
    assert source.info.license_receipt.dataset_id == "baidu-frontier-research/OfficeRL-500"
    source.require_license()
