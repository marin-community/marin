# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The SmolDataEnvs declaration converts released rows into graded data-analysis tasks."""

import pytest
from finestore.rl.curation import SourceUse
from finestore.rl.licenses import LicenseCheckRule, LicenseCheckVerdict, check_license
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import NetworkPolicy
from taskcompendium.models import AgentMachine, AnswerType, FileReward, ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets import fineenvs_smoldata
from experiments.post_training.task_curation.datasets.fineenvs_smoldata import (
    ANSWER_PATH,
    GRADER_FILE,
    GRADER_PATH,
    IMAGE,
    REWARD_PATH,
    convert,
    sources,
)
from experiments.post_training.task_curation.sources import all_sources

INSTRUCTION = (
    "You are a data-analysis agent working in a sandbox.\n\n"
    "Files (in /home/user/input, no subfolders):\n- 2016-FCC-New-Coders-Survey-Data.csv\n\n"
    "Question:\nWhat is the most common job role interest among new coders?\n\n"
    'Write only that value to /workdir/answer.txt (e.g. `echo -n "<value>" > /workdir/answer.txt`), then stop.'
)
ROW = {
    "task_id": "0000_324_324276_qa_3",
    "question": "What is the most common job role interest among new coders?",
    "answer": "Web Development",
    "reward_mode": "flexible",
    "atol": 0.0,
    "rtol": 0.0,
    "difficulty_level": 1,
    "difficulty_tier": "easy",
    "kaggle_dataset": "freecodecamp/2016-new-coder-survey-",
    "hf_bucket": "AdithyaSK/jupyter-agent-kaggle-all",
    "bucket_prefix": "freecodecamp__2016-new-coder-survey-",
    "files": ["2016-FCC-New-Coders-Survey-Data.csv"],
    "instruction": INSTRUCTION,
    "source_row_id": "0000/324/324276.ipynb_qa_3",
    "package_tier": 1,
}
SOURCE = Source(dataset="FineEnvs/SmolDataEnvs", revision="pin", row="0", importer_revision="1")


def _row(**overrides) -> RawRow:
    return RawRow(str(overrides.get("task_id", ROW["task_id"])), SOURCE, {**ROW, **overrides})


def _context(tmp_path, grader: bytes = b'import json, sys\nprint(json.dumps({"correctness": 1.0}))\n'):
    directory = tmp_path / "grader"
    directory.mkdir()
    (directory / GRADER_FILE).write_bytes(grader)
    return ConversionContext({fineenvs_smoldata.GRADER_INPUT: StoragePath(str(directory))}, None)


def test_conversion_stages_the_released_task_and_its_own_grader(tmp_path):
    task = convert(_row(), _context(tmp_path))

    assert isinstance(task, TaskSpec)
    assert task.id == "0000_324_324276_qa_3"
    assert task.context.events[0].content == INSTRUCTION
    assert task.answer_type is AnswerType.FILE
    assert task.output_paths == (ANSWER_PATH,)

    environment = task.environment_requirements
    assert environment.docker_image == IMAGE
    assert environment.network is NetworkPolicy.ALLOW
    assert environment.offline_after_setup is True
    assert environment.environment_variables["HF_BUCKET"] == "AdithyaSK/jupyter-agent-kaggle-all"
    assert environment.environment_variables["BUCKET_PREFIX"] == "freecodecamp__2016-new-coder-survey-"
    assert "python3 /setup_files/pull_bucket.py /home/user/input" in environment.setup_commands[0]

    worker = {item.path: resource_bytes(item) for item in task.resources.worker}
    assert worker == {"setup_files/pull_bucket.py": fineenvs_smoldata.PULL_SOURCE.read_bytes()}
    verifier = {item.path: resource_bytes(item) for item in task.resources.verifier}
    assert verifier["fineenvs_smoldata_grade.py"] == fineenvs_smoldata.GRADE_SOURCE.read_bytes()
    assert verifier[GRADER_FILE].startswith(b"import json")

    assert isinstance(task.grader, ScriptGrader)
    assert task.grader.argv == (
        "python3",
        "/tests/fineenvs_smoldata_grade.py",
        ANSWER_PATH,
        REWARD_PATH,
        GRADER_PATH,
    )
    assert task.grader.env == {
        "EXPECTED_ANSWER": "Web Development",
        "QUESTION": "What is the most common job role interest among new coders?",
        "REWARD_MODE": "flexible",
        "ATOL": "0.0",
        "RTOL": "0.0",
    }
    assert isinstance(task.grader.placement, AgentMachine)
    assert isinstance(task.grader.reward, FileReward)
    assert task.grader.reward.files[0].path == REWARD_PATH


def test_a_file_name_that_escapes_the_input_directory_is_rejected(tmp_path):
    assert isinstance(convert(_row(files=["../train.csv"]), _context(tmp_path)), ImportRejection)


@pytest.mark.parametrize("field", ("answer", "instruction", "hf_bucket", "files"))
def test_a_row_missing_a_required_field_is_rejected(tmp_path, field):
    values = {field: "" if field != "files" else []}
    assert isinstance(convert(_row(**values), _context(tmp_path)), ImportRejection)


def test_the_catalog_registers_the_source_as_permissive_train_data():
    (source,) = sources()
    registered = all_sources().get(source.info.id)
    assert registered is not None
    assert registered.intended_use is SourceUse.TRAIN
    check = check_license(registered.info.license_receipt)
    assert (check.verdict, check.rule_id) == (LicenseCheckVerdict.PASS, LicenseCheckRule.PERMISSIVE)
