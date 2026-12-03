# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert the GenomeQA group of the pinned FineDNA RL release."""

import json
import string
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from finestore.rl.curation import TaskFormat
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script, script_package
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, ImportRejection, RawRow, Reply
from taskcompendium.runtime.resources import resource_bytes
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.evalchemy.environments import BASIC_GRADER
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding

SCORER = grade_script(Path(__file__).with_name("mcq_grade.py"))
RELEASE = "e918c3649ffc614684d10e46e1eb5ba41170e7f9"
SHARD = "rl/mix/train-00000-of-00001.parquet"
EVAL_REVISION = "e655e415fa30681dddbaf4acc182bcbd8ac41943"
# Each FineDNA row contains the full 400-base input of the corresponding binary evaluation row.
BINARY_EVAL_ROWS = {
    f"{SHARD}:3865": 487,
    f"{SHARD}:19384": 168,
    f"{SHARD}:36119": 438,
    f"{SHARD}:50465": 149,
    f"{SHARD}:54806": 135,
}


@dataclass(frozen=True)
class TaskGroupSelect:
    group: str

    def __call__(self, data: Mapping[str, object], _context: ConversionContext) -> bool:
        return data["task_group"] == self.group


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    if row.source.revision != RELEASE:
        raise ValueError("Review GenomeQA holdouts for the new FineDNA revision")
    if row.source.row in BINARY_EVAL_ROWS:
        evaluation = f"HuggingFaceBio/genomeqa@{EVAL_REVISION}/binary/train:{BINARY_EVAL_ROWS[row.source.row]}"
        return source_defect("held_out_sequence", f"Contains the full input sequence of {evaluation}")
    expected = row.data["answer_text"]
    if not isinstance(expected, str) or len(expected.strip()) != 1 or expected.strip() not in string.ascii_letters:
        return source_defect("invalid_reference", "FineDNA MCQ answer_text must name a single letter")
    events = tuple(TextMessage.model_validate(turn) for turn in row.data["prompt"])
    package = script_package(
        SCORER,
        {"answer_text": expected},
        environment=required_grader_environment(context),
        timeout=10.0,
        answer_path=DEFAULT_OUTPUT,
    )
    return conversation_task(row, events=events, package=package)


def golden(task: TaskSpec) -> Reply:
    config = next(resource for resource in task.resources.verifier if resource.path == "config.json")
    letter = json.loads(resource_bytes(config))["answer_text"].strip()
    return answer_reply(task, f"I select option {letter}.\nANSWER: {letter}")


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=BASIC_GRADER,
    controls=Controls(golden=golden),
    select=TaskGroupSelect("genomeqa"),
)
