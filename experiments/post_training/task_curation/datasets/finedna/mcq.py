# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Atlas bindings for the two FineDNA groups that use Carbon-X's MCQ reward."""

import string
from pathlib import Path

from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow, Reply

from experiments.post_training.task_curation.datasets.finedna.tasks import graded_task, reference_answer

SCORER = grade_script(Path(__file__).with_name("mcq_grade.py"))


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    expected = row.data["answer_text"]
    if not isinstance(expected, str) or len(expected.strip()) != 1 or expected.strip() not in string.ascii_letters:
        return source_defect("invalid_reference", "FineDNA MCQ answer_text must name a single letter")
    return graded_task(row, context, SCORER, {"answer_text": expected})


def golden(task: TaskSpec) -> Reply:
    letter = reference_answer(task).strip()
    return answer_reply(task, f"I select option {letter}.\nANSWER: {letter}")
