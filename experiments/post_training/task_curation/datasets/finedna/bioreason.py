# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow, Reply

from experiments.post_training.task_curation.datasets.finedna.tasks import graded_task, reference_answer, source_binding

SCORER = grade_script(Path(__file__).with_name("variant_grade.py"))


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    expected = row.data["answer_text"]
    if expected not in ("<answer>benign</answer>", "<answer>pathogenic</answer>"):
        return source_defect("invalid_reference", "BioReason requires a tagged benign or pathogenic label")
    return graded_task(row, context, SCORER, {"answer_text": expected})


def golden(task: TaskSpec) -> Reply:
    return answer_reply(task, f"My classification follows.\n{reference_answer(task)}")


INGEST_CONVERTER = source_binding("bioreason", convert, golden)
