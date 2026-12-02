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

SCORER = grade_script(Path(__file__).with_name("position_grade.py"))


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    expected, kind = row.data["answer_text"], row.data["task_type"]
    if not isinstance(expected, str) or not expected.strip() or not isinstance(kind, str) or not kind:
        return source_defect("invalid_reference", "SeqRecQA position requires answer_text and task_type")
    return graded_task(row, context, SCORER, {"answer_text": expected, "task_type": kind})


def golden(task: TaskSpec) -> Reply:
    return answer_reply(task, f"<answer>{reference_answer(task)}</answer>")


INGEST_CONVERTER = source_binding("seqrecqa_position", convert, golden)
