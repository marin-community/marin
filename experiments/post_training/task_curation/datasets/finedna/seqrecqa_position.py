# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade the position and sequence answers of FineDNA's SeqRecQA Position tasks."""

from pathlib import Path

from taskcompendium.convert.answers import nonempty_text, source_defect
from taskcompendium.convert.script_grader import grade_script
from taskcompendium.grader import grader_config
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import Controls, ImportRejection, RawRow, Reply

from experiments.post_training.task_curation.datasets.finedna.release import graded_conversation, group_source
from experiments.post_training.task_curation.pipeline import CurationRecipe
from experiments.post_training.task_curation.source import RlDataSource

SCORER = grade_script(Path(__file__).with_name("position_grade.py"))


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    expected = nonempty_text(row.data.get("answer_text"))
    kind = nonempty_text(row.data.get("task_type"))
    if expected is None or kind is None:
        return source_defect("invalid_reference", "SeqRecQA Position needs an answer and task type")
    requires_tags = any("<answer>" in turn["content"].lower() for turn in row.data["prompt"])
    reference = {"answer_text": expected, "task_type": kind, "requires_tags": requires_tags}
    return graded_conversation(row, context, SCORER, reference)


def golden(task: TaskSpec) -> Reply:
    return answer_reply(task, f"<answer>{grader_config(task)['answer_text']}</answer>")


def source() -> RlDataSource[CurationRecipe]:
    return group_source("seqrecqa_position", "dna-computation", convert, Controls(golden=golden))
