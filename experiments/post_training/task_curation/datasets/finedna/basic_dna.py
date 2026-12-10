# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert FineDNA's short-sequence computation tasks."""

import re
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

ANSWER_LABEL = re.compile(r"(?:prefix|label|format|line|write|end|output|respond)[^.!?\n]{0,60}\banswer\s*:", re.I)
SHOW_WORK = re.compile(
    r"\b(?:show (?:your |the )?(?:work(?:ing)?|steps|calculations?)|(?:explain|justify) (?:your|why|how)|"
    r"step[- ]by[- ]step|(?:include|provide|see) (?:your |the |a )?(?:reasoning|explanation))\b",
    re.I,
)
SCORER = grade_script(Path(__file__).with_name("basic_grade.py"))


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    expected = nonempty_text(row.data.get("answer_text"))
    kind = nonempty_text(row.data.get("task_type"))
    if expected is None or kind is None:
        return source_defect("invalid_reference", "Basic DNA needs an answer and task type")
    prompt = "\n".join(turn["content"] for turn in row.data["prompt"])
    reference = {
        "answer_text": expected,
        "task_type": kind,
        "requires_label": bool(ANSWER_LABEL.search(prompt)),
        "requires_work": bool(SHOW_WORK.search(prompt)),
    }
    return graded_conversation(row, context, SCORER, reference)


def golden(task: TaskSpec) -> Reply:
    return answer_reply(task, f"My result follows.\nAnswer: {grader_config(task)['answer_text']}")


def source() -> RlDataSource[CurationRecipe]:
    return group_source("basic_dna", "dna-computation", convert, Controls(golden=golden))
