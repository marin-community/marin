# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import the sequence interpretation tasks from the pinned FineDNA DNA Skills group."""

import json
from pathlib import Path

from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.convert.script_grader import grade_script, shipped_files
from taskcompendium.grader import grader_config
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import Controls, ImportRejection, RawRow, Reply

from experiments.post_training.task_curation.datasets.finedna.release import graded_conversation, group_source
from experiments.post_training.task_curation.datasets.finedna.scorers.carbon_verify import CHECKERS
from experiments.post_training.task_curation.pipeline import CurationRecipe
from experiments.post_training.task_curation.source import RlDataSource

HERE = Path(__file__).parent
SCORER = grade_script(HERE / "dna_skills_grade.py", *shipped_files(HERE, "scorers/carbon_verify.py", "scorers/LICENSE"))
REVIEWED_REVISION = "e918c3649ffc614684d10e46e1eb5ba41170e7f9"


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    if row.source.revision != REVIEWED_REVISION:
        raise ValueError("Review DNA Skills tasks and controls for the new FineDNA revision")
    gold = row.data.get("gold_answer_json")
    if isinstance(gold, str):
        try:
            gold = json.loads(gold)
        except json.JSONDecodeError:
            return source_defect("invalid_reference", "Malformed DNA Skills JSON")
    if isinstance(gold, dict) and gold.get("task") == "pushback":
        gold = gold.get("inner")
    if not isinstance(gold, dict) or not isinstance(gold.get("task"), str):
        return source_defect("invalid_reference", "Missing DNA Skills task type")
    if gold["task"] not in CHECKERS:
        return unsupported("outside_intake_scope", gold["task"])
    if not isinstance(gold.get("answer"), (str, int)):
        return source_defect("invalid_reference", "Missing DNA Skills reference answer")
    prompt = "\n".join(turn["content"].lower() for turn in row.data["prompt"] if turn["role"] == "user")
    answer_format = "tag" if "<answer>" in prompt else "line" if "answer:" in prompt else "plain"
    return graded_conversation(row, context, SCORER, {"gold": gold, "answer_format": answer_format})


def golden(task: TaskSpec) -> Reply:
    config = grader_config(task)
    answer = str(config["gold"]["answer"])
    if config["answer_format"] == "tag":
        answer = f"<answer>{answer}</answer>"
    elif config["answer_format"] == "line":
        answer = f"Answer: {answer}"
    return answer_reply(task, answer)


def source() -> RlDataSource[CurationRecipe]:
    return group_source(
        "dna_skills", "dna-computation", convert, Controls(golden=golden), version="2", turn_format="multi-turn"
    )
