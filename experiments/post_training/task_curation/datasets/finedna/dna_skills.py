# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script, shipped_files
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow, Reply

from experiments.post_training.task_curation.datasets.finedna.tasks import graded_task, grader_reference, source_binding

HERE = Path(__file__).parent
SCORER = grade_script(HERE / "dna_skills_grade.py", *shipped_files(HERE / "scorers", "carbon_verify.py", "LICENSE"))
RELEASE = "e918c3649ffc614684d10e46e1eb5ba41170e7f9"


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    if row.source.revision != RELEASE:
        raise ValueError("Review DNA Skills tasks and controls for the new FineDNA revision")
    gold = row.data["gold_answer_json"]
    if isinstance(gold, str):
        try:
            gold = json.loads(gold)
        except json.JSONDecodeError:
            return source_defect("invalid_reference", "Malformed FineDNA DNA Skills reference")
    if not isinstance(gold, dict):
        return source_defect("invalid_reference", "Missing FineDNA DNA Skills reference")
    inner = gold.get("inner") if gold.get("task") == "pushback" else gold
    if (
        not isinstance(inner, dict)
        or not isinstance(inner.get("task"), str)
        or not isinstance(inner.get("answer"), (str, int))
    ):
        return source_defect("invalid_reference", "Missing FineDNA DNA Skills task or reference answer")
    return graded_task(row, context, SCORER, {"gold_answer_json": gold})


def golden(task: TaskSpec) -> Reply:
    gold = grader_reference(task)["gold_answer_json"]
    reference = gold["inner"] if gold["task"] == "pushback" else gold
    answer = reference["answer"]
    reply = f"<answer>{answer}</answer>"
    if reference["task"] in {"base_at", "check_base"} and answer != "out of range":
        # The strict verifier requires a true interval covering the queried base.
        # x1 is always one-based; the text of the claim uses the prompt's convention.
        position, sequence = reference["x1"], reference["seq"]
        start, end = max(1, position - 3), min(len(sequence), position + 3)
        offset = int(reference.get("conv", "1-based").startswith("0"))
        reply = f"Bases {start - offset}-{end - offset} are {sequence[start - 1:end]}.\n{reply}"
    return answer_reply(task, reply)


INGEST_CONVERTER = source_binding("dna_skills", convert, golden)
