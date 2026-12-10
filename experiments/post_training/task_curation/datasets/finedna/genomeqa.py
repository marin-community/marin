# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert the GenomeQA group of the pinned FineDNA RL release."""

import string
from pathlib import Path

from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.convert.script_grader import grade_script
from taskcompendium.grader import grader_config
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import Controls, ImportRejection, RawRow, Reply
from taskcompendium.pipeline.sources import raw_input_sha256

from experiments.post_training.task_curation.datasets.finedna.release import graded_conversation, group_source
from experiments.post_training.task_curation.pipeline import CurationRecipe
from experiments.post_training.task_curation.source import RlDataSource

SCORER = grade_script(Path(__file__).with_name("mcq_grade.py"))
EVAL_REVISION = "e655e415fa30681dddbaf4acc182bcbd8ac41943"
# Bind the audit to its own revision so updating the source pin requires a new overlap check.
HOLDOUT_REVISION = "e918c3649ffc614684d10e46e1eb5ba41170e7f9"
# Each prompt contains the full 400-base input of the corresponding binary evaluation row.
BINARY_EVAL_ROWS_BY_PROMPT = {
    "f38ddbb1d020bdd0c301958272b026bacfe3fdde4614707f8e988b605edd7178": 487,
    "a504b01c558555de819cc99bbe53dfc61c679ba1fd24750f28f215475225f5e0": 168,
    "3be6ff2bbfd0029b27dca446eaba0118d4cff2589ead9c5adffa6cb88b4b7056": 438,
    "46f8b41d04c86f32ba6bb066a64ca666027e9c4a9f6408b6b8483154ca326e7b": 149,
    "56b3759390304d74764336bb41ceb1c3b65e2ed237bf2cc2250d7887ad2005a2": 135,
}


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    if row.source.revision != HOLDOUT_REVISION:
        raise ValueError("Review GenomeQA holdouts for the new FineDNA revision")
    prompt_digest = raw_input_sha256({"prompt": row.data["prompt"]})
    if (eval_index := BINARY_EVAL_ROWS_BY_PROMPT.get(prompt_digest)) is not None:
        evaluation = f"HuggingFaceBio/genomeqa@{EVAL_REVISION}/binary/train:{eval_index}"
        return unsupported("held_out_sequence", f"Contains the full input sequence of {evaluation}")
    expected = row.data["answer_text"]
    if not isinstance(expected, str) or len(expected.strip()) != 1 or expected.strip() not in string.ascii_letters:
        return source_defect("invalid_reference", "FineDNA MCQ answer_text must name a single letter")
    return graded_conversation(row, context, SCORER, {"answer_text": expected})


def golden(task: TaskSpec) -> Reply:
    return answer_reply(task, grader_config(task)["answer_text"].strip())


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [group_source("genomeqa", "qa-multiple-choice", convert, Controls(golden=golden), version="1")]
