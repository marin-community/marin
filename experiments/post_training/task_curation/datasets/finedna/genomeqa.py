# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert the GenomeQA group of the pinned FineDNA RL release."""

import re
import string
from collections.abc import Mapping
from pathlib import Path

from finestore.rl.curation import SourceOrigin
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.convert.script_grader import grade_script, script_package
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import grader_config
from taskcompendium.models import SUBSET_LABEL, TaskSpec, TextMessage
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow, Reply
from taskcompendium.pipeline.sources import raw_input_sha256
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo

SCORER = grade_script(Path(__file__).with_name("mcq_grade.py"))
RELEASE = "e918c3649ffc614684d10e46e1eb5ba41170e7f9"
SHARD = "rl/mix/train-00000-of-00001.parquet"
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

# FineDNA leaves task_type empty for GenomeQA. Classify the question stem so choices cannot change its label.
QUESTION_WRAPPER = re.compile(
    r"solve the following|answer the following|options\b|[A-D][).:]|sequence\s*:|[ACGTN]{8,}", re.I
)
SUBTASK_PATTERNS = {
    "k562_chromatin": r"K562",
    "tf_motif": r"motif|consensus|^Choose the short sequence assigned",
    "tf_binding_site": (
        r"\bTFBS\b|\bTF\b|transcription factor|ChIP-seq|binding profile|binding region|occupied by|is bound by"
        r"|experimentally supported target|^Which of these DNA regions is assigned to"
    ),
    "enhancer_promoter": r"enhancer|promoter|regulatory (?:annotation|class|element|identity|outlier)",
    "eukaryote_taxonomy": (
        r"taxonomic|organism|eukaryot|\bmammal\b|invertebrate|vertebrate|plant|fungi|protist"
        r"|^Which of the following categories"
    ),
}


def subtask_id(prompt: str) -> str:
    """Identify the reviewed FineDNA question family for training selection."""
    for line in prompt.splitlines():
        question = line.strip()
        if not question or "answer:" in question.lower() or QUESTION_WRAPPER.match(question):
            continue
        for family, pattern in SUBTASK_PATTERNS.items():
            if re.search(pattern, question, re.I):
                return f"genomeqa/{family}"
        break
    raise ValueError("Unrecognized FineDNA GenomeQA question family")


def is_genomeqa(data: Mapping[str, object], _context: ConversionContext) -> bool:
    return data["task_group"] == "genomeqa"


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
    events = tuple(TextMessage.model_validate(turn) for turn in row.data["prompt"])
    package = script_package(
        SCORER,
        {"answer_text": expected},
        environment=required_grader_environment(context),
        timeout=10.0,
        answer_path=DEFAULT_OUTPUT,
    )
    task = conversation_task(row, events=events, package=package)
    return task.model_copy(update={"labels": {**task.labels, SUBSET_LABEL: subtask_id(events[-1].content)}})


def golden(task: TaskSpec) -> Reply:
    return answer_reply(task, grader_config(task)["answer_text"].strip())


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                origin=SourceOrigin.HUGGINGFACEBIO,
                upstream_dataset="FineDNA",
                upstream_name="FineDNA",
                subset="genomeqa",
                build_path="FineDNA RL mix",
                family="qa-multiple-choice",
                tags=("rlvr", "single-turn", "genomics"),
                data_restriction=DataRestriction.OPEN,
            ),
            config=CurationRecipe(
                name="finedna-genomeqa",
                source=HfSource("HuggingFaceBio/FineDNA", RELEASE, (SHARD,), SourceFormat.PARQUET, select=is_genomeqa),
                convert=convert,
                version="3",
                intended_use=IntendedUse.TRAIN,
                controls=Controls(golden=golden),
                grader=GRADER_PACKAGES,
            ),
            pipeline=process_rows,
        )
    ]
