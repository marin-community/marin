# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert the GenomeQA group of the pinned FineDNA RL release."""

import json
import re
import string
from collections.abc import Mapping
from functools import cache
from types import MappingProxyType

from finestore.rl.curation import SourceOrigin
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import verifyit_package
from taskcompendium.importers.genomeqa import EVAL_REPO, EVAL_REVISION
from taskcompendium.models import SUBSET_LABEL, GraderMachine, PlainText, TaskSpec, TextMessage
from taskcompendium.pipeline.controls import reference_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow
from taskcompendium.pipeline.sources import raw_input_sha256
from verifyit.spec import McqSpec

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.finedna.genomeqa_overlap import (
    FINEDNA_REPO,
    HOLDOUT_FILE,
    RELEASE,
    SHARD,
    TASK_GROUP,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo

OPTION_LABEL = re.compile(r"^[ \t]*([A-Z])[).:][ \t]*", re.MULTILINE)
ANSWER_FORMAT = PlainText(
    instruction="End your response with ANSWER: <letter>, replacing <letter> with the letter of your chosen option."
)

# FineDNA leaves task_type empty for GenomeQA. Classify the question stem so choices cannot change its label.
QUESTION_WRAPPER = re.compile(
    r"solve the following|answer the following|options\b|[A-D][).:]|sequence\s*:|[ACGTN]{8,}", re.I
)
SUBTASK_PATTERNS = MappingProxyType(
    {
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
)


def subtask_id(prompt: str) -> str:
    """Identify the reviewed FineDNA question family for training selection."""
    for line in prompt.splitlines():
        question = line.strip()
        if not question or "answer:" in question.lower() or QUESTION_WRAPPER.match(question):
            continue
        for family, pattern in SUBTASK_PATTERNS.items():
            if re.search(pattern, question, re.I):
                return f"{TASK_GROUP}/{family}"
        break
    raise ValueError("Unrecognized FineDNA GenomeQA question family")


def is_genomeqa(data: Mapping[str, object], _context: ConversionContext) -> bool:
    return data["task_group"] == TASK_GROUP


@cache
def binary_eval_rows_by_prompt(source_revision: str, eval_revision: str) -> Mapping[str, tuple[int, ...]]:
    """Require an audit of both pinned releases before converting training prompts."""
    audit = json.loads(HOLDOUT_FILE.read_text())
    if audit["finedna_revision"] != source_revision or audit["genomeqa_revision"] != eval_revision:
        raise ValueError("Rebuild the GenomeQA holdouts for the new revisions")
    return MappingProxyType({digest: tuple(rows) for digest, rows in audit["binary_rows_by_prompt"].items()})


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    holdouts = binary_eval_rows_by_prompt(row.source.revision, EVAL_REVISION)
    prompt_digest = raw_input_sha256({"prompt": row.data["prompt"]})
    if (eval_rows := holdouts.get(prompt_digest)) is not None:
        references = ", ".join(f"{EVAL_REPO}@{EVAL_REVISION}/binary/train:{index}" for index in eval_rows)
        return unsupported("held_out_sequence", f"Contains a full input or its reverse complement from {references}")
    events = tuple(TextMessage.model_validate(turn) for turn in row.data["prompt"])
    labels = OPTION_LABEL.findall(events[-1].content)
    if not labels or "".join(labels) != string.ascii_uppercase[: len(labels)]:
        return source_defect("invalid_options", "FineDNA MCQ choices must be lettered consecutively from A")
    expected = row.data["answer_text"]
    if not isinstance(expected, str) or expected.strip().upper() not in labels:
        return source_defect("invalid_reference", "FineDNA MCQ answer_text must name a listed option")
    package = verifyit_package(
        McqSpec(expected=expected.strip().upper(), options=len(labels)),
        placement=GraderMachine(environment=required_grader_environment(context)),
    )
    task = conversation_task(row, events=events, package=package)
    # FineDNA sometimes specifies the answer format only in the system message.
    has_format = any("answer:" in event.content.lower() for event in events)
    return task.model_copy(
        update={
            "labels": {**task.labels, SUBSET_LABEL: subtask_id(events[-1].content)},
            "answer_format": task.answer_format if has_format else ANSWER_FORMAT,
        }
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                origin=SourceOrigin.HUGGINGFACEBIO,
                upstream_dataset="FineDNA",
                upstream_name="FineDNA",
                subset=TASK_GROUP,
                build_path="FineDNA RL mix",
                family="qa-multiple-choice",
                tags=("rlvr", "single-turn", "genomics"),
                data_restriction=DataRestriction.OPEN,
            ),
            config=CurationRecipe(
                name="finedna-genomeqa",
                source=HfSource(FINEDNA_REPO, RELEASE, (SHARD,), SourceFormat.PARQUET, select=is_genomeqa),
                convert=convert,
                version="6",
                intended_use=IntendedUse.TRAIN,
                controls=Controls(golden=reference_reply),
                grader=GRADER_PACKAGES,
            ),
            pipeline=process_rows,
        )
    ]
