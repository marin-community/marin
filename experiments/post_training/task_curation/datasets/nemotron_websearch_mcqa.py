# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The pinned web-search MCQA population, repaired to an offline multiple-choice task set.

The upstream rows are self-contained multiple-choice questions: ``responses_create_params.input``
carries the question and its labeled options, and ``expected_answer`` names the option letter.
The only credential-bound part of the source is the Google Search and browse tool binding its
system prompt advertises; the pinned population ships no evidence documents to retrieve, so the
repair keeps the graded contract and drops the tools. Each task asks for one option letter and is
graded in process, at train and eval time, with no tool provider, image or third-party key.

The frozen offline evidence snapshot built from this pin lives under ``CORPUS_ROOT``; see
``experiments/post_training/task_curation/scripts/nemotron_websearch_corpus.py``.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import answer_task, source_defect
from taskcompendium.convert.delivery import rewritten_task
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import Controls, reference_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from verifyit.spec import McqExtraction, McqSpec

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "nvidia/Nemotron-RL-knowledge-web_search-mcqa"
REVISION = "41028dbc9e06eb388ba99f9fb7a0078123b564c3"
FILE = "mcqa_search.jsonl"
SOURCE_ID = "Nemotron:Nemotron-RL-knowledge-web_search-mcqa"
CORPUS_ROOT = "s3://marin-us-east-02a/marin/rl-data/atlas/offline-search/nemotron-web-search-mcqa"
CORPUS_VERSION = "2026.12.22.1"
OPTION_LINE = re.compile(r"^[ \t]*([A-Z])[.):][ \t]", re.MULTILINE)
"""One labeled option line, as the source writes them (``A: text``)."""

OFFLINE_REPAIR_RUBRIC = """
Require the complete question, every labeled option, and a reference that selects exactly one of them.

Weigh each option on its own: overlapping or synonymous options and premises that cannot decide between
them are concrete defects. Specialized medical, scientific or legal knowledge is allowed; unsupported
specificity and fabricated distinctions between near-identical options are not.

The task grades one option letter in process. A reply that states no letter, or a letter outside the
listed options, scores zero.
"""


def labeled_choices(question: str) -> tuple[str, ...]:
    """The contiguous option labels that close the question, beginning at ``A``.

    Raises ``ValueError`` when the labels are absent, out of order, or repeat.
    """
    labels = tuple(match.group(1) for match in OPTION_LINE.finditer(question))
    expected = tuple(chr(ord("A") + index) for index in range(len(labels)))
    if len(labels) < 2 or labels != expected:
        raise ValueError(f"Expected contiguous option labels from A, found {labels!r}")
    return labels


@dataclass(frozen=True)
class McqaContract:
    """The graded contract of one pinned row."""

    question: str
    expected: str
    options: int


def mcqa_contract(row: Mapping[str, Any]) -> McqaContract | ImportRejection:
    """The question, keyed letter and option count of one pinned row."""
    params = row.get("responses_create_params")
    question = params.get("input") if isinstance(params, Mapping) else None
    answer = row.get("expected_answer")
    if not isinstance(question, str) or not question.strip():
        return source_defect("missing_question", "responses_create_params.input must be a nonempty question")
    try:
        labels = labeled_choices(question)
    except ValueError as error:
        return source_defect("unsupported_choice_contract", str(error))
    letter = answer.strip().upper() if isinstance(answer, str) else None
    if letter not in labels:
        return source_defect("invalid_reference", f"The key must name a listed option: {answer!r}")
    return McqaContract(question=question.strip(), expected=letter, options=len(labels))


def answerable_prompt(question: str, options: int) -> str:
    """The question with the answer convention the source states and the grader reads."""
    last = chr(ord("A") + options - 1)
    return f"{question}\n\nReturn one option letter from A through {last} inside \\boxed{{}}."


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Convert one pinned row into a tool-free multiple-choice task."""
    contract = mcqa_contract(row.data)
    if isinstance(contract, ImportRejection):
        return contract
    # The source states its answer as one option letter; the final-choice extraction reads that
    # letter from a reasoning reply instead of requiring the reply to be the letter alone.
    task = answer_task(
        row,
        prompt=answerable_prompt(contract.question, contract.options),
        spec=McqSpec(contract.expected, options=contract.options, extraction=McqExtraction.FINAL_CHOICE),
    )
    original = row.data["responses_create_params"]["input"]
    reason = (
        "Replace the source's Google Search and browse tool binding with the offline letter convention; "
        "the question and its options are the source text"
    )
    tagged = task.model_copy(update={"tags": ("qa", "mcq", "nemotron", "offline")})
    return rewritten_task(tagged, original=original, reason=reason)


def source() -> RlDataSource[CurationRecipe]:
    info = SourceInfo(
        origin=SourceOrigin.NEMOTRON,
        upstream_dataset="Nemotron-RL-knowledge-web_search-mcqa",
        upstream_name="Nemotron-RL-knowledge-web_search-mcqa",
        build_path=f"offline MCQA repair {CORPUS_VERSION}",
        data_restriction=DataRestriction.OPEN,
        upstream_url=f"https://huggingface.co/datasets/{DATASET}",
        family="multiple-choice",
        tags=("mcqa", "knowledge", "offline", "license:cc-by-4.0"),
        task_format=TaskFormat.TASKCOMPENDIUM,
        daytona_snapshot_count=0,
        daytona_execution_failures=0,
        daytona_count_basis=(
            "No task declares an image: every task is a single-message prompt graded in process by the "
            "option-letter comparator, with empty environment requirements and no tool providers"
        ),
        notes=(
            "Repaired from the 2026-11-23 third-party-credential exclusion (issue "
            "https://github.com/marin-community/marin/issues/12082): the pinned config bound this "
            "population to a Google Custom Search server that requires google_api_key and google_cx. The "
            "pinned rows are self-contained multiple-choice questions, so the repair keeps the question, "
            "its labeled options and the keyed letter, drops the search and browse tools, and grades one "
            "option letter in process. No credential, tool provider or image is needed at train or eval "
            "time. The frozen offline snapshot of the pin and the per-task evidence records are at "
            f"{CORPUS_ROOT}/{CORPUS_VERSION}/manifest.json."
        ),
    )
    return RlDataSource(
        info=info,
        config=CurationRecipe(
            name="nemotron-web-search-mcqa",
            source=HfSource(DATASET, REVISION, (FILE,), SourceFormat.JSONL),
            convert=convert,
            version="1",
            intended_use=IntendedUse.TRAIN,
            rubric=OFFLINE_REPAIR_RUBRIC,
            controls=Controls(golden=reference_reply),
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [source()]
