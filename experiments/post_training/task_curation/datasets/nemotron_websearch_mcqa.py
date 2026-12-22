# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The pinned web-search MCQA population, served on the offline BM25 retrieval corpus.

The upstream rows are self-contained multiple-choice questions whose original system prompt advertised
a Google search and browse tool bound to a third-party search key. The repair keeps the question, its
labeled options, the keyed letter and the search-and-browse shape, and binds retrieval to the pinned
offline OpenResearcher corpus: ``search`` returns ranked snippets and ``get_document`` returns one
complete document, both served inside the actor machine from a frozen Lucene index. No search
credential, host tool server or network destination exists at train or eval time.

The frozen evidence snapshot — the pinned rows, one retrieval record per task, and the measured
coverage — is published under ``CORPUS_ROOT``; see
``experiments/post_training/task_curation/scripts/nemotron_websearch_corpus.py``.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from shellbox.machine import CommandSemantics
from taskcompendium.convert.answers import answer_task, source_defect
from taskcompendium.convert.delivery import rewritten_task
from taskcompendium.models import EnvironmentRequirements, ProviderRequirement, TaskSpec
from taskcompendium.openresearcher import (
    OPENRESEARCHER_ACTION_INTERFACE,
    OpenResearcherState,
    openresearcher_tools,
)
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
CORPUS_VERSION = "2026.12.22.2"
ACTOR_IMAGE = (
    "ghcr.io/marin-community/rl-data-openresearcher"
    "@sha256:ff448d3a683247068454eaa67ee7e25e75b5357ee74e80696b5df18d15e016fa"
)
"""The pinned full-index retrieval image the OpenResearcher research tasks already run."""

RETRIEVAL = OpenResearcherState(
    implementation_revision="036cceab31e06844720488fd29e504d479777f05",
    corpus_revision="8367703babe6e080899a48782f365c284c32b668",
    index_manifest_sha256="3203f0e6387c2e6a3e7509a5d4261cbce2c8e263abb0b72bf2eb580f1929f177",
    tokenizer_revision="c1899de289a04d12100db370d81485cdf75e47ca",
    top_k=5,
    snippet_max_tokens=512,
    include_get_document=True,
)
"""The pinned offline corpus these tasks search; it is the corpus the research tasks already pin."""

OPTION_LINE = re.compile(r"^[ \t]*([A-Z])[.):][ \t]", re.MULTILINE)
"""One labeled option line, as the source writes them (``A: text``)."""

SEARCH_INSTRUCTION = """Answer the question using the offline search and get_document tools. The search tool returns
ranked documents from a frozen web corpus and get_document returns one complete document by its docid. Issue one tool
call at a time, and support the answer with what the tools return.

Question:
{question}

Return one option letter from A through {last} inside \\boxed{{}}."""

OFFLINE_RETRIEVAL_RUBRIC = """
Require the complete question, every labeled option, and a reference that selects exactly one of them.

Weigh each option on its own: overlapping or synonymous options and premises that cannot decide between
them are concrete defects. Specialized medical, scientific or legal knowledge is allowed; unsupported
specificity and fabricated distinctions between near-identical options are not.

The task grades one option letter in process. A reply that states no letter, or a letter outside the
listed options, scores zero.
"""


def labeled_choices(question: str) -> tuple[tuple[str, str], ...]:
    """The option labels and their text, in order, beginning at ``A``.

    Raises:
        ValueError: The labels are absent, out of order, or repeat.
    """
    matches = list(OPTION_LINE.finditer(question))
    labels = tuple(match.group(1) for match in matches)
    expected = tuple(chr(ord("A") + index) for index in range(len(labels)))
    if len(labels) < 2 or labels != expected:
        raise ValueError(f"Expected contiguous option labels from A, found {labels!r}")
    texts = tuple(
        question[match.end() : matches[index + 1].start() if index + 1 < len(matches) else len(question)].strip()
        for index, match in enumerate(matches)
    )
    return tuple(zip(labels, texts, strict=True))


def question_stem(question: str) -> str:
    """The question before its first option line."""
    match = OPTION_LINE.search(question)
    return (question[: match.start()] if match else question).strip()


@dataclass(frozen=True)
class McqaContract:
    """The graded contract of one pinned row."""

    question: str
    expected: str
    options: tuple[tuple[str, str], ...]


def mcqa_contract(row: Mapping[str, Any]) -> McqaContract | ImportRejection:
    """The question, keyed letter and labeled options of one pinned row."""
    params = row.get("responses_create_params")
    question = params.get("input") if isinstance(params, Mapping) else None
    answer = row.get("expected_answer")
    if not isinstance(question, str) or not question.strip():
        return source_defect("missing_question", "responses_create_params.input must be a nonempty question")
    try:
        options = labeled_choices(question)
    except ValueError as error:
        return source_defect("unsupported_choice_contract", str(error))
    letter = answer.strip().upper() if isinstance(answer, str) else None
    if letter not in {label for label, _ in options}:
        return source_defect("invalid_reference", f"The key must name a listed option: {answer!r}")
    return McqaContract(question=question.strip(), expected=letter, options=options)


def research_environment() -> EnvironmentRequirements:
    """The actor machine that serves the pinned corpus and nothing else."""
    return EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=ACTOR_IMAGE,
        working_directory="/app",
        tool_providers={
            "retrieval": ProviderRequirement(
                action_interface=OPENRESEARCHER_ACTION_INTERFACE,
                initial_state=RETRIEVAL.model_dump(mode="json"),
            )
        },
    )


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Convert one pinned row into a multiple-choice task over the offline corpus."""
    contract = mcqa_contract(row.data)
    if isinstance(contract, ImportRejection):
        return contract
    last = contract.options[-1][0]
    # The source states its answer as one option letter; the final-choice extraction reads that
    # letter from a reasoning reply instead of requiring the reply to be the letter alone.
    task = answer_task(
        row,
        prompt=SEARCH_INSTRUCTION.format(question=contract.question, last=last),
        spec=McqSpec(
            contract.expected,
            options=len(contract.options),
            extraction=McqExtraction.FINAL_CHOICE,
            option_texts=tuple(text for _, text in contract.options),
        ),
    )
    bound = task.model_copy(
        update={
            "environment_requirements": research_environment(),
            "interaction_tools": openresearcher_tools(RETRIEVAL),
            "tags": ("qa", "mcq", "nemotron", "offline", "web-search"),
            "labels": {
                "retrieval_corpus": RETRIEVAL.corpus_revision,
                "retrieval_index": RETRIEVAL.index_manifest_sha256,
            },
        }
    )
    original = row.data["responses_create_params"]["input"]
    reason = (
        "Replace the source's Google Search and browse binding with the offline corpus's search and "
        "get_document tools; the question and its options are the source text"
    )
    return rewritten_task(bound, original=original, reason=reason)


def source() -> RlDataSource[CurationRecipe]:
    info = SourceInfo(
        origin=SourceOrigin.NEMOTRON,
        upstream_dataset="Nemotron-RL-knowledge-web_search-mcqa",
        upstream_name="Nemotron-RL-knowledge-web_search-mcqa",
        build_path=f"offline BM25 retrieval {CORPUS_VERSION}",
        data_restriction=DataRestriction.OPEN,
        upstream_url=f"https://huggingface.co/datasets/{DATASET}",
        family="multiple-choice",
        tags=("mcqa", "knowledge", "offline", "web-search", "license:cc-by-4.0"),
        task_format=TaskFormat.TASKCOMPENDIUM,
        daytona_snapshot_count=0,
        daytona_execution_failures=0,
        daytona_count_basis=(
            "No task declares a snapshot: every task runs the pinned offline retrieval image, whose "
            "index is already qualified on the OpenResearcher population, and grades one option letter "
            "in process"
        ),
        notes=(
            "Repaired from the 2026-11-23 third-party-credential exclusion (issue "
            "https://github.com/marin-community/marin/issues/12082): the pinned config bound this population "
            "to a Google Custom Search server that requires google_api_key and google_cx. The repair keeps the "
            "question, its labeled options, the keyed letter and the search-and-browse tool shape, and binds "
            "retrieval to the pinned offline OpenResearcher corpus instead of a live search key. The frozen "
            f"evidence snapshot, its per-task retrieval records and the measured coverage are at "
            f"{CORPUS_ROOT}/{CORPUS_VERSION}/manifest.json. The corpus answers this population weakly: every "
            "question retrieves five documents, the keyed option clears 60% distinctive-term support in "
            "1215 of 2929 tasks, and it is the best-supported option in only 429, because its mean support "
            "(0.4968) does not exceed an offered alternative's (0.5001). The tasks are therefore tool-dependent "
            "as written only for the minority the corpus discriminates; selecting or replacing the corpus is a "
            "separate decision from this repair."
        ),
    )
    return RlDataSource(
        info=info,
        config=CurationRecipe(
            name="nemotron-web-search-mcqa",
            source=HfSource(DATASET, REVISION, (FILE,), SourceFormat.JSONL),
            convert=convert,
            version="2",
            intended_use=IntendedUse.TRAIN,
            rubric=OFFLINE_RETRIEVAL_RUBRIC,
            controls=Controls(golden=reference_reply),
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [source()]
