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

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from shellbox.machine import CommandSemantics
from taskcompendium.convert.answers import answer_task, source_defect
from taskcompendium.convert.delivery import rewritten_task
from taskcompendium.models import EnvironmentRequirements, ProviderRequirement, TaskSpec
from taskcompendium.openresearcher import OPENRESEARCHER_ACTION_INTERFACE, openresearcher_tools
from taskcompendium.pipeline.controls import Controls, reference_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from rigging.filesystem.storage_path import StoragePath
from verifyit.spec import McqExtraction, McqSpec

from experiments.post_training.task_curation.datasets.openresearcher.environment import ACTOR_IMAGE, RETRIEVAL
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "nvidia/Nemotron-RL-knowledge-web_search-mcqa"
REVISION = "41028dbc9e06eb388ba99f9fb7a0078123b564c3"
FILE = "mcqa_search.jsonl"
SOURCE_ID = "Nemotron:Nemotron-RL-knowledge-web_search-mcqa"
CORPUS_ROOT = "s3://marin-us-east-02a/marin/rl-data/atlas/offline-search/nemotron-web-search-mcqa"
CORPUS_VERSION = "2026.12.23.2"
SUPPORT_SNAPSHOT = f"{CORPUS_ROOT}/{CORPUS_VERSION}/evidence/tasks.jsonl"
"""The retrieval record of the corpus the served image carries, which decides each task's bucket."""

SUPPORT_SNAPSHOT_SHA256 = "b79a6b45fd2583e6684825030b20758b45077a67a10853c05de7b40bf54167c4"
SUPPORT_THRESHOLD = 0.6
"""The keyed support below which a task's evidence does not carry the answer."""

ABSTENTION_OPTION = "The evidence available does not determine the answer."
"""The option a reply selects when the retrieved evidence does not decide the question.

SimpleQA grades a reply correct, incorrect or not attempted, and its F-score weighs an incorrect
answer twice an abstention (``2c / (2c + 2i + n)``), so abstaining costs less than a wrong guess. A
per-task reward cannot copy a 0.5 share: with five choices a model could abstain on every task and
collect half credit. Scoring abstention at the chance rate of the original options keeps the ordering
key > abstention > wrong while making abstention worth exactly a blind guess, so a calibrated model
abstains only when its own probability of the key is below chance.
"""

SUPPORTED = "supported"
UNSUPPORTED_KEY = "unsupported-key"
NO_DISTINCTIVE_TERM = "no-distinctive-term"

OPTION_LINE = re.compile(r"^[ \t]*([A-Z])[.):][ \t]", re.MULTILINE)
"""One labeled option line, as the source writes them (``A: text``)."""

NON_WORD = re.compile(r"[^a-z0-9]+")
DISTINCTIVE_TERM_LENGTH = 5
"""The shortest term an option's support counts; shorter words carry no discriminating content."""

STOPWORDS = frozenset(
    """
    about above after again against along among another because before being below between both cannot could
    during either every their there these they this those through under until where which while with would
    without other should still such than that them then when what whose will your
    """.split()
)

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


def normalize(text: str) -> str:
    """Lowercase words, space separated, so a term is found as a word rather than a substring."""
    return " " + NON_WORD.sub(" ", text.lower()).strip() + " "


def distinctive_terms(option: str) -> frozenset[str]:
    """An option's content words, which are what a supporting document must mention."""
    words = normalize(option).split()
    return frozenset(word for word in words if len(word) >= DISTINCTIVE_TERM_LENGTH and word not in STOPWORDS)


def support_bucket(keyed_terms: int, keyed_support: float) -> str:
    """How well the served corpus carries one row, from the measurement's own two numbers.

    ``no-distinctive-term`` is a keyed option with no content word at all, where the measurement has
    nothing to count; ``unsupported-key`` one whose retrieved documents do not reach the threshold;
    ``supported`` one that does.
    """
    if keyed_terms == 0:
        return NO_DISTINCTIVE_TERM
    if keyed_support < SUPPORT_THRESHOLD:
        return UNSUPPORTED_KEY
    return SUPPORTED


def row_support_bucket(row: str, contract: "McqaContract") -> str:
    """The bucket of one source row, read from the pinned snapshot of the corpus it searches."""
    keyed = dict(contract.options)[contract.expected]
    record = support_records().get(row)
    if record is None:
        raise ValueError(f"{row}: the pinned support snapshot has no record for this row")
    return support_bucket(len(distinctive_terms(keyed)), record["support"][contract.expected])


@lru_cache(maxsize=1)
def support_records() -> dict[str, dict[str, Any]]:
    """Each row's retrieval record from the pinned snapshot, refusing bytes that are not that revision."""
    data = StoragePath(SUPPORT_SNAPSHOT).read_bytes()
    if (digest := hashlib.sha256(data).hexdigest()) != SUPPORT_SNAPSHOT_SHA256:
        raise ValueError(f"{SUPPORT_SNAPSHOT}: SHA-256 {digest} is not the pinned {SUPPORT_SNAPSHOT_SHA256}")
    return {record["row"]: record for record in (json.loads(line) for line in data.splitlines())}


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


def abstention_letter(options: int) -> str:
    """The letter of the option that follows the source's own, which states the evidence is not enough."""
    return chr(ord("A") + options)


def abstention_share(options: int) -> float:
    """The share a reply that selects the abstention option earns: the chance rate of the source's options."""
    return round(1 / options, 6)


def question_with_abstention(contract: "McqaContract") -> str:
    """The question with its options and the abstention option, as the task shows it."""
    return f"{contract.question}\n{abstention_letter(len(contract.options))}: {ABSTENTION_OPTION}"


def mcq_spec(contract: "McqaContract") -> McqSpec:
    """The graded contract of one converted row: the source's options plus the abstention option."""
    return McqSpec(
        contract.expected,
        options=len(contract.options) + 1,
        extraction=McqExtraction.FINAL_CHOICE,
        option_texts=tuple(text for _, text in contract.options) + (ABSTENTION_OPTION,),
        abstention=abstention_letter(len(contract.options)),
        abstention_reward=abstention_share(len(contract.options)),
    )


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Convert one pinned row into a multiple-choice task over the offline corpus."""
    contract = mcqa_contract(row.data)
    if isinstance(contract, ImportRejection):
        return contract
    # The abstention option joins the source's options, so a reply can say the retrieved evidence does
    # not decide the question instead of guessing. It earns the chance rate of the source's own options.
    # The source states its answer as one option letter; the final-choice extraction reads that
    # letter from a reasoning reply instead of requiring the reply to be the letter alone.
    spec = mcq_spec(contract)
    task = answer_task(
        row,
        prompt=SEARCH_INSTRUCTION.format(question=question_with_abstention(contract), last=spec.abstention),
        spec=spec,
    )
    bucket = row_support_bucket(row.source.row, contract)
    bound = task.model_copy(
        update={
            "environment_requirements": research_environment(),
            "interaction_tools": openresearcher_tools(RETRIEVAL),
            "tags": ("qa", "mcq", "nemotron", "offline", "web-search"),
            "labels": {
                "retrieval_corpus": RETRIEVAL.corpus_revision,
                "retrieval_index": RETRIEVAL.index_manifest_sha256,
                "retrieval_support": bucket,
                "abstention_reward": str(abstention_share(len(contract.options))),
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
            f"{CORPUS_ROOT}/{CORPUS_VERSION}/manifest.json. On the pinned general web crawl every question "
            "retrieves five documents, the keyed option clears 60% distinctive-term support in 1215 of 2929 "
            "tasks, and it is the best-supported option in only 429, because its mean support (0.4968) does not "
            "exceed an offered alternative's (0.5001). A license-checked corpus of English Wikipedia and arXiv "
            "metadata (8,407,300 documents, "
            f"{CORPUS_ROOT}/corpus/2026.12.23.2, index bm25-index/2026.12.23.1) raises that support to 1712 of "
            "2929 and 0.5976 against an alternative's 0.5916, in a 29.4 GB index instead of 61.5 GB; it does "
            "not change discrimination, because half of a keyed option's distinctive terms also occur in its "
            "own distractors. Every task therefore offers a final abstention option, paid the chance rate of "
            "the source's options (1/n), and carries the corpus's bucket for it as a label: 1712 supported, "
            "1063 unsupported-key and 154 no-distinctive-term under the served corpus. The per-task measurement "
            "behind those labels is evidence/unsupported.jsonl. Selecting or replacing the served corpus is a "
            "separate decision from this repair, and needs an actor image that carries the new index."
        ),
    )
    return RlDataSource(
        info=info,
        config=CurationRecipe(
            name="nemotron-web-search-mcqa",
            source=HfSource(DATASET, REVISION, (FILE,), SourceFormat.JSONL),
            convert=convert,
            version="3",
            intended_use=IntendedUse.TRAIN,
            rubric=OFFLINE_RETRIEVAL_RUBRIC,
            controls=Controls(golden=reference_reply),
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [source()]
