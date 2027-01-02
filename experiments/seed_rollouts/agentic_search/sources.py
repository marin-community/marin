# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared definition of the two web-search sources in the seed-task pool.

The pool rows carry the upstream question or research request but no grader and no search environment.
This module defines the offline OpenResearcher retrieval environment, each source's answer grader,
the per-row prompt, and the support-bucket labels the pool rebuild writes.
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from shellbox.machine import CommandSemantics
from taskcompendium.models import (
    AnswerType,
    Boxed,
    ConversationInput,
    EnvironmentRequirements,
    ProviderRequirement,
    ResourceGroups,
    Source,
    StatedFormat,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)
from taskcompendium.openresearcher import (
    OPENRESEARCHER_ACTION_INTERFACE,
    openresearcher_tools,
)
from verifyit.spec import EmptyOutputPolicy, JudgeSpec, StripReasoningBlocks, spec_to_table

from experiments.post_training.task_curation.datasets.openresearcher.environment import ACTOR_IMAGE, RETRIEVAL

DEEP_RESEARCH_SOURCE = "artillerywu/DeepResearch-9K"
OPEN_DEEP_RESEARCH_SOURCE = "Alibaba-NLP/Open-DeepResearch"
SOURCES = (DEEP_RESEARCH_SOURCE, OPEN_DEEP_RESEARCH_SOURCE)

DEEP_RESEARCH_REVISION = "9eaf02da8608b91dc9440503ce10889160c14347"
OPEN_DEEP_RESEARCH_REVISION = "cb092ea6cfcfdfb4804cdcacb649c682a7d99959"
DEEP_RESEARCH_9K_FILE = "DeepResearch-9K/train-00000-of-00001.parquet"
DEEP_RESEARCH_HARD_FILE = "DeepResearch-Hard/train-00000-of-00001.parquet"
OPEN_DEEP_RESEARCH_FILE = "train.jsonl"

# The judge is the standard substitute on Together, as the standing source-judge-substitution rule names.
JUDGE_MODEL = "zai-org/GLM-5.3-Flash"
JUDGE_REQUEST_TIMEOUT = 300.0
JUDGE_TRANSPORT_ATTEMPTS = 6
JUDGE_TRANSPORT_BUDGET = 1800.0
JUDGE_MAX_COMPLETION_TOKENS = 8192
JUDGE_INCOMPLETE_RETRY_TOKENS = 16384

SUPPORT_THRESHOLD = 0.6
"""Share of the keyed/request distinctive terms the retrieved snippets must name."""
DISTINCTIVE_TERM_LENGTH = 5
"""The shortest Latin term an option or answer's support counts."""
ABSTENTION_TOKEN = "ABSTAIN"
ABSTENTION_REWARD = 0.25
"""Share a reply earns for explicitly abstaining; below correctness, above a wrong answer."""

SUPPORTED = "supported"
UNSUPPORTED_KEY = "unsupported-key"
NO_DISTINCTIVE_TERM = "no-distinctive-term"

NON_WORD = re.compile(r"[^a-z0-9]+")
CJK_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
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
{question}"""

DEEP_RESEARCH_PROMPT = f"""{SEARCH_INSTRUCTION}

If the retrieved evidence does not determine the answer, reply with exactly {ABSTENTION_TOKEN}.
Otherwise, answer the question concisely."""

OPEN_DEEP_RESEARCH_PROMPT = """Complete the user's research request using the offline search and get_document tools. The
search tool returns ranked documents from a frozen web corpus and get_document returns one complete document by its
docid. Issue one tool call at a time, and base the response on what the tools return.

Request:
{request}

If the retrieved evidence does not determine the answer, respond with exactly ABSTAIN.
Otherwise, deliver a complete, well-grounded response."""

ABSTENTION_PROMPT = """Your job is to look at a question, a gold target, and a predicted answer, and then
assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.

CORRECT: The answer fully matches or is equivalent to the gold target
INCORRECT: The answer contradicts or differs in meaning from the gold target
NOT_ATTEMPTED: Used only when the model refuses, omits, or explicitly states it does not know the answer
(e.g. empty response), or needs more context or tools to answer the question

Please note the following things:
- For grading questions where the gold target is a number, the predicted answer needs to be correct to the last
significant figure in the gold answer.
- The gold target may contain more information than the question. In such cases, the predicted answer only needs to
contain the information that is in the question.
- Do not punish predicted answers if they omit information that would be clearly inferred from the question, this
includes units of measurement.
- Do not punish for typos in people's name if it's clearly the same name.
- For coding questions, if the predicted answer is equivalent to the gold target (e.g. for coding questions where
placeholders or variable names are different but the answer is the same), it should be considered CORRECT.

Here is a new example. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the
answer.

Question: {question}
Gold target: {reference}
Predicted answer: {candidate}

Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: NOT_ATTEMPTED

Just return the letters "A", "B", or "C", with no text around it."""

OPEN_RESEARCH_PROMPT = """You are an impartial grader for open-ended research requests. Compare the candidate
response with the user request below. Judge whether the response provides a substantive, accurate, grounded and
complete answer to what was actually asked.

User request:
{reference}

Candidate response:
{candidate}

Grade the candidate response as one of:
A: CORRECT — the response directly and substantively addresses the request, is accurate and well-grounded in the
provided material, and covers the request's material parts.
B: INCORRECT — the response is wrong, off-topic, incomplete, incoherent, fabricates sources or facts, or otherwise
fails to address the request.
C: NOT_ATTEMPTED — the response explicitly states that the available evidence does not determine the answer and
abstains instead of answering.

Just return the letters "A", "B", or "C", with no text around it."""


def normalize(text: str) -> str:
    """Normalize text for term presence, keeping Latin words and CJK runs separately."""
    return " ".join(NON_WORD.sub(" ", unicodedata.normalize("NFKC", text).lower()).split())


def distinctive_terms(text: str) -> frozenset[str]:
    """The content-bearing terms of one answer or request.

    Latin terms are words of at least ``DISTINCTIVE_TERM_LENGTH`` characters outside ``STOPWORDS``. CJK runs are
    represented by adjacent character bigrams, because a corpus that mentions the same phrase shares those.
    """
    lowered = unicodedata.normalize("NFKC", text).lower()
    terms: set[str] = {
        word
        for word in NON_WORD.sub(" ", lowered).split()
        if len(word) >= DISTINCTIVE_TERM_LENGTH and word not in STOPWORDS
    }
    for run in CJK_RUN.findall(lowered):
        if len(run) == 1:
            terms.add(run)
        else:
            terms.update(run[index : index + 2] for index in range(len(run) - 1))
    return frozenset(terms)


def support(evidence: str, terms: frozenset[str]) -> float:
    """Share of ``terms`` present in the retrieved evidence."""
    if not terms:
        return 0.0
    present = distinctive_terms(evidence)
    return round(len(terms & present) / len(terms), 6)


def support_bucket(terms: int, value: float) -> str:
    """The bucket from the term count and support share, uniformly with the MCQA corpus work."""
    if terms == 0:
        return NO_DISTINCTIVE_TERM
    if value < SUPPORT_THRESHOLD:
        return UNSUPPORTED_KEY
    return SUPPORTED


def is_cjk_request(text: str) -> bool:
    cjk = sum(len(run) for run in CJK_RUN.findall(text))
    return cjk > 0 and cjk * 4 >= len(text.strip())


def research_environment() -> EnvironmentRequirements:
    """The actor machine that serves the pinned offline corpus and nothing else."""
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


def judge_common() -> dict[str, Any]:
    """The declared standard judge settings shared by both sources."""
    return {
        "model": JUDGE_MODEL,
        "request_timeout": JUDGE_REQUEST_TIMEOUT,
        "transport_attempts": JUDGE_TRANSPORT_ATTEMPTS,
        "transport_budget": JUDGE_TRANSPORT_BUDGET,
        "max_completion_tokens": JUDGE_MAX_COMPLETION_TOKENS,
        "incomplete_retry_tokens": JUDGE_INCOMPLETE_RETRY_TOKENS,
        "strip_reasoning_blocks": True,
        "candidate_steps": (StripReasoningBlocks(),),
        "empty_output": EmptyOutputPolicy.GRADE,
    }


def deep_research_grader(question: str, answer: str) -> VerifyitGrader:
    """Reference answer graded by the standard judge, with explicit abstention credit."""
    spec = JudgeSpec(
        references=(answer,),
        question=question,
        rubric="labels",
        prompt_template=ABSTENTION_PROMPT,
        label_scores={"A": 1.0, "B": 0.0, "C": ABSTENTION_REWARD},
        exact_gate_answers=(ABSTENTION_TOKEN,),
        exact_gate_label="C",
        label_scan="lines",
        **judge_common(),
    )
    return VerifyitGrader(mode="judge", parameters=_spec_table(spec))


def open_deep_research_grader(request: str) -> VerifyitGrader:
    """Open-ended research request judged against the source's own request text."""
    spec = JudgeSpec(
        references=(request,),
        rubric="labels",
        prompt_template=OPEN_RESEARCH_PROMPT,
        label_scores={"A": 1.0, "B": 0.0, "C": ABSTENTION_REWARD},
        exact_gate_answers=(ABSTENTION_TOKEN,),
        exact_gate_label="C",
        label_scan="lines",
        **judge_common(),
    )
    return VerifyitGrader(mode="judge", parameters=_spec_table(spec))


def _spec_table(spec: JudgeSpec) -> dict[str, Any]:
    """The JSON-safe parameters table a VerifyitGrader stores, without its mode key."""
    table = spec_to_table(spec)
    table.pop("mode")
    return table


def deep_research_prompt(question: str) -> str:
    return DEEP_RESEARCH_PROMPT.format(question=question.strip())


def open_deep_research_prompt(request: str) -> str:
    return OPEN_DEEP_RESEARCH_PROMPT.format(request=request.strip())


def build_task_spec(
    *,
    row_key: str,
    source: str,
    revision: str,
    upstream_row: str,
    prompt: str,
    grader: VerifyitGrader,
    answer_format: Boxed | StatedFormat,
    labels: dict[str, str],
) -> TaskSpec:
    """A canonical TaskSpec for one pool row, with the offline search provider and its tools bound."""
    return TaskSpec(
        id=row_key,
        source=Source(
            dataset=source,
            revision=revision,
            row=upstream_row,
            importer_revision="agentic-search-2026.12.23.1",
        ),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=research_environment(),
        interaction_tools=openresearcher_tools(RETRIEVAL),
        answer_type=AnswerType.TEXT,
        answer_format=answer_format,
        grader=grader,
        resources=ResourceGroups(),
        tags=("eval", "offline-search"),
        labels=labels,
    )


@dataclass(frozen=True)
class SourceRow:
    """One row of either web-search source after joining its upstream reference."""

    index: int
    task_id: str
    pool_task_key: str
    source: str
    upstream_row: str
    question: str
    answer: str | None


def deep_research_task_id(index: int) -> str:
    return f"artillerywu_deepresearch_9k:{index}"


def open_deep_research_task_id(index: int) -> str:
    return f"alibaba_nlp_open_deepresearch:{index}"
