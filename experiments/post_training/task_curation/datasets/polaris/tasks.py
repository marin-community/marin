# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""POLARIS-53K training intake with per-answer-type contracts.

Each row's reference answer selects its contract at conversion (marin#12792): a choice
reference grades its option letter, a word reference grades normalized exact text, several
independent values grade as one unordered set through the verifyit math comparator, and every
other mathematical reference grades as a boxed value. References a stock grader cannot carry —
proof requests, piecewise ``cases`` answers, choice references without a usable option list,
and references the math parser rejects — drop with their counts recorded by rejection reason.

Rows verified as defective by the #105 control audit (``WRONG_REFERENCE_ROWS``,
``MULTIPART_PROMPT_ROWS``) and by the systematic in-region ``GLM-5.3-Flash`` audit
(``drop_locators_v1.parquet``: ``MULTI_PARTIAL_KEY`` and ``MISSING_FIGURE``) drop ahead of
contract selection under their own defect reasons.
"""

import re
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import (
    answer_task,
    math_answer_task,
    source_defect,
    unsupported,
)
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import reference_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow
from verifyit.modes.grade_math import math_reference_choice
from verifyit.spec import ExactSpec, MathSpec, MathType, McqExtraction, McqSpec

from experiments.post_training.task_curation.datasets.polaris.drop_filter import (
    AuditedDrop,
    load_audited_drops,
    rejection_for_drop,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

REVISION = "296f8e34132e63f4a1d70e0dcc8bddebb43f03e4"
UPSTREAM = "https://github.com/ChenxinAn-fdu/POLARIS"
SCORER_REVISION = "eda12fe22dd83aca59ec46a67147240dc483f62b"

# Upstream locators verified as defective in the #105 control audit
# (marin#12792 issuecomment-7410765321), keyed by the row's locator in the pinned revision.
WRONG_REFERENCE_ROWS = frozenset(
    {
        "polaris-data-53K.jsonl:4342",  # reference 606, correct 303
        "polaris-data-53K.jsonl:9819",  # reference 10 counts an exclusive-between as inclusive
        "polaris-data-53K.jsonl:20806",  # reference 24\sqrt{3}, correct 48\sqrt{3}
        "polaris-data-53K.jsonl:22571",  # reference 50, three valid solutions
        "polaris-data-53K.jsonl:25716",  # reference 30, correct 20^\circ
        "polaris-data-53K.jsonl:31048",  # reference 59 counts a half-open interval
        "polaris-data-53K.jsonl:50017",  # reference (2, 4, 133), three valid solutions
        "polaris-data-53K.jsonl:32363",  # pmatrix row separators double-escaped
        "polaris-data-53K.jsonl:32597",  # \sqrt{3} double-escaped
        "polaris-data-53K.jsonl:40299",  # month reference truncated to 'jan'
        "polaris-data-53K.jsonl:42502",  # month reference truncated to 'jan'
        "polaris-data-53K.jsonl:45621",  # month reference truncated to 'jan'
        "polaris-data-53K.jsonl:46901",  # month reference truncated to 'jan'
    }
)
MULTIPART_PROMPT_ROWS = frozenset(
    {
        "polaris-data-53K.jsonl:1580",  # (1) probability, (2) expectation
        "polaris-data-53K.jsonl:2701",  # (1)-(2) digit-deletion turns
        "polaris-data-53K.jsonl:4823",  # (1)-(2) set conditions with a proof demand
        "polaris-data-53K.jsonl:15675",  # solve equations (1)-(4)
        "polaris-data-53K.jsonl:16649",  # (1)-(2) sub-questions
        "polaris-data-53K.jsonl:17150",  # line integral over 3 paths
        "polaris-data-53K.jsonl:21872",  # (1)-(2) sub-questions
        "polaris-data-53K.jsonl:21978",  # (1)-(2) sub-questions
        "polaris-data-53K.jsonl:23162",  # (1)-(2) driving-license exam chances
        "polaris-data-53K.jsonl:26402",  # a)/b) sub-questions
        "polaris-data-53K.jsonl:27389",  # a)/b) sub-questions
        "polaris-data-53K.jsonl:49142",  # (1) minimum, (2) maximum
        "polaris-data-53K.jsonl:50500",  # (1)-(2) sub-questions
        "polaris-data-53K.jsonl:52446",  # a) mean, b) show product
    }
)

PROOF_DEMAND = re.compile(r"\b(?:prove|show)\s+that\b", re.IGNORECASE)
QED_MARKER = re.compile(r"\\(?:square|blacksquare)|\\ qed\b")
PIECEWISE = re.compile(r"\\begin\{cases\}|\\text\{\s*(?:if|else)\b|\b(?:if|else)\b.*\b(?:if|else)\b")
WORD_REFERENCE = re.compile(r"[A-Za-z][A-Za-z.'\- ]*")
WORD_LETTERS = re.compile(r"[A-Za-z]")
SEVERAL_VALUES = re.compile(r"\s+(?:and|or)\s+")
AMC_OPTION = re.compile(
    r"\\textbf\{\(([A-J])\)\s*(\\?\s*\}?)" r"((?:(?!\\textbf\{).)+?)" r"(?=\\textbf\{\(|$)",
    re.DOTALL,
)

RUBRIC = """
Assess the complete original problem and reference answer independently. Preserve domains,
LaTeX, and the released difficulty estimate; the estimate is model performance, not truth.

Each task carries one answer contract its reference selects: a boxed mathematical value, an
option letter with its listed choices, boxed exact words, or a JSON list of values. Check that
the reference satisfies its own contract and the problem asks for exactly what it grades.

A reference that no contract can carry is dropped at conversion, not graded permissively.
Check missing premises, malformed references and contradictions without repairing the source.
"""


@lru_cache(maxsize=1)
def _cached_audited_drops() -> dict[str, AuditedDrop]:
    return load_audited_drops()


def _plain_option(value: str) -> str:
    """An option's text with its LaTeX spacing and text wrappers removed."""
    value = value.replace("\\qquad", " ").replace("\\quad", " ").replace("$", "")
    value = re.sub(r"^\s*\\\s*", "", value.strip())
    for command in ("text", "mathrm", "mbox"):
        value = re.sub(r"\\" + command + r"\{([^}]*)\}", r"\1", value)
    return re.sub(r"\s+", " ", value).strip()


def _options(problem: str) -> dict[str, str]:
    """The problem's labeled multiple-choice options, keyed by letter."""
    return {match.group(1): _plain_option(match.group(3)) for match in AMC_OPTION.finditer(problem)}


def _consecutive(options: dict[str, str]) -> bool:
    letters = sorted(options)
    return letters == [chr(65 + index) for index in range(len(letters))]


def _several_members(reference: str) -> list[str]:
    return [member.strip() for member in SEVERAL_VALUES.split(reference) if member.strip()]


def _evidence(row: RawRow, problem: str, answer: str) -> dict[str, Any]:
    return {
        "problem": problem,
        "answer": answer,
        "difficulty": row.data.get("difficulty"),
        "upstream": UPSTREAM,
        "scorer_revision": SCORER_REVISION,
    }


def convert(
    row: RawRow,
    _context: ConversionContext,
    *,
    audited_drops: Mapping[str, AuditedDrop] | None = None,
) -> TaskSpec | ImportRejection:
    """Bind the contract the reference answer selects, or reject the row with its reason."""
    locator = row.source.row
    if locator in WRONG_REFERENCE_ROWS:
        return source_defect("invalid_reference", "The #105 control audit verified this reference as wrong")
    if locator in MULTIPART_PROMPT_ROWS:
        return source_defect(
            "multipart_prompt_single_reference", "One scalar reference cannot grade every part of this prompt"
        )
    drops = _cached_audited_drops() if audited_drops is None else audited_drops
    audited = drops.get(locator)
    if audited is not None:
        return rejection_for_drop(audited)

    problem, answer = row.data.get("problem"), row.data.get("answer")
    if not isinstance(problem, str) or not problem.strip() or not isinstance(answer, str) or not answer.strip():
        return source_defect("missing_prompt_or_reference", "problem and answer must be nonempty strings")
    prompt, reference = problem.strip(), answer.strip()
    evidence = _evidence(row, problem, answer)
    if QED_MARKER.search(reference) or (PROOF_DEMAND.search(prompt) and QED_MARKER.search(prompt)):
        return unsupported(
            "unsupported_proof_contract", "The requested proof is outside every answer-comparator contract"
        )
    if PIECEWISE.search(reference):
        return unsupported("unsupported_piecewise_reference", "A piecewise cases answer cannot state one value")
    if _is_word(reference):
        return answer_task(
            row,
            prompt=prompt,
            spec=ExactSpec(expected=(reference,), ignore_case=True),
            evidence=evidence,
        )
    choice = math_reference_choice(reference)
    if choice is not None:
        return _choice_task(row, prompt=prompt, choice=choice, evidence=evidence)
    members = _several_members(reference)
    if len(members) >= 2:
        return answer_task(
            row,
            prompt=prompt,
            spec=MathSpec(expected=reference, math_type=MathType.SET),
            evidence=evidence,
        )
    return math_answer_task(row, prompt=prompt, answer=reference, evidence=evidence)


def _is_word(reference: str) -> bool:
    """A reference of letter text alone, including multi-word phrases like 'D. E. Knuth'."""
    return bool(WORD_REFERENCE.fullmatch(reference)) and len(WORD_LETTERS.findall(reference)) >= 3


def _choice_task(
    row: RawRow, *, prompt: str, choice: tuple[str, str], evidence: dict[str, Any]
) -> TaskSpec | ImportRejection:
    """Grade the reference's option letter, reading the letter or the option's own text."""
    label, value = choice
    options = _options(prompt)
    letters = sorted(options)
    if not options or not _consecutive(options) or label not in options:
        return unsupported(
            "unsupported_choice_reference", f"The reference names option {label!r} without a complete option list"
        )
    if not options[label].startswith(_plain_option(value)):
        return source_defect(
            "choice_reference_mismatch",
            f"The reference label {label!r} and its option text disagree: {value!r}",
        )
    return answer_task(
        row,
        prompt=f"{prompt}\n\nReturn one option letter from A through {letters[-1]}.",
        spec=McqSpec(
            expected=label,
            options=len(letters),
            extraction=McqExtraction.SUPERGPQA_REFERENCE,
            option_texts=tuple(options[letter] for letter in letters),
        ),
        evidence=evidence,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.POLARIS_PROJECT,
                upstream_dataset="Polaris-Dataset-53K",
                upstream_name="POLARIS-53K",
                build_path="POLARIS training intake",
                family="math-answer",
                tags=("rlvr", "single-turn", "license:apache-2.0"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                notes=(
                    "Per-answer-type contracts with standard verifyit graders (marin#12792) plus "
                    "audited multi-part partial-key and missing-figure drops (drop_locators_v1.parquet)."
                ),
            ),
            config=CurationRecipe(
                name="polaris-53k",
                source=HfSource(
                    "POLARIS-Project/Polaris-Dataset-53K", REVISION, ("polaris-data-53K.jsonl",), SourceFormat.JSONL
                ),
                convert=convert,
                version="2026.12.07.1",
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                controls=Controls(golden=reference_reply),
            ),
        )
    ]
