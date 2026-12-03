# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""POLARIS-53K training intake with per-answer-type contracts.

Each row's reference answer selects its contract at conversion (marin#12792): a choice
reference grades its option letter, a word reference grades normalized exact text, several
independent values grade a JSON list, and every other mathematical reference grades through
the verifyit math comparator with the answer boxed. References a stock grader cannot carry —
proof requests, piecewise ``cases`` answers, and references the math parser rejects — drop
with their counts recorded by rejection reason, replacing the custom extraction grader whose
four iterations still mis-scored audited answers (marin#12386, marin#12702).
"""

import re
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import answer_task, math_type, source_defect, unsupported
from taskcompendium.models import AnswerType, Boxed, JsonValueAnswer, TaskSpec
from taskcompendium.pipeline.controls import reference_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow
from verifyit.modes.grade_math import grade_math_candidate, math_reference_choice
from verifyit.spec import ExactSpec, MathSpec, McqExtraction, McqSpec, StructuredExactSpec

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin
from finestore.rl.curation import TaskFormat

REVISION = "296f8e34132e63f4a1d70e0dcc8bddebb43f03e4"
UPSTREAM = "https://github.com/ChenxinAn-fdu/POLARIS"
SCORER_REVISION = "eda12fe22dd83aca59ec46a67147240dc483f62b"

PROOF_DEMAND = re.compile(r"\b(?:prove|show)\s+that\b", re.IGNORECASE)
QED_MARKER = re.compile(r"\\(?:square|blacksquare)|\\ qed\b")
# A piecewise key names at least two branches; `cases` environments and if/else text qualify.
PIECEWISE = re.compile(r"\\begin\{cases\}|\\text\{\s*(?:if|else)\b|\b(?:if|else)\b.*\b(?:if|else)\b")
# Name text only: letters with periods, apostrophes, and hyphens, but no digits or math.
# A formatted choice reference (`\textbf{(D)}~182`, `(D) 182`) never matches, so checking
# words first only rescues punctuated names such as `D. E. Knuth` from the choice split.
WORD_REFERENCE = re.compile(r"[A-Za-z][A-Za-z.'\- ]*")
WORD_LETTERS = re.compile(r"[A-Za-z]")
# Only spaced "and"/"or" joins several values; a LaTeX comma (as in `\max{3a,3b,3c}` or
# `$306,\!956.63`) stays inside one member.
SEVERAL_VALUES = re.compile(r"\s+(?:and|or)\s+")
AMC_OPTION = re.compile(
    r"\\textbf\{\(([A-J])\)\s*(\\?\s*\}?)"
    r"((?:(?!\\textbf\{).)+?)"
    r"(?=\\textbf\{\(|$)",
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


def _plain_option(value: str) -> str:
    """An option's text with its LaTeX spacing and text wrappers removed."""
    value = value.replace("\\qquad", " ").replace("\\quad", " ").replace("$", "")
    value = re.sub(r"^\s*\\\s*", "", value.strip())
    for command in ("text", "mathrm", "mbox"):
        value = re.sub(r"\\" + command + r"\{([^}]*)\}", r"\1", value)
    return re.sub(r"\s+", " ", value).strip()


def _options(problem: str) -> dict[str, str]:
    """The problem's labeled multiple-choice options, in letter order."""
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


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Bind the contract the reference answer selects, or reject the row with its reason."""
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
            answer_format=Boxed(),
            evidence=evidence,
        )
    choice = math_reference_choice(reference)
    if choice is not None:
        return _choice_task(row, prompt=prompt, choice=choice, evidence=evidence)
    members = _several_members(reference)
    if len(members) >= 2:
        return _several_task(row, prompt=prompt, members=members, evidence=evidence)
    return _math_task(row, prompt=prompt, reference=reference, evidence=evidence)


def _is_word(reference: str) -> bool:
    """A reference that names one word or person, not a symbolic or numeric value."""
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


def _several_task(
    row: RawRow, *, prompt: str, members: list[str], evidence: dict[str, Any]
) -> TaskSpec | ImportRejection:
    """Grade several independent values as one JSON list."""
    if any(math_reference_choice(member) is not None for member in members):
        return unsupported("unsupported_several_reference", "A choice reference inside several values")
    return answer_task(
        row,
        prompt=prompt,
        spec=StructuredExactSpec(expected=list(members)),
        answer_type=AnswerType.JSON,
        answer_format=JsonValueAnswer(),
        evidence=evidence,
    )


def _math_task(
    row: RawRow, *, prompt: str, reference: str, evidence: dict[str, Any]
) -> TaskSpec | ImportRejection:
    """Grade a mathematical reference through the verifyit math comparator, boxed by contract."""
    spec = MathSpec(expected=reference, math_type=math_type(reference))
    try:
        # Anchored grading validates the reference value before it inspects the reply.
        grade_math_candidate(spec, "")
    except Exception as error:  # noqa: BLE001 - math-verify surfaces parser failures of many types
        return source_defect("unparseable_reference", f"The reference answer has no comparator: {error}")
    return answer_task(row, prompt=prompt, spec=spec, answer_format=Boxed(), evidence=evidence)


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
                task_format=TaskFormat.TASKSPEC,
                notes=(
                    "Per-answer-type contracts with standard verifyit graders (marin#12792), replacing the "
                    f"upstream DeepScaleR extraction reward {SCORER_REVISION} that mis-scored prose answers."
                ),
            ),
            config=CurationRecipe(
                name="polaris-53k",
                source=HfSource(
                    "POLARIS-Project/Polaris-Dataset-53K", REVISION, ("polaris-data-53K.jsonl",), SourceFormat.JSONL
                ),
                convert=convert,
                version="2026.12.02.1",
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                controls=Controls(golden=reference_reply),
            ),
        )
    ]
