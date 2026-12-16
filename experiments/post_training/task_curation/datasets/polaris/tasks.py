# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""POLARIS-53K training intake with per-answer-type contracts.

Each row's reference answer selects its contract at conversion: a choice
reference grades its option letter, a word reference grades normalized exact text, several
independent values grade as one unordered set through the verifyit math comparator, and every
other mathematical reference grades as a boxed value. References a stock grader cannot carry —
proof requests, piecewise ``cases`` answers, choice references without a usable option list,
and references the math parser rejects — drop with their counts recorded by rejection reason.
"""

import re
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import (
    answer_task,
    math_answer_task,
    source_defect,
    unsupported,
)
from taskcompendium.models import Boxed, TaskSpec
from taskcompendium.pipeline.controls import reference_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow
from verifyit.grade import InvalidTask
from verifyit.modes.extract import extract_boxed
from verifyit.modes.grade_math import grade_math_candidate, math_reference_choice
from verifyit.spec import ExactSpec, MathSpec, MathType, McqExtraction, McqSpec

from experiments.post_training.task_curation.datasets.polaris.drop_filter import (
    AUDIT_FILENAME,
    AUDIT_INPUT,
    AUDITED_DROPS_SHA256,
    AUDITED_DROPS_URI,
    MULTIPART_REASON,
    audited_rejection,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, UrlSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

SOURCE_FILENAME = "polaris-data-53K.jsonl"
REVISION = "296f8e34132e63f4a1d70e0dcc8bddebb43f03e4"
UPSTREAM = "https://github.com/ChenxinAn-fdu/POLARIS"
SCORER_REVISION = "eda12fe22dd83aca59ec46a67147240dc483f62b"

# Verified source defects: https://github.com/marin-community/marin/issues/12792#issuecomment-7416484022
WRONG_REFERENCE_ROWS = frozenset(
    {
        f"{SOURCE_FILENAME}:4342",  # reference 606, correct 303
        f"{SOURCE_FILENAME}:9819",  # reference 10 counts an exclusive-between as inclusive
        f"{SOURCE_FILENAME}:20806",  # reference 24\sqrt{3}, correct 48\sqrt{3}
        f"{SOURCE_FILENAME}:22571",  # reference 50, three valid solutions
        f"{SOURCE_FILENAME}:25716",  # reference 30, correct 20^\circ
        f"{SOURCE_FILENAME}:31048",  # reference 59 counts a half-open interval
        f"{SOURCE_FILENAME}:50017",  # reference (2, 4, 133), three valid solutions
        f"{SOURCE_FILENAME}:32363",  # pmatrix row separators double-escaped
        f"{SOURCE_FILENAME}:32597",  # \sqrt{3} double-escaped
        f"{SOURCE_FILENAME}:40299",  # month reference truncated to 'jan'
        f"{SOURCE_FILENAME}:42502",  # month reference truncated to 'jan'
        f"{SOURCE_FILENAME}:45621",  # month reference truncated to 'jan'
        f"{SOURCE_FILENAME}:46901",  # month reference truncated to 'jan'
    }
)
MULTIPART_PROMPT_ROWS = frozenset(
    {
        f"{SOURCE_FILENAME}:1580",  # (1) probability, (2) expectation
        f"{SOURCE_FILENAME}:2701",  # (1)-(2) digit-deletion turns
        f"{SOURCE_FILENAME}:4823",  # (1)-(2) set conditions with a proof demand
        f"{SOURCE_FILENAME}:15675",  # solve equations (1)-(4)
        f"{SOURCE_FILENAME}:16649",  # (1)-(2) sub-questions
        f"{SOURCE_FILENAME}:17150",  # line integral over 3 paths
        f"{SOURCE_FILENAME}:21872",  # (1)-(2) sub-questions
        f"{SOURCE_FILENAME}:21978",  # (1)-(2) sub-questions
        f"{SOURCE_FILENAME}:23162",  # (1)-(2) driving-license exam chances
        f"{SOURCE_FILENAME}:26402",  # a)/b) sub-questions
        f"{SOURCE_FILENAME}:27389",  # a)/b) sub-questions
        f"{SOURCE_FILENAME}:49142",  # (1) minimum, (2) maximum
        f"{SOURCE_FILENAME}:50500",  # (1)-(2) sub-questions
        f"{SOURCE_FILENAME}:52446",  # a) mean, b) show product
    }
)

PROOF_DEMAND = re.compile(r"\b(?:prove|show)\s+that\b", re.IGNORECASE)
QED_MARKER = re.compile(r"\\(?:square|blacksquare)|\\ qed\b")
# A piecewise key states its value per branch: a `cases` environment, or branch text with
# if/else markers.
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
    r"\\textbf\{\(([A-J])\)\s*(\\?\s*\}?)" r"((?:(?!\\textbf\{).)+?)" r"(?=\\textbf\{\(|$)",
    re.DOTALL,
)

RUBRIC = """
Assess the complete original problem and reference answer independently. Preserve domains,
LaTeX, and the released difficulty estimate; the estimate is model performance, not truth.

Each task carries one answer contract its reference selects: a boxed mathematical value, an
option letter with its listed choices, boxed exact words, or a boxed unordered set of values.
Check that the reference satisfies its own contract and the problem asks for exactly what it
grades.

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


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Reject audited source defects before selecting the reference's answer contract."""
    rejection = audited_rejection(row.source.row, context.inputs[AUDIT_INPUT] / AUDIT_FILENAME)
    if rejection is not None:
        return rejection
    if row.source.row in WRONG_REFERENCE_ROWS:
        return source_defect("invalid_reference", "The control audit verified this reference as wrong")
    if row.source.row in MULTIPART_PROMPT_ROWS:
        return source_defect(MULTIPART_REASON, "One scalar reference cannot grade every part of this prompt")
    return _contract(row)


def _contract(row: RawRow) -> TaskSpec | ImportRejection:
    """Return the selected answer contract or a typed rejection for the row."""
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
        ).model_copy(update={"answer_format": Boxed()})
    choice = math_reference_choice(reference)
    if choice is not None:
        return _choice_task(row, prompt=prompt, choice=choice, evidence=evidence)
    members = _several_members(reference)
    if len(members) >= 2:
        expected = extract_boxed(reference) or reference
        spec = MathSpec(expected=expected, math_type=MathType.SET)
        try:
            grade_math_candidate(spec, "")
        except InvalidTask as error:
            return source_defect("invalid_reference", str(error))
        return answer_task(row, prompt=prompt, spec=spec, evidence=evidence).model_copy(
            update={"answer_format": Boxed()}
        )
    result = math_answer_task(row, prompt=prompt, answer=reference, evidence=evidence)
    return result.model_copy(update={"answer_format": Boxed()}) if isinstance(result, TaskSpec) else result


def _is_word(reference: str) -> bool:
    """A reference of letter text alone, including multi-word phrases like 'D. E. Knuth'.

    A spaced 'and'/'or' inside such a phrase ('I and II') is carried whole by the exact-text
    contract; numeric and symbolic several-value references do not match this pattern and
    continue to the unordered-set branch.
    """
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
    if options[label] != _plain_option(value):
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
    """The converter's own recipe, including the audited multi-part drop filter.

    The catalog serves POLARIS-53K through the prebuilt canonical cohort declared in
    ``campaign_releases``; this registration exists to run and test the converter.
    """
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
                    "Per-answer-type contracts with standard verifyit graders, replacing the "
                    f"upstream DeepScaleR extraction reward {SCORER_REVISION} that mis-scored prose answers."
                ),
            ),
            config=CurationRecipe(
                name="polaris-53k",
                source=HfSource("POLARIS-Project/Polaris-Dataset-53K", REVISION, (SOURCE_FILENAME,), SourceFormat.JSONL),
                convert=convert,
                version="2026.12.09.1",
                inputs={
                    AUDIT_INPUT: UrlSource(AUDITED_DROPS_URI, AUDITED_DROPS_SHA256, AUDIT_FILENAME, SourceFormat.PARQUET)
                },
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                controls=Controls(golden=reference_reply),
            ),
        )
    ]
