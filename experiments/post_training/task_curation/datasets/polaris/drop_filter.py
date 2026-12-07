# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Structural candidate filter and audited drop-locator loader for POLARIS-53K.

Provides:
1. The structural candidate detector that shortlists multi-part prompts with
   single-valued references and prompts referencing missing figures/diagrams.
2. The SHA-256-verified loader for the audited drop-locator parquet artifact.
"""

import hashlib
import io
import re
from dataclasses import dataclass
from enum import StrEnum

import pyarrow.parquet as pq
from rigging.filesystem.factory import open_url
from taskcompendium.convert.answers import source_defect
from taskcompendium.pipeline.models import ImportRejection

AUDITED_DROPS_URI = "s3://marin-us-east-02a/marin/users/benfeuer/atlas-repair/polaris-audit/drop_locators_v1.parquet"
AUDITED_DROPS_SHA256 = "b22a0befb5fcb9e49fa656f45836f8ea6a319ffdc19c618c2f1904a67d1ef98f"


class AuditLabel(StrEnum):
    """Classification labels emitted by the POLARIS structural-defect auditor."""

    SINGLE = "SINGLE"
    MULTI_PARTIAL_KEY = "MULTI_PARTIAL_KEY"
    MULTI_FULL_KEY = "MULTI_FULL_KEY"
    MISSING_FIGURE = "MISSING_FIGURE"


DROP_LABELS: frozenset[AuditLabel] = frozenset({AuditLabel.MULTI_PARTIAL_KEY, AuditLabel.MISSING_FIGURE})


@dataclass(frozen=True)
class AuditedDrop:
    """One audited POLARIS row locator slated for rejection at conversion."""

    locator: str
    label: AuditLabel
    rationale: str


@dataclass(frozen=True)
class StructuralFlags:
    """Cheap structural multi-part and missing-figure signals for one POLARIS row."""

    numbered_parens: bool
    lettered_parens: bool
    lettered_rparen: bool
    numbered_rparen: bool
    numbered_dot: bool
    roman_parens: bool
    part_label: bool
    multi_qmark: bool
    respectively: bool
    find_both: bool
    strong_multipart: bool
    weak_multipart: bool
    any_multipart: bool
    any_missing_fig: bool
    single_ref: bool
    is_candidate: bool


AMC_OPTION_RE = re.compile(r"\\textbf\{\([A-E]\)|(?:^|\n)\s*\([A-E]\)\s+\S")
HAS_INLINE_FIGURE_RE = re.compile(r"\[asy\]|\\begin\{tikzpicture\}|<svg\b|data:image/|!\[[^\]]*\]\(", re.IGNORECASE)

NUM_PAREN_1 = re.compile(r"(?:^|[\s:;.\n$])\(1\)(?=[\s\\A-Za-z0-9$])")
NUM_PAREN_2 = re.compile(r"(?:^|[\s:;.\n$])\(2\)(?=[\s\\A-Za-z0-9$])")

LETTER_PAREN_A = re.compile(r"(?:^|[\s:;.\n$])\(a\)(?=[\s\\A-Za-z0-9$])")
LETTER_PAREN_B = re.compile(r"(?:^|[\s:;.\n$])\(b\)(?=[\s\\A-Za-z0-9$])")

LETTER_RPAREN_A = re.compile(r"(?:^|\n)\s*a\)\s+\S", re.IGNORECASE)
LETTER_RPAREN_B = re.compile(r"(?:^|\n)\s*b\)\s+\S", re.IGNORECASE)

NUM_RPAREN_1 = re.compile(r"(?:^|\n)\s*1\)\s+\S")
NUM_RPAREN_2 = re.compile(r"(?:^|\n)\s*2\)\s+\S")

NUM_DOT_1 = re.compile(r"(?:^|\n)\s*1\.\s+\S")
NUM_DOT_2 = re.compile(r"(?:^|\n)\s*2\.\s+\S")

ROMAN_I = re.compile(r"(?:^|[\s:;.\n$])\(i\)(?=[\s\\A-Za-z0-9$])", re.IGNORECASE)
ROMAN_II = re.compile(r"(?:^|[\s:;.\n$])\(ii\)(?=[\s\\A-Za-z0-9$])", re.IGNORECASE)

PART_1 = re.compile(r"\b(?:part|question)\s*(?:1|a|i)\b", re.IGNORECASE)
PART_2 = re.compile(r"\b(?:part|question)\s*(?:2|b|ii)\b", re.IGNORECASE)

RESPECTIVELY_RE = re.compile(r"\brespectively\b", re.IGNORECASE)
FIND_BOTH_RE = re.compile(
    r"\b(?:find|determine|calculate|compute|evaluate|give|state)\s+(?:both\b|the\s+values\s+of\b)",
    re.IGNORECASE,
)

AS_SHOWN_FIG_RE = re.compile(
    r"\bas\s+shown\s+in\s+(?:the\s+)?(?:figure|diagram|graph|picture|image|chart|illustration|drawing|sketch)\b",
    re.IGNORECASE,
)
IN_THE_FIG_RE = re.compile(
    r"\b(?:in|from|see|refer\s+to|of|shown\s+in)\s+the\s+(?:accompanying\s+|attached\s+|given\s+)?(?:figure|diagram|picture|illustration|drawing)\b",
    re.IGNORECASE,
)
SHOWN_BELOW_ABOVE_RE = re.compile(
    r"\b(?:shown|pictured|depicted|illustrated)\s+(?:below|above|at\s+(?:the\s+)?(?:right|left)|on\s+the\s+(?:right|left))\b",
    re.IGNORECASE,
)
THE_FIGURE_GENERIC_RE = re.compile(
    r"\b(?:the\s+figure|the\s+diagram|figure\s+(?:below|above|1|2)|diagram\s+(?:below|above|1|2))\b",
    re.IGNORECASE,
)

MULTI_REF_RE = re.compile(r"(?:\(1\).*\(2\)|\(a\).*\(b\)|\band\b|\bor\b|;)", re.IGNORECASE | re.DOTALL)
LATEX_SPACE_RE = re.compile(r"\\[,;! ]")
THOUSANDS_COMMA_RE = re.compile(r"\d,\d{3}\b")
TUPLE_OR_INTERVAL_RE = re.compile(r"^\s*(?:\\left)?[\(\[\{].*[\)\]\}]\s*$")


def is_single_valued_reference(ref: str) -> bool:
    """Return True when ``ref`` looks like one scalar/tuple rather than a multi-part key."""
    cleaned_spaces = LATEX_SPACE_RE.sub("", ref.strip())
    if not cleaned_spaces:
        return True
    if MULTI_REF_RE.search(cleaned_spaces):
        return False
    without_thousands = THOUSANDS_COMMA_RE.sub("", cleaned_spaces)
    if "," in without_thousands and not TUPLE_OR_INTERVAL_RE.match(without_thousands):
        return False
    return True


def structural_flags(prompt: str, expected: str) -> StructuralFlags:
    """Compute structural multi-part and missing-figure candidate flags for one prompt."""
    effective_mcq = bool(AMC_OPTION_RE.search(prompt))
    has_inline_figure = bool(HAS_INLINE_FIGURE_RE.search(prompt))

    numbered_parens = bool(NUM_PAREN_1.search(prompt) and NUM_PAREN_2.search(prompt))
    lettered_parens = (not effective_mcq) and bool(LETTER_PAREN_A.search(prompt) and LETTER_PAREN_B.search(prompt))
    lettered_rparen = (not effective_mcq) and bool(LETTER_RPAREN_A.search(prompt) and LETTER_RPAREN_B.search(prompt))
    numbered_rparen = bool(NUM_RPAREN_1.search(prompt) and NUM_RPAREN_2.search(prompt))
    numbered_dot = bool(NUM_DOT_1.search(prompt) and NUM_DOT_2.search(prompt))
    roman_parens = bool(ROMAN_I.search(prompt) and ROMAN_II.search(prompt))
    part_label = bool(PART_1.search(prompt) and PART_2.search(prompt))

    multi_qmark = prompt.count("?") >= 2
    respectively = bool(RESPECTIVELY_RE.search(prompt))
    find_both = bool(FIND_BOTH_RE.search(prompt))

    strong_multipart = any(
        (numbered_parens, lettered_parens, lettered_rparen, numbered_rparen, numbered_dot, roman_parens, part_label)
    )
    weak_multipart = multi_qmark or respectively or find_both
    any_multipart = strong_multipart or weak_multipart

    any_missing_fig = (not has_inline_figure) and any(
        (
            bool(AS_SHOWN_FIG_RE.search(prompt)),
            bool(IN_THE_FIG_RE.search(prompt)),
            bool(SHOWN_BELOW_ABOVE_RE.search(prompt)),
            bool(THE_FIGURE_GENERIC_RE.search(prompt)),
        )
    )
    single_ref = is_single_valued_reference(expected)

    return StructuralFlags(
        numbered_parens=numbered_parens,
        lettered_parens=lettered_parens,
        lettered_rparen=lettered_rparen,
        numbered_rparen=numbered_rparen,
        numbered_dot=numbered_dot,
        roman_parens=roman_parens,
        part_label=part_label,
        multi_qmark=multi_qmark,
        respectively=respectively,
        find_both=find_both,
        strong_multipart=strong_multipart,
        weak_multipart=weak_multipart,
        any_multipart=any_multipart,
        any_missing_fig=any_missing_fig,
        single_ref=single_ref,
        is_candidate=any_multipart or any_missing_fig,
    )


def load_audited_drops(
    uri: str = AUDITED_DROPS_URI,
    *,
    expected_sha256: str | None = AUDITED_DROPS_SHA256,
) -> dict[str, AuditedDrop]:
    """Load the audited POLARIS drop-locator parquet and verify its SHA-256 digest."""
    with open_url(uri, "rb") as handle:
        raw_bytes = handle.read()

    if expected_sha256 is not None:
        actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"Audited POLARIS drop parquet SHA-256 mismatch for {uri}: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )

    table = pq.read_table(io.BytesIO(raw_bytes), columns=["locator", "label", "rationale"])
    drops: dict[str, AuditedDrop] = {}
    for row in table.to_pylist():
        locator = str(row["locator"]).strip()
        if not locator:
            raise ValueError("Audited POLARIS drop parquet contains an empty locator")
        label = AuditLabel(str(row["label"]).strip())
        if label not in DROP_LABELS:
            raise ValueError(f"Audited POLARIS drop parquet contains non-drop label {label!r} for {locator}")
        rationale = str(row.get("rationale") or "").strip()
        drops[locator] = AuditedDrop(locator=locator, label=label, rationale=rationale)
    return drops


def rejection_for_drop(drop: AuditedDrop) -> ImportRejection:
    """Convert an audited drop record into its canonical TaskCompendium rejection."""
    detail = drop.rationale or f"Audited POLARIS source defect ({drop.label.value})"
    if drop.label is AuditLabel.MULTI_PARTIAL_KEY:
        return source_defect("multipart_prompt_single_reference", detail)
    if drop.label is AuditLabel.MISSING_FIGURE:
        return source_defect("missing_figure", detail)
    raise ValueError(f"Unexpected non-drop audit label: {drop.label!r}")
