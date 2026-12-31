# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Mode citation: the answer cites every document part its task requires, in a citation marker.

A citation task asks one question about labelled document parts and requires a marker for each part
the answer relies on. One marker convention in the instruction, another in a shared wrapper
preamble, and the document's own ``[Part N]`` labels all name the same part, so the mode accepts
every documented marker form carrying the right part number and fails closed on everything else: a
required part that no marker cites (``missing_citation``), a marker whose part number the document
does not offer (``invented_part``), and a citation-shaped token that is not one of the accepted
forms (``malformed_marker``). A needle outside the accepted set (``malformed_verifier_data``) and a
needle past ``part_count`` (``needle_part_unavailable``) are task defects, so they are invalid
tasks rather than silent zeros.
"""

import re
from dataclasses import asdict, dataclass
from pathlib import Path

from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_output, scored
from verifyit.spec import CitationSpec

MALFORMED_VERIFIER_DATA = "malformed_verifier_data"
NEEDLE_PART_UNAVAILABLE = "needle_part_unavailable"
MISSING_CITATION = "missing_citation"
INVENTED_PART = "invented_part"
MALFORMED_MARKER = "malformed_marker"
NO_ANSWER = "no_answer"
CITED = "cited"

BARE = r"[1-9][0-9]*"
PART_MARKER = re.compile(rf"\[Part (?P<part>{BARE})\]")
"""A document's own ``[Part N]`` label, which a citation answer may reuse to cite that part."""

ACCEPTED_MARKERS = (
    re.compile(rf"\[ref:(?P<part>{BARE})\]"),
    re.compile(rf"\[web:(?P<part>{BARE})\]"),
    re.compile(rf"\[source:(?P<part>{BARE})\]"),
    re.compile(rf"\[(?P<part>{BARE})\]"),
    re.compile(rf"\{{ref:(?P<part>{BARE})\}}"),
    re.compile(rf"<ref:(?P<part>{BARE})>"),
    re.compile(rf"<<(?P<part>{BARE})>>"),
    re.compile(rf"\(ref (?P<part>{BARE})\)"),
    re.compile(rf"\(Part (?P<part>{BARE})\)"),
    PART_MARKER,
)
"""Every accepted marker, each capturing the part number it cites.

``[Part N]`` is how a document labels its own parts, so an answer that cites a part that way cites
the same part as one using the instruction's own convention."""

TOKEN = re.compile(r"<<[^<>\n]{0,20}>>|\[[^\[\]\n]{0,40}\]|\{[^{}\n]{0,40}\}|<[^<>\n]{0,40}>|\([^()\n]{0,40}\)")
"""Every bracket token, with the double-angle form first so ``<<2>>`` is not read as ``<2>``."""

INNER = re.compile(r"\[(?P<bracket>.*)\]|\{(?P<brace>.*)\}|<<(?P<double>.*)>>|<(?P<angle>.*)>|\((?P<paren>.*)\)")
PAREN = re.compile(r"\([^()\n]{0,40}\)")
CITATION_WORDS = ("ref", "refs", "cite", "citation", "web", "source", "part")
DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class Scan:
    """The markers one answer carries, split into accepted, malformed and invented."""

    cited: tuple[int, ...] = ()
    malformed: tuple[str, ...] = ()
    invented: tuple[str, ...] = ()


@dataclass(frozen=True)
class CitationVerdict:
    """One answer's citation verdict: a pass only when it cites every required part and violates nothing."""

    reason: str
    needle_parts: tuple[int, ...] = ()
    part_count: int | None = None
    cited_parts: tuple[int, ...] = ()
    missing_parts: tuple[int, ...] = ()
    malformed_markers: tuple[str, ...] = ()
    invented_markers: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return self.reason == CITED

    def as_detail(self) -> dict:
        """The JSON-safe detail the mode reports, without empty fields."""
        detail = {name: value for name, value in asdict(self).items() if value not in ((), None, "")}
        return {name: list(value) if isinstance(value, tuple) else value for name, value in detail.items()}


def marker_part(token: str) -> int | None:
    """The part number a token cites, or ``None`` when it is not one accepted form."""
    for pattern in ACCEPTED_MARKERS:
        match = pattern.fullmatch(token)
        if match is not None:
            return int(match.group("part"))
    return None


def citation_like(token: str) -> bool:
    """Whether a bracket token names a citation, so a shape outside the accepted set fails closed."""
    inner = next(group for group in INNER.fullmatch(token).groups() if group is not None).strip()
    folded = inner.casefold()
    if any(folded == word or folded.startswith((word + ":", word + " ", word + "-")) for word in CITATION_WORDS):
        return True
    if PAREN.fullmatch(token) is not None:
        # Parenthesised numbers enumerate prose far more often than they cite a part.
        return False
    return DIGITS.fullmatch(inner) is not None


def scan(answer: str, part_count: int | None) -> Scan:
    """Every citation token in one answer, classified against the accepted markers."""
    cited: set[int] = set()
    malformed: tuple[str, ...] = ()
    invented: tuple[str, ...] = ()
    for match in TOKEN.finditer(answer):
        token = match.group(0)
        part = marker_part(token)
        if part is None:
            if citation_like(token):
                malformed += (token,)
            continue
        if part_count is not None and part > part_count:
            invented += (token,)
            continue
        cited.add(part)
    return Scan(tuple(sorted(cited)), malformed, invented)


def required_parts(spec: CitationSpec) -> tuple[int, ...]:
    """The part numbers the spec's needles require, rejecting a needle that is not an accepted marker."""
    required: set[int] = set()
    for needle in spec.needles:
        part = marker_part(needle)
        if part is None:
            raise InvalidTask(f"{MALFORMED_VERIFIER_DATA}: needle {needle!r} is not an accepted citation marker")
        if spec.part_count is not None and part > spec.part_count:
            raise InvalidTask(
                f"{NEEDLE_PART_UNAVAILABLE}: required part {part} is past the offered part_count {spec.part_count}"
            )
        required.add(part)
    return tuple(sorted(required))


def verify(spec: CitationSpec, answer: str) -> CitationVerdict:
    """The verdict for one answer under the required needles and the document's part count."""
    parts = required_parts(spec)
    if not answer.strip():
        return CitationVerdict(NO_ANSWER, parts, spec.part_count)
    found = scan(answer, spec.part_count)
    missing = tuple(part for part in parts if part not in found.cited)
    if found.invented:
        reason = INVENTED_PART
    elif found.malformed:
        reason = MALFORMED_MARKER
    elif missing:
        reason = MISSING_CITATION
    else:
        reason = CITED
    return CitationVerdict(
        reason,
        parts,
        spec.part_count,
        found.cited,
        missing,
        malformed_markers=found.malformed,
        invented_markers=found.invented,
    )


def validate_citation(spec: CitationSpec) -> None:
    """Reject a specification whose needles or part count cannot describe a citation contract."""
    empty_output_policy(spec)
    if not isinstance(spec.needles, (tuple, list)) or not spec.needles:
        raise InvalidTask(f"{MALFORMED_VERIFIER_DATA}: citation needs at least one required needle")
    if any(not isinstance(needle, str) for needle in spec.needles):
        raise InvalidTask(f"{MALFORMED_VERIFIER_DATA}: citation needles must be strings")
    part_count = spec.part_count
    if part_count is not None and (isinstance(part_count, bool) or not isinstance(part_count, int) or part_count < 1):
        raise InvalidTask(f"{MALFORMED_VERIFIER_DATA}: part_count must be a positive integer")
    required_parts(spec)


def grade_citation_candidate(spec: CitationSpec, candidate: str) -> Reward:
    """Score one answer that the caller extracted from its submission format."""
    validate_citation(spec)
    if not isinstance(candidate, str):
        raise InvalidTask("citation candidate must be text")
    verdict = verify(spec, candidate)
    return scored(float(verdict.passed), **verdict.as_detail())


def grade(spec: CitationSpec, _tests_dir: Path, workspace: Path) -> Reward:
    validate_citation(spec)
    answer = read_output(spec, workspace)
    if answer is None:
        return scored(0.0, reason="no_output")
    return grade_citation_candidate(spec, answer)
