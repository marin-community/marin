# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Provable contradictions among a row's IFEval constraints.

``contradictory_constraints`` reports combinations that no response can satisfy under the checks
``ifeval`` registers. Every rule is sound rather than heuristic: it combines two integer bounds on a
count one check measures, shows that one constraint requires text another forbids, or finds two
requirements that demand opposite letter case. A row it flags has no passing response, so conversion
can reject it as a source defect instead of shipping an always-zero task.

The rules deliberately ignore constraints whose public wording they cannot relate to a check, and
malformed parameters. A difficulty, a tight length bound, or an unusual format alone is not a
contradiction. Each rule reads the parameters its check reads, so changing a check's parameters
means updating the rule that mirrors it here.
"""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TypeGuard

from verifyit.compat import StrEnum
from verifyit.modes import ifeval_ids
from verifyit.modes.ifeval import (
    ANSWER_WRAPPERS,
    CONSTRAINED_RESPONSES,
    CONSTRAINTS,
    DEFAULT_RELATION,
    AroundTolerance,
    RelationBounds,
    contains_keyword,
    copied_span,
    relation_bounds,
    section_splitter,
    single_keyword,
)
from verifyit.spec import Constraint


class ContradictionKind(StrEnum):
    """Why a constraint set cannot be satisfied."""

    CONFLICTING_COUNTS = "conflicting_counts"
    CONFLICTING_CASE = "conflicting_case"
    FORBIDDEN_REQUIRED_WORD = "forbidden_required_word"
    FORBIDDEN_REQUIRED_PUNCTUATION = "forbidden_required_punctuation"


@dataclass(frozen=True)
class Contradiction:
    kind: ContradictionKind
    detail: str


def _intersect(earlier: RelationBounds, later: RelationBounds) -> RelationBounds:
    if earlier.upper is None:
        upper = later.upper
    elif later.upper is None:
        upper = earlier.upper
    else:
        upper = min(earlier.upper, later.upper)
    return RelationBounds(max(earlier.lower, later.lower), upper)


def _empty(bounds: RelationBounds) -> bool:
    return bounds.upper is not None and bounds.lower > bounds.upper


class _Family(StrEnum):
    """One count a check measures; a metric may add a qualifier to tell two counts of a family apart."""

    WORDS = "words"
    SENTENCES = "sentences"
    DIVIDER_PARAGRAPHS = "divider_paragraphs"
    BLANK_LINE_PARAGRAPHS = "blank_line_paragraphs"
    EITHER_DIVIDER_PARAGRAPHS = "either_divider_paragraphs"
    BULLETS = "bullets"
    SECTIONS = "sections"
    HIGHLIGHTS = "highlights"
    PLACEHOLDERS = "placeholders"
    LETTERS = "letters"
    LETTER = "letter"
    LETTER_SUBSTRING = "letter_substring"
    KEYWORD = "keyword"
    CAPITAL_WORDS = "capital_words"
    CAPITAL_REGEX_WORDS = "capital_regex_words"
    SPLIT_WORDS = "split_words"
    RESPONSE_PARTS = "response_parts"


@dataclass(frozen=True)
class _Metric:
    family: _Family
    qualifier: str | None = None

    def __str__(self) -> str:
        return self.family.value if self.qualifier is None else f"{self.family.value}/{self.qualifier}"


@dataclass(frozen=True)
class _Count:
    metric: _Metric
    bounds: RelationBounds
    constraint: Constraint


@dataclass(frozen=True)
class _Required:
    """Text a satisfying response must contain: at least one of ``alternatives``, verbatim."""

    constraint: Constraint
    alternatives: tuple[str, ...]
    word_occurrence: bool = False
    """Whether every alternative is guaranteed to appear as a whole-word match, not inside a word."""


@dataclass(frozen=True)
class _ForbiddenWord:
    constraint: Constraint
    word: str
    word_boundary: bool


def _integer(value: object) -> int | None:
    return value if type(value) is int else None


def _bounds(
    relation: object, expected: object, *, around: AroundTolerance = AroundTolerance.TENTH
) -> RelationBounds | None:
    """The count interval one relation names, or ``None`` for a non-integer target or unknown relation."""
    number = _integer(expected)
    if number is None:
        return None
    return relation_bounds(relation, number, around=around)


def _required_texts(constraints: Iterable[Constraint]) -> Iterator[_Required]:
    """Text each constraint makes mandatory, however the response is otherwise written."""
    for constraint in constraints:
        params, name = constraint.params, constraint.name
        if name == ifeval_ids.KEYWORD_EXISTENCE:
            keywords = params.get("keywords")
            if isinstance(params.get("word_boundary", True), bool) and _strings(keywords):
                yield _Required(constraint, tuple(keywords), word_occurrence=params.get("word_boundary", True) is True)
        elif name == ifeval_ids.KEYWORD_FREQUENCY:
            keyword = params.get("keyword")
            if isinstance(keyword, str) and _required_count(
                params.get("relation", DEFAULT_RELATION), params.get("frequency")
            ):
                yield _Required(constraint, (keyword,), word_occurrence=True)
        elif name == ifeval_ids.WORD_ONCE:
            keyword = params.get("keyword")
            if isinstance(keyword, str):
                yield _Required(constraint, (keyword,), word_occurrence=True)
        elif name == ifeval_ids.WORD_COUNT_DIFFERENT_NUMBERS:
            keyword, frequency = params.get("keyword"), _integer(params.get("frequency"))
            if isinstance(keyword, str) and frequency is not None and frequency >= 1:
                yield _Required(constraint, (keyword,), word_occurrence=True)
        elif name == ifeval_ids.COUNT_INCREMENT_WORD:
            for key in ("keyword1", "keyword2"):
                keyword = single_keyword(params.get(key))
                if keyword is not None:
                    yield _Required(constraint, (keyword,), word_occurrence=True)
        elif name == ifeval_ids.OPEN_INSTRUCT_KEYWORD_FREQUENCY:
            keywords = params.get("keyword_list")
            if _strings(keywords) and _required_count(params.get("quantifier"), params.get("N")):
                for keyword in keywords:
                    yield _Required(constraint, (keyword,), word_occurrence=True)
        elif name == ifeval_ids.END_CHECKER:
            phrase = params.get("end_phrase")
            if isinstance(phrase, str):
                yield _Required(constraint, (phrase,))
        elif name in (ifeval_ids.COPY, ifeval_ids.COPYING_SIMPLE):
            request = params.get("prompt_to_repeat")
            if isinstance(request, str) and request.strip():
                yield _Required(constraint, (request,))
        elif name == ifeval_ids.COPY_SPAN_IDX:
            span = copied_span(params)
            if span is not None:
                yield _Required(constraint, (span,))
        elif name in (ifeval_ids.REPEAT_PROMPT, ifeval_ids.OPEN_INSTRUCT_REPEAT_PROMPT):
            prompt = params.get("prompt_to_repeat", params.get("original_prompt"))
            if isinstance(prompt, str) and prompt.strip():
                yield _Required(constraint, (prompt,))
        elif name == ifeval_ids.POSTSCRIPT:
            marker = params.get("postscript_marker")
            if isinstance(marker, str) and marker:
                yield _Required(constraint, (marker,))
        elif name == ifeval_ids.MULTIPLE_SECTIONS:
            splitter = section_splitter(params)
            if splitter is not None:
                yield _Required(constraint, (splitter,))
        elif name == ifeval_ids.REPEAT_PHRASE:
            phrase, copies = params.get("phrase"), params.get("small_n")
            if isinstance(phrase, str) and isinstance(copies, int) and copies >= 1:
                yield _Required(constraint, (phrase,))
        elif name == ifeval_ids.CONSTRAINED_RESPONSE:
            options = params.get("options")
            if _strings(options):
                yield _Required(constraint, tuple(options), word_occurrence=True)
            elif options is None:
                yield _Required(constraint, CONSTRAINED_RESPONSES, word_occurrence=True)
        elif name == ifeval_ids.OPEN_INSTRUCT_CHOICE:
            options = params.get("options")
            if _strings(options):
                yield _Required(constraint, tuple(options))


def _strings(value: object) -> TypeGuard[list[str]]:
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) and item for item in value)


def _required_count(relation: object, expected: object) -> bool:
    """Whether an occurrence is required: a lower bound of at least one."""
    bounds = _bounds(relation, expected)
    return bounds is not None and bounds.lower >= 1


def _forbidden_words(constraints: Iterable[Constraint]) -> Iterator[_ForbiddenWord]:
    for constraint in constraints:
        params = constraint.params
        if constraint.name == ifeval_ids.FORBIDDEN_WORDS:
            words, boundary = params.get("forbidden_words"), params.get("word_boundary", True)
            if _strings(words) and type(boundary) is bool:
                for word in words:
                    yield _ForbiddenWord(constraint, word, boundary)
        elif constraint.name == ifeval_ids.EXCLUDE_WORD_HARDER:
            keyword = params.get("keyword")
            if isinstance(keyword, str) and keyword.strip():
                yield _ForbiddenWord(constraint, keyword.strip(), True)


def _counts(constraints: Iterable[Constraint]) -> Iterator[_Count]:
    for constraint in constraints:
        params, name = constraint.params, constraint.name
        if name == ifeval_ids.NUMBER_WORDS:
            yield from _count(
                constraint, _Metric(_Family.WORDS), params.get("relation", DEFAULT_RELATION), params.get("num_words")
            )
        elif name == ifeval_ids.NUMBER_SENTENCES:
            yield from _count(
                constraint,
                _Metric(_Family.SENTENCES),
                params.get("relation", DEFAULT_RELATION),
                params.get("num_sentences"),
            )
        elif name == ifeval_ids.NUMBER_PARAGRAPHS:
            yield from _exact(constraint, _Metric(_Family.DIVIDER_PARAGRAPHS), params.get("num_paragraphs"))
        elif name == ifeval_ids.DIVIDED_PARAGRAPHS:
            yield _Count(_Metric(_Family.DIVIDER_PARAGRAPHS), RelationBounds(2, 2), constraint)
        elif name == ifeval_ids.DIVIDED_PARAGRAPHS2:
            yield _Count(_Metric(_Family.BLANK_LINE_PARAGRAPHS), RelationBounds(2, 2), constraint)
        elif name == ifeval_ids.NTH_PARAGRAPH_FIRST_WORD:
            if isinstance(params.get("first_word"), str) and _integer(params.get("nth_paragraph")) is not None:
                yield from _exact(constraint, _Metric(_Family.BLANK_LINE_PARAGRAPHS), params.get("num_paragraphs"))
        elif name == ifeval_ids.OPEN_INSTRUCT_PARAGRAPH_COUNT:
            yield from _exact(constraint, _Metric(_Family.EITHER_DIVIDER_PARAGRAPHS), params.get("N"))
        elif name == ifeval_ids.NUMBER_BULLET_LISTS:
            yield from _exact(constraint, _Metric(_Family.BULLETS), params.get("num_bullets"))
        elif name == ifeval_ids.MULTIPLE_SECTIONS:
            splitter = section_splitter(params)
            if splitter is not None:
                yield from _exact(constraint, _Metric(_Family.SECTIONS, splitter.lower()), params.get("num_sections"))
        elif name == ifeval_ids.NUMBER_HIGHLIGHTED_SECTIONS:
            yield from _count(constraint, _Metric(_Family.HIGHLIGHTS), DEFAULT_RELATION, params.get("num_highlights"))
        elif name == ifeval_ids.NUMBER_PLACEHOLDERS:
            yield from _count(
                constraint, _Metric(_Family.PLACEHOLDERS), DEFAULT_RELATION, params.get("num_placeholders")
            )
        elif name == ifeval_ids.LETTER_COUNTING:
            yield from _count(
                constraint, _Metric(_Family.LETTERS), params.get("relation", DEFAULT_RELATION), params.get("N")
            )
        elif name in (ifeval_ids.LETTER_FREQUENCY, ifeval_ids.LETTER_COUNTING2):
            letter = params.get("letter")
            if isinstance(letter, str) and len(letter) == 1:
                yield from _count(
                    constraint,
                    _Metric(_Family.LETTER, letter.lower()),
                    params.get("let_relation", DEFAULT_RELATION),
                    params.get("let_frequency"),
                )
        elif name == ifeval_ids.OPEN_INSTRUCT_LETTER_FREQUENCY:
            letter = params.get("letter")
            if isinstance(letter, str) and len(letter) == 1:
                yield from _exact(constraint, _Metric(_Family.LETTER_SUBSTRING, letter.lower()), params.get("N"))
        elif name == ifeval_ids.KEYWORD_FREQUENCY:
            keyword = params.get("keyword")
            if isinstance(keyword, str):
                yield from _count(
                    constraint,
                    _Metric(_Family.KEYWORD, keyword.lower()),
                    params.get("relation", DEFAULT_RELATION),
                    params.get("frequency"),
                )
        elif name == ifeval_ids.WORD_ONCE:
            keyword = params.get("keyword")
            if isinstance(keyword, str):
                yield _Count(_Metric(_Family.KEYWORD, keyword.lower()), RelationBounds(1), constraint)
        elif name == ifeval_ids.WORD_COUNT_DIFFERENT_NUMBERS:
            keyword = params.get("keyword")
            if isinstance(keyword, str):
                yield from _exact(constraint, _Metric(_Family.KEYWORD, keyword.lower()), params.get("frequency"))
        elif name == ifeval_ids.OPEN_INSTRUCT_KEYWORD_FREQUENCY:
            keywords = params.get("keyword_list")
            if _strings(keywords):
                for keyword in keywords:
                    yield from _count(
                        constraint, _Metric(_Family.KEYWORD, keyword.lower()), params.get("quantifier"), params.get("N")
                    )
        elif name == ifeval_ids.COUNT_INCREMENT_WORD:
            for key, expected in (("keyword1", 1), ("keyword2", 2)):
                keyword = single_keyword(params.get(key))
                if keyword is not None:
                    yield _Count(
                        _Metric(_Family.KEYWORD, keyword.lower()), RelationBounds(expected, expected), constraint
                    )
        elif name == ifeval_ids.CAPITAL_WORD_FREQUENCY:
            yield from _count(
                constraint,
                _Metric(_Family.CAPITAL_WORDS),
                params.get("capital_relation", DEFAULT_RELATION),
                params.get("capital_frequency"),
            )
        elif name == ifeval_ids.OPEN_INSTRUCT_CAPITAL_WORDS:
            yield from _count(
                constraint, _Metric(_Family.CAPITAL_REGEX_WORDS), params.get("quantifier"), params.get("N")
            )
        elif name == ifeval_ids.OPEN_INSTRUCT_WORD_CONSTRAINT:
            yield from _count(constraint, _Metric(_Family.SPLIT_WORDS), params.get("quantifier"), params.get("N"))
        elif name == ifeval_ids.OPEN_INSTRUCT_SENTENCE_CONSTRAINT:
            bounds = _bounds(params.get("quantifier"), params.get("N"), around=AroundTolerance.SENTENCE)
            if bounds is not None:
                yield _Count(_Metric(_Family.SENTENCES), bounds, constraint)
        elif name == ifeval_ids.COUNTING_COMPOSITION:
            sentences, words = _integer(params.get("n_sent")), _integer(params.get("n_words"))
            if sentences is not None and words is not None and sentences >= 1 and words >= 1:
                # Each composed sentence has exactly this many words after the divider substitution, and that
                # substitution can only merge words, so the raw response has at least this many.
                yield _Count(_Metric(_Family.WORDS), RelationBounds(3 * sentences * words), constraint)
        elif name == ifeval_ids.TWO_RESPONSES:
            yield _Count(_Metric(_Family.RESPONSE_PARTS), RelationBounds(2, 2), constraint)
        elif name == ifeval_ids.COPYING_MULTIPLE:
            copies = _integer(params.get("N"))
            if copies is not None and copies >= 1:
                yield _Count(_Metric(_Family.RESPONSE_PARTS), RelationBounds(copies, copies), constraint)
        elif name == ifeval_ids.KEYWORD_SPECIFIC_POSITION:
            sentence = _integer(params.get("n"))
            if sentence is not None and sentence >= 1 and isinstance(params.get("keyword"), str):
                yield _Count(_Metric(_Family.SENTENCES), RelationBounds(sentence), constraint)
        elif name in (ifeval_ids.FIRST_WORD_ANSWER, ifeval_ids.LAST_WORD_ANSWER):
            yield _Count(_Metric(_Family.WORDS), RelationBounds(1), constraint)
        elif name in (ifeval_ids.FIRST_WORD_SENT, ifeval_ids.LAST_WORD_SENT):
            yield _Count(_Metric(_Family.SENTENCES), RelationBounds(1), constraint)
        elif name in (ifeval_ids.ENGLISH_CAPITAL, ifeval_ids.ENGLISH_LOWERCASE):
            yield _Count(_Metric(_Family.LETTERS), RelationBounds(1), constraint)
        elif name in (
            ifeval_ids.SQUARE_BRACKETS,
            ifeval_ids.BIGRAM_WRAPPING,
            ifeval_ids.SENTENCE_HYPHENS,
            ifeval_ids.COUNT_UNIQUE,
            ifeval_ids.START_END,
            ifeval_ids.POSTSCRIPT,
        ):
            yield _Count(_Metric(_Family.WORDS), RelationBounds(1), constraint)
        elif name == ifeval_ids.CONSTRAINED_RESPONSE and params.get("options") is None:
            yield _Count(_Metric(_Family.WORDS), RelationBounds(1), constraint)


def _count(constraint: Constraint, metric: _Metric, relation: object, expected: object) -> Iterator[_Count]:
    bounds = _bounds(relation, expected)
    if bounds is not None:
        yield _Count(metric, bounds, constraint)


def _exact(constraint: Constraint, metric: _Metric, expected: object) -> Iterator[_Count]:
    number = _integer(expected)
    if number is not None:
        yield _Count(metric, RelationBounds(number, number), constraint)


def _conflicts(counts: Iterable[_Count]) -> Iterator[Contradiction]:
    merged: dict[_Metric, list[_Count]] = {}
    for count in counts:
        merged.setdefault(count.metric, []).append(count)
    for metric, contributions in merged.items():
        if len(contributions) < 2:
            continue
        combined = RelationBounds(0, None)
        for contribution in contributions:
            combined = _intersect(combined, contribution.bounds)
        if not _empty(combined):
            continue
        described = "; ".join(
            f"{contribution.constraint.name} {json.dumps(contribution.constraint.params, sort_keys=True)}"
            for contribution in contributions
        )
        yield Contradiction(ContradictionKind.CONFLICTING_COUNTS, f"{metric}: {described}")


def _forbidden_word_conflicts(
    required: Iterable[_Required], forbidden: Iterable[_ForbiddenWord]
) -> Iterator[Contradiction]:
    forbidden = list(forbidden)
    for requirement in required:
        if not requirement.word_occurrence:
            continue
        for forbidden_word in forbidden:
            if all(
                contains_keyword(alternative, forbidden_word.word, forbidden_word.word_boundary)
                for alternative in requirement.alternatives
            ):
                yield Contradiction(
                    ContradictionKind.FORBIDDEN_REQUIRED_WORD,
                    f"{requirement.constraint.name} requires {requirement.alternatives!r} but "
                    f"{forbidden_word.constraint.name} forbids {forbidden_word.word!r}",
                )


def _forbidden_punctuation_conflicts(
    required: Iterable[_Required], punctuation: Iterable[Constraint]
) -> Iterator[Contradiction]:
    for requirement in required:
        for constraint in punctuation:
            check = CONSTRAINTS[constraint.name]
            if all(not check(alternative, constraint.params)[0] for alternative in requirement.alternatives):
                yield Contradiction(
                    ContradictionKind.FORBIDDEN_REQUIRED_PUNCTUATION,
                    f"{requirement.constraint.name} requires {requirement.alternatives!r} but "
                    f"{constraint.name} forbids a character it contains",
                )


def _case_conflicts(constraints: list[Constraint]) -> Iterator[Contradiction]:
    names = {constraint.name for constraint in constraints}
    capital = ifeval_ids.ENGLISH_CAPITAL in names
    lowercase = ifeval_ids.ENGLISH_LOWERCASE in names
    if capital and lowercase:
        yield Contradiction(
            ContradictionKind.CONFLICTING_CASE,
            f"{ifeval_ids.ENGLISH_CAPITAL} and {ifeval_ids.ENGLISH_LOWERCASE} cannot both hold",
        )
    fixed = [
        constraint
        for constraint in constraints
        if constraint.name == ifeval_ids.CONSTRAINED_RESPONSE and constraint.params.get("options") is None
    ]
    if not fixed:
        return
    # The check accepts a response wrapped in any of the answer's markers, which changes no letter's case.
    variants = [
        response
        for bare in CONSTRAINED_RESPONSES
        for response in (bare, *(f"{wrapper}{bare}{wrapper}" for wrapper in ANSWER_WRAPPERS))
    ]
    for constraint in constraints:
        if constraint.name not in (ifeval_ids.ENGLISH_CAPITAL, ifeval_ids.ENGLISH_LOWERCASE):
            continue
        check = CONSTRAINTS[constraint.name]
        if all(not check(variant, constraint.params)[0] for variant in variants):
            yield Contradiction(
                ContradictionKind.CONFLICTING_CASE,
                f"{fixed[0].name} allows only {CONSTRAINED_RESPONSES!r}, and {constraint.name} accepts none of them",
            )


def contradictory_constraints(constraints: Iterable[Constraint]) -> tuple[Contradiction, ...]:
    """Every provable contradiction in one row's constraint set, ordered for stable output."""
    constraints = list(constraints)
    required = list(_required_texts(constraints))
    punctuation = [
        constraint
        for constraint in constraints
        if constraint.name in (ifeval_ids.NO_COMMA, ifeval_ids.PUNCTUATION_DOT, ifeval_ids.PUNCTUATION_EXCLAMATION)
    ]
    found = [
        *_conflicts(_counts(constraints)),
        *_forbidden_word_conflicts(required, _forbidden_words(constraints)),
        *_forbidden_punctuation_conflicts(required, punctuation),
        *_case_conflicts(constraints),
    ]
    unique = {(contradiction.kind, contradiction.detail): contradiction for contradiction in found}
    return tuple(unique[key] for key in sorted(unique))
