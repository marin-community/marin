# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from verifyit.modes import ifeval_ids
from verifyit.modes.ifeval_satisfiability import ContradictionKind, contradictory_constraints
from verifyit.spec import Constraint


def kinds(*constraints: Constraint) -> list[ContradictionKind]:
    return [contradiction.kind for contradiction in contradictory_constraints(constraints)]


def test_conflicting_word_bounds():
    at_least = Constraint(ifeval_ids.NUMBER_WORDS, {"relation": "at least", "num_words": 10})
    assert kinds(at_least, Constraint(ifeval_ids.NUMBER_WORDS, {"relation": "less than", "num_words": 10})) == [
        ContradictionKind.CONFLICTING_COUNTS
    ]
    assert kinds(at_least, Constraint(ifeval_ids.NUMBER_WORDS, {"relation": "less than", "num_words": 11})) == []
    assert kinds(at_least, Constraint(ifeval_ids.NUMBER_WORDS, {"relation": "at most", "num_words": 10})) == []
    assert kinds(at_least, Constraint(ifeval_ids.NUMBER_WORDS, {"relation": "exactly", "num_words": 10})) == []


def test_conflicting_sentence_bounds():
    exactly = Constraint(ifeval_ids.NUMBER_SENTENCES, {"relation": "exactly", "num_sentences": 3})
    assert kinds(exactly, Constraint(ifeval_ids.NUMBER_SENTENCES, {"relation": "at most", "num_sentences": 2})) == [
        ContradictionKind.CONFLICTING_COUNTS
    ]
    assert kinds(exactly, Constraint(ifeval_ids.NUMBER_SENTENCES, {"relation": "at least", "num_sentences": 3})) == []


def test_divider_paragraph_counts_conflict():
    three = Constraint(ifeval_ids.NUMBER_PARAGRAPHS, {"num_paragraphs": 3})
    assert kinds(three, Constraint(ifeval_ids.DIVIDED_PARAGRAPHS, {})) == [ContradictionKind.CONFLICTING_COUNTS]
    assert kinds(three, Constraint(ifeval_ids.NUMBER_PARAGRAPHS, {"num_paragraphs": 3})) == []


def test_blank_line_paragraph_counts_are_separate_from_divider_counts():
    nth = Constraint(
        ifeval_ids.NTH_PARAGRAPH_FIRST_WORD,
        {"num_paragraphs": 3, "nth_paragraph": 2, "first_word": "crash"},
    )
    assert kinds(nth, Constraint(ifeval_ids.DIVIDED_PARAGRAPHS2, {})) == [ContradictionKind.CONFLICTING_COUNTS]
    assert kinds(nth, Constraint(ifeval_ids.DIVIDED_PARAGRAPHS, {})) == []


def test_bullet_and_section_counts_conflict():
    bullets = Constraint(ifeval_ids.NUMBER_BULLET_LISTS, {"num_bullets": 3})
    assert kinds(bullets, Constraint(ifeval_ids.NUMBER_BULLET_LISTS, {"num_bullets": 4})) == [
        ContradictionKind.CONFLICTING_COUNTS
    ]
    sections = Constraint(ifeval_ids.MULTIPLE_SECTIONS, {"num_sections": 2, "section_spliter": "Section"})
    assert kinds(
        sections, Constraint(ifeval_ids.MULTIPLE_SECTIONS, {"num_sections": 3, "section_spliter": "section"})
    ) == [ContradictionKind.CONFLICTING_COUNTS]
    assert (
        kinds(sections, Constraint(ifeval_ids.MULTIPLE_SECTIONS, {"num_sections": 3, "section_spliter": "Part"})) == []
    )


def test_letter_and_keyword_counts_conflict():
    letter = Constraint(ifeval_ids.LETTER_FREQUENCY, {"letter": "z", "let_relation": "at least", "let_frequency": 3})
    assert kinds(
        letter,
        Constraint(ifeval_ids.LETTER_COUNTING2, {"letter": "z", "let_relation": "less than", "let_frequency": 3}),
    ) == [ContradictionKind.CONFLICTING_COUNTS]
    assert (
        kinds(
            letter,
            Constraint(ifeval_ids.LETTER_COUNTING2, {"letter": "z", "let_relation": "less than", "let_frequency": 4}),
        )
        == []
    )
    frequency = Constraint(ifeval_ids.KEYWORD_FREQUENCY, {"keyword": "ocean", "relation": "less than", "frequency": 1})
    assert kinds(frequency, Constraint(ifeval_ids.WORD_ONCE, {"keyword": "ocean"})) == [
        ContradictionKind.CONFLICTING_COUNTS
    ]
    assert kinds(frequency, Constraint(ifeval_ids.KEYWORD_EXISTENCE, {"keywords": ["sea"]})) == []


def test_open_instruct_letter_counts_stay_separate_from_keyword_letter_counts():
    # The two checks lowercase the text before counting: one compares each lowercased character, the other
    # counts occurrences of the lowercased letter as a substring, which can differ for a multi-character
    # lowercase mapping.
    keyword = Constraint(ifeval_ids.LETTER_FREQUENCY, {"letter": "z", "let_relation": "less than", "let_frequency": 1})
    open_instruct = Constraint(ifeval_ids.OPEN_INSTRUCT_LETTER_FREQUENCY, {"letter": "z", "N": 3})
    assert kinds(keyword, open_instruct) == []


def test_response_part_counts_conflict():
    copies = Constraint(ifeval_ids.COPYING_MULTIPLE, {"prompt_to_repeat": "hello", "N": 3})
    assert kinds(copies, Constraint(ifeval_ids.TWO_RESPONSES, {})) == [ContradictionKind.CONFLICTING_COUNTS]
    assert (
        kinds(
            Constraint(ifeval_ids.COPYING_MULTIPLE, {"prompt_to_repeat": "hello", "N": 2}),
            Constraint(ifeval_ids.TWO_RESPONSES, {}),
        )
        == []
    )


def test_composition_word_count_conflicts():
    composition = Constraint(ifeval_ids.COUNTING_COMPOSITION, {"n_sent": 2, "n_words": 3})
    assert kinds(composition, Constraint(ifeval_ids.NUMBER_WORDS, {"relation": "less than", "num_words": 18})) == [
        ContradictionKind.CONFLICTING_COUNTS
    ]
    assert kinds(composition, Constraint(ifeval_ids.NUMBER_WORDS, {"relation": "exactly", "num_words": 18})) == []
    # The composition counts words after the divider markup is removed, which can only merge words, so a larger
    # raw word count remains satisfiable.
    assert kinds(composition, Constraint(ifeval_ids.NUMBER_WORDS, {"num_words": 217})) == []


def test_open_instruct_sentence_around_uses_one_sentence_tolerance():
    around = Constraint(ifeval_ids.OPEN_INSTRUCT_SENTENCE_CONSTRAINT, {"quantifier": "around", "N": 2})
    assert kinds(around, Constraint(ifeval_ids.NUMBER_SENTENCES, {"relation": "exactly", "num_sentences": 5})) == [
        ContradictionKind.CONFLICTING_COUNTS
    ]
    assert (
        kinds(
            Constraint(ifeval_ids.OPEN_INSTRUCT_SENTENCE_CONSTRAINT, {"quantifier": "around", "N": 4}),
            Constraint(ifeval_ids.NUMBER_SENTENCES, {"relation": "exactly", "num_sentences": 5}),
        )
        == []
    )


def test_conflicting_letter_case():
    capital = Constraint(ifeval_ids.ENGLISH_CAPITAL, {})
    lower = Constraint(ifeval_ids.ENGLISH_LOWERCASE, {})
    assert kinds(capital, lower) == [ContradictionKind.CONFLICTING_CASE]
    assert kinds(capital, Constraint(ifeval_ids.NUMBER_WORDS, {"num_words": 3})) == []


def test_forbidden_word_required_by_another_constraint():
    forbidden = Constraint(ifeval_ids.FORBIDDEN_WORDS, {"forbidden_words": ["ocean"]})
    assert kinds(forbidden, Constraint(ifeval_ids.KEYWORD_EXISTENCE, {"keywords": ["ocean"]})) == [
        ContradictionKind.FORBIDDEN_REQUIRED_WORD
    ]
    assert kinds(forbidden, Constraint(ifeval_ids.KEYWORD_EXISTENCE, {"keywords": ["sea"]})) == []
    assert (
        kinds(forbidden, Constraint(ifeval_ids.KEYWORD_EXISTENCE, {"keywords": ["ocean"], "word_boundary": False})) == []
    )


def test_forbidden_word_does_not_hide_inside_a_longer_keyword():
    forbidden = Constraint(ifeval_ids.FORBIDDEN_WORDS, {"forbidden_words": ["cat"]})
    assert kinds(forbidden, Constraint(ifeval_ids.KEYWORD_EXISTENCE, {"keywords": ["cats"]})) == []
    assert kinds(forbidden, Constraint(ifeval_ids.KEYWORD_EXISTENCE, {"keywords": ["cat"]})) == [
        ContradictionKind.FORBIDDEN_REQUIRED_WORD
    ]


def test_forbidden_punctuation_required_by_another_constraint():
    no_dot = Constraint(ifeval_ids.PUNCTUATION_DOT, {})
    assert kinds(no_dot, Constraint(ifeval_ids.END_CHECKER, {"end_phrase": "Best regards."})) == [
        ContradictionKind.FORBIDDEN_REQUIRED_PUNCTUATION
    ]
    assert kinds(no_dot, Constraint(ifeval_ids.END_CHECKER, {"end_phrase": "Best regards"})) == []
    no_comma = Constraint(ifeval_ids.NO_COMMA, {})
    assert kinds(no_comma, Constraint(ifeval_ids.KEYWORD_EXISTENCE, {"keywords": ["hello, world"]})) == [
        ContradictionKind.FORBIDDEN_REQUIRED_PUNCTUATION
    ]


def test_fixed_constrained_response_conflicts_with_a_case_check():
    response = Constraint(ifeval_ids.CONSTRAINED_RESPONSE, {})
    assert kinds(response, Constraint(ifeval_ids.ENGLISH_LOWERCASE, {})) == [ContradictionKind.CONFLICTING_CASE]
    assert kinds(response, Constraint(ifeval_ids.ENGLISH_CAPITAL, {})) == [ContradictionKind.CONFLICTING_CASE]


def test_fixed_constrained_response_can_be_quoted_and_so_fits_json():
    response = Constraint(ifeval_ids.CONSTRAINED_RESPONSE, {})
    assert kinds(response, Constraint(ifeval_ids.JSON_FORMAT, {})) == []
    assert kinds(response, Constraint(ifeval_ids.END_CHECKER, {"end_phrase": "An answer"})) == []


def test_constrained_response_options_keep_their_own_wording():
    response = Constraint(ifeval_ids.CONSTRAINED_RESPONSE, {"options": ["I think yes.", "I think no."]})
    assert kinds(response, Constraint(ifeval_ids.ENGLISH_LOWERCASE, {})) == []
    assert kinds(response, Constraint(ifeval_ids.PUNCTUATION_DOT, {})) == [
        ContradictionKind.FORBIDDEN_REQUIRED_PUNCTUATION
    ]


def test_punctuation_only_constrained_options_need_no_word():
    response = Constraint(ifeval_ids.CONSTRAINED_RESPONSE, {"options": ["!!"]})
    assert kinds(response, Constraint(ifeval_ids.NUMBER_WORDS, {"relation": "less than", "num_words": 1})) == []


def test_a_forbidden_word_all_constrained_responses_use():
    response = Constraint(ifeval_ids.CONSTRAINED_RESPONSE, {})
    assert kinds(response, Constraint(ifeval_ids.FORBIDDEN_WORDS, {"forbidden_words": ["answer"]})) == [
        ContradictionKind.FORBIDDEN_REQUIRED_WORD
    ]
    assert kinds(response, Constraint(ifeval_ids.FORBIDDEN_WORDS, {"forbidden_words": ["no"]})) == []


@pytest.mark.parametrize(
    "constraints",
    [
        (
            Constraint(ifeval_ids.NUMBER_WORDS, {"num_words": "ten"}),
            Constraint(ifeval_ids.NUMBER_WORDS, {"num_words": 3}),
        ),
        (Constraint(ifeval_ids.KEYWORD_EXISTENCE, {"keywords": "ocean"}), Constraint(ifeval_ids.FORBIDDEN_WORDS, {})),
        (Constraint("made_up:constraint", {}), Constraint(ifeval_ids.NUMBER_WORDS, {"num_words": 3})),
        (
            Constraint(ifeval_ids.KEYWORD_FREQUENCY, {"keyword": "ocean", "relation": "unlisted", "frequency": 1}),
            Constraint(ifeval_ids.WORD_ONCE, {"keyword": "ocean"}),
        ),
    ],
)
def test_malformed_or_unrelated_constraints_are_not_flagged(constraints):
    assert contradictory_constraints(constraints) == ()
