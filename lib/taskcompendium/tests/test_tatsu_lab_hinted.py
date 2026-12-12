# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""GSM8K and OlympiadBench hint construction and scoring.

Expected GSM8K prompts were rendered by tatsu-lab/hinted-scaling-laws at
c0490e53ba8eae58bf5375f6b56956f0d57dad30 (GSM8KDelphiProblem.hinted_prompt_at_level with its
mask_word and truncate_word) on the synthetic rows below.
"""

import re

import pytest

from taskcompendium.importers.evalchemy.scorers.main import score
from taskcompendium.importers.evaluation_harness import HarnessTemplate, compile_generation_documents
from taskcompendium.importers.tatsu_lab.gsm8k_grader import grade_gsm8k_hinted
from taskcompendium.importers.tatsu_lab.hinted import (
    HINT_LEVELS,
    HintMethod,
    gsm8k_block,
    gsm8k_example,
    gsm8k_rows,
    hint_block_prompt,
    mask_words,
    math_reference,
    minerva_exemplars,
    olympiad_document,
    olympiad_rows,
    redact_answer,
    redact_math_answer,
    truncate_words,
)

EXEMPLARS = (
    {
        "question": "Ann has 3 apples and buys 4 more. How many apples does she have?",
        "answer": "Ann has 3 + 4 = <<3+4=7>>7 apples.\n#### 7",
    },
    {
        "question": "A box holds 2 rows of 6 eggs. How many eggs?",
        "answer": "There are 2 * 6 = <<2*6=12>>12 eggs.\n#### 12",
    },
)
TARGET = {
    "question": "Tom reads 9 pages a day for 2 days. How many pages does he read?",
    "answer": "Tom reads 9 * 2 = <<9*2=18>>18 pages in total, so 18 pages.\n#### 18",
}
EXEMPLAR_BLOCKS = (
    "Question: Ann has 3 apples and buys 4 more. How many apples does she have?\nHint: {first}\n"
    "Answer: Ann has 3 + 4 = <<3+4=7>>7 apples.\n#### 7\n\n"
    "Question: A box holds 2 rows of 6 eggs. How many eggs?\nHint: {second}\n"
    "Answer: There are 2 * 6 = <<2*6=12>>12 eggs.\n#### 12\n\n"
    "Question: Tom reads 9 pages a day for 2 days. How many pages does he read?\nHint: {target}\nAnswer:"
)


def gsm8k_prompt(method: HintMethod, level: float) -> str:
    exemplars = [gsm8k_example(document, f"train:{index}") for index, document in enumerate(EXEMPLARS)]
    prompt, _ = hint_block_prompt(
        gsm8k_example(TARGET, "0"), exemplars, method, level, render=gsm8k_block, redact=redact_answer
    )
    return prompt


def test_truncation_shows_a_word_prefix_and_redacts_the_answer():
    assert gsm8k_prompt(HintMethod.TRUNCATION, 0.5) == EXEMPLAR_BLOCKS.format(
        first="Ann has 3 +", second="There are 2 *", target="Tom reads 9 * 2 = <<9*2=<mask>>><mask>"
    )


def test_masking_keeps_seeded_words_and_does_not_redact():
    assert gsm8k_prompt(HintMethod.MASKING, 0.5) == EXEMPLAR_BLOCKS.format(
        first="<mask> has 3 <mask> <mask> = <mask> apples.",
        second="<mask> are 2 * <mask> = <mask> <mask>",
        target="<mask> <mask> <mask> * 2 = <<9*2=18>>18 pages in total, <mask> <mask> <mask>",
    )


def test_masking_preserves_newlines_and_repeated_spaces():
    # GSM8K rationales span several lines; the paper's masking keeps the whitespace between words.
    masked = mask_words("alpha beta  gamma\ndelta epsilon zeta", 0.3, seed="p|0")
    assert masked == "<mask> <mask>  gamma\n<mask> <mask> zeta"


def test_truncation_keeps_the_ceiling_of_the_word_fraction():
    # 0.2 of 6 words is 1.2: the paper keeps ceil = 2 words, where round or floor would keep 1.
    assert truncate_words("alpha beta  gamma\ndelta epsilon zeta", 0.2) == "alpha beta"


def test_redaction_spares_longer_numbers_and_matches_grouped_spellings():
    # The reference guard also spares a sentence-final "18.", as the paper's redaction does.
    assert redact_answer("18 of 180 and 1.18 then 18 or 18.", "18") == "<mask> of 180 and 1.18 then <mask> or 18."
    assert redact_answer("paid $2,125 or 2125", "2125") == "paid $<mask> or <mask>"


def test_hinted_gsm8k_rows_cover_each_level_with_the_plain_exemplars():
    pool = [{"question": f"Pool question {index}?", "answer": f"Work {index}.\n#### {index}"} for index in range(9)]
    [plain] = compile_generation_documents([TARGET], pool, HarnessTemplate(name="gsm8k", num_fewshot=5))
    rows = list(gsm8k_rows([TARGET], pool, HintMethod.TRUNCATION, source_row_prefix="gsm8k:test"))
    assert [row["hint_level"] for row in rows] == list(HINT_LEVELS)
    exemplar_questions = [pool[index]["question"] for index in plain["fewshot_indices"]]
    for row in rows:
        assert re.findall(r"Question: (.*)\n", row["prompt"]) == [*exemplar_questions, TARGET["question"]]
        assert row["grading"] == {"expected": "18"}


# Each reference ends before the first box, drops a dangling relation, and closes the math the cut leaves open.
# The $$ case checks that an unpaired $$ keeps no part of the answer. The single-block derivation follows
# MATH-500 test/algebra/2253 and must keep its steps.
SOLUTIONS = [
    ("So the answer is $\\boxed{5}$.", "So the answer is"),
    ("First, $x+1=6$. Therefore, the domain is $\\boxed{[2,5)}$.", "First, $x+1=6$. Therefore, the domain is"),
    (
        "We get\n\n$$-\\frac{3}{2}a=b$$Since $6y=b$, we have\n\n$$\\frac{a}{b}=\\boxed{-\\frac{2}{3}}.$$",
        "We get\n\n$$-\\frac{3}{2}a=b$$Since $6y=b$, we have\n\n$$\\frac{a}{b}$$",
    ),
    ("\\begin{align*}\n2x &= 4 \\\\\nx &= \\boxed{2}\n\\end{align*}", "\\begin{align*}\n2x &= 4 \\\\\nx \\end{align*}"),
    ("Hence $\\tan A = \\boxed{2}$.\n\nAlternatively, $\\tan A=\\boxed{2}$.", "Hence $\\tan A$"),
    (
        "We have $9\\&2 = \\frac{\\sqrt{20}}{\\sqrt{16}} = \\boxed{\\frac{\\sqrt{5}}{2}}.$",
        "We have $9\\&2 = \\frac{\\sqrt{20}}{\\sqrt{16}}$",
    ),
]


@pytest.mark.parametrize(("solution", "expected"), SOLUTIONS)
def test_math_reference_stops_before_the_first_box(solution, expected):
    assert math_reference(solution) == expected


def test_math_redaction_masks_latex_verbatim_and_sentence_final_answers():
    # MATH answers are LaTeX: mask the exact answer but not a longer expression.
    assert (
        redact_math_answer(r"so $x=\frac{2}{3}$, not \frac{2}{30}", r"\frac{2}{3}") == r"so $x=<mask>$, not \frac{2}{30}"
    )
    # Unlike the paper's GSM8K guard, MATH also masks an answer that ends a sentence, but not one inside a decimal.
    assert redact_math_answer("so 16 = 16.\nNot 16.5 or 160.", "16") == "so <mask> = <mask>.\nNot 16.5 or 160."
    assert redact_math_answer(r"the angle is $30^\circ.$", r"30^\circ") == r"the angle is $<mask>.$"


def test_minerva_exemplar_references_hold_no_final_answer():
    for exemplar in minerva_exemplars():
        assert "boxed" not in exemplar.reference and "Final Answer" not in exemplar.reference
        assert exemplar.answer not in exemplar.reference


# Cases from the paper's tests/benchmarks/test_gsm8k.py (strict_extract and verify).
@pytest.mark.parametrize(
    ("response", "expected", "reward", "extracted"),
    [
        ("so 18 eggs.\n#### 18\n", "18", 1.0, "18"),
        ("#### $460\n", "460", 1.0, "460"),
        ("####   26", "26", 1.0, "26"),
        ("#### 1,430.", "1430", 1.0, "1430"),
        ("#### 12\nQuestion: next one\n#### 99", "99", 0.0, "12"),
        ("the answer is 18", "18", 0.0, None),
        ("#### 12.00", "12", 1.0, "12.00"),
        ("#### 2,125", "2125", 1.0, "2125"),
        ("#### 13", "12", 0.0, "13"),
    ],
)
def test_first_hash_scorer_matches_the_paper_rule(response, expected, reward, extracted):
    result = grade_gsm8k_hinted(expected, response)
    assert (result.reward, result.detail["extracted"]) == (reward, extracted)


def minerva_reply(answer: str) -> str:
    return f"We compute it.\nFinal Answer: The final answer is ${answer}$. I hope it is correct."


# Reference forms that lm-eval's Minerva normalization cannot match to themselves or misreads, from a check of
# the pinned MATH-500 file: an interval, a vector, a decimal without a leading zero, a short-form fraction, a
# mixed number and an unordered list.
@pytest.mark.parametrize(
    ("reference", "right", "wrong"),
    [
        ("(-2,1)", "(-2,1)", "(-2,2)"),
        (
            r"\begin{pmatrix} 1 \\ 2 \end{pmatrix}",
            r"\begin{pmatrix} 1 \\ 2 \end{pmatrix}",
            r"\begin{pmatrix} 2 \\ 1 \end{pmatrix}",
        ),
        (".35625", "0.35625", "0.3562"),
        (r"\frac9{19}", r"\frac{9}{19}", r"\frac{19}{9}"),
        (r"1\frac{4}{5}", r"\frac{9}{5}", r"\frac{4}{5}"),
        ("3, 5, 7", "7, 5, 3", "357"),
    ],
)
def test_hinted_math_scorer_grades_answers_minerva_exact_match_cannot(reference, right, wrong):
    config = {"document": {"solution": rf"So the answer is $\boxed{{{reference}}}$."}}
    assert score("minerva_math_verify", config, minerva_reply(right)).reward == 1.0
    assert score("minerva_math_verify", config, minerva_reply(wrong)).reward == 0.0


def test_math_redaction_masks_each_element_of_an_integer_list_answer():
    # Answers like "1,3,5"; read as one comma-grouped number (135) nothing would be masked.
    assert redact_math_answer("So n is 1, 3 or 5, never 13.", "1,3,5") == "So n is <mask>, <mask> or <mask>, never 13."
    assert redact_math_answer("She paid 2,125 dollars.", "2,125") == "She paid <mask> dollars."


def olympiad_row(solution: str, final_answer: str) -> dict:
    return {
        "id": 7,
        "question": "Find all positive integers $n$ with the property.",
        "solution": [solution, "An alternative solution."],
        "final_answer": [final_answer],
        "subfield": "Number Theory",
    }


def test_olympiad_rows_grade_a_dollar_wrapped_list_answer():
    row = olympiad_row("The answers are $69$ and $84$. Indeed, each works.", "$69$,$84$.")
    [unhinted] = olympiad_rows(
        [olympiad_document(row)], HintMethod.NONE, max_reference_chars=10**6, source_row_prefix="o"
    )
    config = unhinted["grading"]
    assert score("minerva_math_verify", config, minerva_reply("69, 84")).reward == 1.0
    assert score("minerva_math_verify", config, minerva_reply("69, 85")).reward == 0.0


def test_olympiad_truncation_hint_masks_an_answer_stated_first():
    # OlympiadBench solutions often open with the answer, so even the shortest truncation hint would leak it.
    row = olympiad_row("The answer is 2. We first show that two moves suffice, then that one does not.", "2")
    rows = olympiad_rows(
        [olympiad_document(row)], HintMethod.TRUNCATION, max_reference_chars=10**6, source_row_prefix="o"
    )
    shortest = next(row for row in rows if row["hint_level"] == 0.2)
    assert shortest["hint_text"] == "The answer is <mask>."


# OlympiadBench writes answers in spaced LaTeX more often than MATH does; these forms come from problems
# 1614, 2603 and 1929 of the pinned split.
@pytest.mark.parametrize(
    ("text", "answer", "expected"),
    [
        ("so the answer is $2 n-2$.", "2n-2", "so the answer is $<mask>$."),
        (r"giving \mathbf{1 9 1 3 3}.", "19133", r"giving \mathbf{<mask>}."),
        (r"the pairs are $\{(1,1),(3,2)\}$", "(1,1), (3,2)", r"the pairs are $\{<mask>\}$"),
    ],
)
def test_math_redaction_matches_answers_across_spacing_and_dollar_signs(text, answer, expected):
    assert redact_math_answer(text, answer) == expected


def test_olympiad_masking_hints_never_show_an_answer_stated_first():
    row = olympiad_row("The answer is 2. We first show that two moves suffice, then that one does not.", "2")
    rows = olympiad_rows([olympiad_document(row)], HintMethod.MASKING, max_reference_chars=10**6, source_row_prefix="o")
    assert all("2" not in row["hint_text"] for row in rows)
