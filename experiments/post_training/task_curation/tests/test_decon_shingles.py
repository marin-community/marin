# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marin.datakit.decon import ITEM_SCHEMA

from experiments.post_training.task_curation.decon_shingles import (
    MAX_QUESTION_CHARS,
    Pair,
    Question,
    item_questions,
    posed_pairs,
    question_shingles,
)

EVAL_PROBLEM = (
    r"Let $x$ satisfy $\dfrac{x}{3} + 17 = 42$. Find the value of $2x - 5$ and explain each step of your "
    "reasoning so that a careful reader can check the arithmetic."
)
RESTATED = (
    r"Problem: Let x satisfy \[\frac{x}{3}+17=42\]. Find the value of 2x-5 and explain each step of your "
    "reasoning so that a careful reader can check the arithmetic.\n\nPut the final answer in \\boxed{}."
)
CLEAN = "Name a prime number between twenty and thirty and explain how you checked that it has no divisors."
GENERATOR_INSTRUCTIONS = (
    "Read the puzzle carefully, reason about each constraint in turn, and write only the final answer "
    "inside a box at the very end of your response without any extra commentary."
)
GEOMETRY_PROBLEM = (
    r"In triangle $ABC$, let $D$ be the midpoint of $BC$, and let the circle through $A$, $B$ and $D$ meet $AC$ again "
    r"at $E$. Prove that $DE = DC$."
)
RENAMED = (
    r"In triangle $PQR$, let $S$ be the midpoint of $QR$, and let the circle through $P$, $Q$ and $S$ meet $PR$ again "
    r"at $T$. Prove that $ST = SR$."
)


def _write(path: Path, rows: list[dict], schema: pa.Schema | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), str(path))


def test_a_restated_question_is_posed_whatever_its_latex_and_added_text():
    questions = question_shingles([Question("bench", "bench:1", EVAL_PROBLEM)])
    # `$2x$` gives a number and a name where a plain `2x` is one word, so 6 of the question's 30 shingles differ.
    assert posed_pairs(questions, [CLEAN, RESTATED]) == [Pair(1, "bench", "bench:1", 0.8)]


def test_a_question_with_renamed_points_is_posed():
    questions = question_shingles([Question("bench", "bench:1", GEOMETRY_PROBLEM)])
    assert posed_pairs(questions, [CLEAN, RENAMED]) == [Pair(1, "bench", "bench:1", 1.0)]


def test_plain_letter_lists_with_the_same_repetitions_are_distinct():
    letters = "Read the sequence: a, a, a, b, c, a, c, b, z, z"
    puzzle = "Make a palindrome: t, t, t, d, k, t, k, d, y, y"
    questions = question_shingles([Question("bench", "letters", letters)])
    assert posed_pairs(questions, [puzzle, letters]) == [Pair(1, "bench", "letters", 1.0)]


def test_spacing_in_math_preserves_products_and_their_repeated_variables():
    problem = r"Find all positive integers $x,y$ satisfying $x + y + xy = 16$."
    questions = question_shingles([Question("bench", "product", problem)])
    spaced = r"Find all positive integers $a,b$ satisfying $a + b + a b = 16$."
    other = r"Find all positive integers $a,b,c$ satisfying $ab + ac + bc = 16$."
    assert posed_pairs(questions, [spaced, other]) == [Pair(0, "bench", "product", 1.0)]


@pytest.mark.parametrize(
    "display",
    [
        r"\begin{align*}p q &= p + q \\ q p &= 16\end{align*}",
        r"$\begin{pmatrix}p q & = p + q \\ q p & = 16\end{pmatrix}$",
    ],
)
def test_math_environment_names_do_not_count_as_variables(display):
    questions = question_shingles([Question("bench", "system", r"Solve the system $xy = x + y$, $yx = 16$ over reals.")])
    assert posed_pairs(questions, [f"Solve the system {display} over reals."]) == [Pair(0, "bench", "system", 1.0)]


def test_shared_diagram_code_does_not_pose_an_unrelated_question():
    diagram = """[asy]
    size(200); defaultpen(linewidth(0.8)); pair A = (0,0), B = (1,2), C = (3,0);
    draw(A--B--C--cycle); draw(circle(A,1));
    label("A", A, SW); label("B", B, N); label("C", C, SE);
    [/asy]"""
    questions = question_shingles([Question("bench", "geometry", f"{diagram} {GEOMETRY_PROBLEM} {diagram}")])
    assert posed_pairs(questions, [f"{diagram} {CLEAN}", RENAMED]) == [Pair(1, "bench", "geometry", 1.0)]


def test_stripping_a_diagram_does_not_make_a_short_area_prompt_match_every_shape():
    trapezoid = "What is the number of square units in the area of this trapezoid? [asy]draw(A--B--C--D--cycle);[/asy]"
    triangle = "What is the number of square units in the area of a triangle whose sides measure 5, 5 and 6 units?"
    questions = question_shingles([Question("bench", "trapezoid", trapezoid), Question("bench", "triangle", triangle)])
    assert posed_pairs(questions, [triangle, trapezoid]) == [
        Pair(1, "bench", "trapezoid", 1.0),
        Pair(0, "bench", "triangle", 1.0),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "已知三角形的三条边长分别为三四五求其面积",
        "この三角形の面積を求めなさい",
        "삼각형의세변의길이가주어질때넓이를구하시오",
    ],
)
def test_unspaced_cjk_questions_keep_their_shingles(text):
    questions = question_shingles([Question("bench", "triangle", text)])
    assert posed_pairs(questions, [CLEAN, " ".join(text)]) == [Pair(1, "bench", "triangle", 1.0)]


def test_generator_instructions_shared_across_a_source_do_not_match_a_question_that_quotes_them():
    generated = [f"Puzzle {index}: arrange {index + 3} colored tiles.\n{GENERATOR_INSTRUCTIONS}" for index in range(8)]
    questions = question_shingles(
        [
            Question("bench", "bench:instructions", f"Puzzle: {GENERATOR_INSTRUCTIONS}"),
            Question("bench", "bench:1", EVAL_PROBLEM),
        ]
    )
    assert [(pair.text, pair.item_id) for pair in posed_pairs(questions, [*generated, RESTATED])] == [(8, "bench:1")]


def test_stock_phrasing_shared_by_many_texts_does_not_pose_a_question_alone():
    stock = r"Let $x$, $y$ and $z$ be positive real numbers such that $x + y + z = 1$. Find the maximum value of "
    # 30 of 6,031 texts share the stock sentence: too few for the template cut, enough to weigh little.
    texts = [stock + f"$x^{{{k}}} y + {k + 2} y^{{{k + 1}}} z$." for k in range(30)]
    texts += [
        f"Compute {i} times {i + 7} and then subtract {3 * i} from the product of those two numbers."
        for i in range(6000)
    ]
    texts.append(RESTATED)
    questions = question_shingles(
        [
            Question("bench", "bench:stock", stock + r"$(x + 2y)(y + 2z)(z + 2x)$."),
            Question("bench", "bench:1", EVAL_PROBLEM),
        ]
    )
    assert [(pair.text, pair.item_id) for pair in posed_pairs(questions, texts)] == [(6030, "bench:1")]


def test_duplicate_texts_are_all_flagged_without_triggering_template_removal():
    questions = question_shingles([Question("bench", "bench:1", EVAL_PROBLEM)])
    texts = [RESTATED] * 6 + [
        f"Unrelated arithmetic exercise {index}: multiply {index + 2} by {index + 5}." for index in range(4)
    ]
    assert [pair.text for pair in posed_pairs(questions, texts)] == [0, 1, 2, 3, 4, 5]


def test_currency_dollars_and_latex_text_do_not_corrupt_math_names():
    currency_q = question_shingles(
        [
            Question(
                "bench",
                "bench:currency",
                "Pay $5 when Alice meets Bob at the corner store and buys fresh apples for $10 total.",
            )
        ]
    )
    assert (
        posed_pairs(
            currency_q,
            ["Pay $5 when Carol joins Dave at the bakery shop and gets warm bread for $10 total."],
        )
        == []
    )

    mixed_q = question_shingles(
        [Question("bench", "bench:mixed", "He paid $5 for $x + y$ apples and checked that $x = y$ holds in every case.")]
    )
    assert posed_pairs(mixed_q, ["He paid $5 for $a + b$ apples and checked that $a = b$ holds in every case."]) == [
        Pair(0, "bench", "bench:mixed", 1.0)
    ]

    text_in_math_q = question_shingles(
        [
            Question(
                "bench",
                "bench:text",
                r"Let $x \in \mathbb{R}$ such that $\text{the sum of squares is positive}$ and $x > 0$.",
            )
        ]
    )
    assert posed_pairs(
        text_in_math_q, [r"Let $y \in \mathbb{R}$ such that the sum of squares is positive and $y > 0$."]
    ) == [Pair(0, "bench", "bench:text", 1.0)]


def test_item_questions_skips_excluded_rows_and_rejects_empty_dir(tmp_path):
    empty = {"suite": "test", "answer": "", "prompt": "", "passage": "", "choices_mode": "none", "reason": ""}
    _write(
        tmp_path / "items/bench.parquet",
        [
            {"id": "bench:1", "eval": "bench", "question": EVAL_PROBLEM, "choices": ["75", "80"], **empty},
            {"id": "bench:2", "eval": "bench", "question": CLEAN, "choices": [], **{**empty, "reason": "skipped"}},
            {**empty, "id": "bench:3", "eval": "bench", "question": "True?", "choices": ["Yes", "No"], "passage": CLEAN},
            {**empty, "id": "bench:4", "eval": "bench", "question": CLEAN, "passage": "a" * MAX_QUESTION_CHARS},
        ],
        ITEM_SCHEMA,
    )
    questions = list(item_questions(str(tmp_path / "items")))
    assert questions == [
        Question("bench", "bench:1", f"{EVAL_PROBLEM}\n75\n80"),
        Question("bench", "bench:3", f"True?\nYes\nNo\n{CLEAN}"),
        Question("bench", "bench:4", f"{CLEAN}\n" + "a" * (MAX_QUESTION_CHARS - len(CLEAN) - 1)),
    ]
    with pytest.raises(ValueError, match="no parquet shards"):
        list(item_questions(str(tmp_path / "missing")))
