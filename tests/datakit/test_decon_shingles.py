# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from marin.datakit.decon import ATTRIBUTE_SCHEMA, ITEM_SCHEMA, mark_source
from marin.datakit.decon_shingles import (
    MIN_OVERLAP,
    Pair,
    Question,
    item_questions,
    posed_pairs,
    question_shingles,
    score_shingles,
)
from marin.datakit.normalize import NormalizedData
from zephyr.context import ZephyrContext
from zephyr.runners import InlineRunner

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
RESOURCES = ResourceConfig(cpu=1, ram="1g")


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


def test_shingle_scores_are_marked_by_the_datakit_mark_step(tmp_path):
    empty = {"suite": "test", "answer": "", "prompt": "", "passage": "", "choices_mode": "none", "reason": ""}
    _write(
        tmp_path / "items/bench.parquet",
        [{"id": "bench:1", "eval": "bench", "question": EVAL_PROBLEM, "choices": [], **empty}],
        ITEM_SCHEMA,
    )
    _write(
        tmp_path / "normalized/part-00000-of-00002.parquet",
        [{"id": "a0", "text": CLEAN}, {"id": "a1", "text": RESTATED}],
    )
    # A source normalized without deduplication repeats the ID of a repeated text.
    _write(
        tmp_path / "normalized/part-00001-of-00002.parquet",
        [{"id": "b0", "text": CLEAN.upper()}, {"id": "a1", "text": RESTATED}],
    )
    normalized = NormalizedData(main_output_dir=str(tmp_path / "normalized"), dup_output_dir="", counters={})
    scores = score_shingles(
        normalized=normalized,
        questions=question_shingles(item_questions(str(tmp_path / "items"))),
        output_path=str(tmp_path / "score"),
    )
    attributes = mark_source(
        normalized=normalized,
        scores=scores,
        cutoff=MIN_OVERLAP,
        flagged_sample_size=4,
        output_path=str(tmp_path / "marks"),
        worker_resources=RESOURCES,
        max_workers=1,
        zephyr_context=ZephyrContext(name="mark", resources=RESOURCES, max_workers=1, stage_runner_factory=InlineRunner),
    )
    main = Path(attributes.main_output_dir)
    first = pq.read_table(main / "part-00000-of-00002.parquet")
    assert first.schema.equals(ATTRIBUTE_SCHEMA)
    assert first.to_pylist() == [
        {"id": "a0", "partition_id": 0, "contaminated": False, "max_score": 0.0, "matched_items": []},
        {"id": "a1", "partition_id": 0, "contaminated": True, "max_score": 0.8, "matched_items": ["bench:1"]},
    ]
    assert pq.read_table(main / "part-00001-of-00002.parquet").to_pylist() == [
        {"id": "b0", "partition_id": 1, "contaminated": False, "max_score": 0.0, "matched_items": []},
        {"id": "a1", "partition_id": 1, "contaminated": True, "max_score": 0.8, "matched_items": ["bench:1"]},
    ]
    [row] = pq.read_table(Path(attributes.flagged_output_dir) / "part-00000-of-00002.parquet").to_pylist()
    assert (row["id"], row["text"], row["matched_evals"]) == ("a1", RESTATED, ["bench"])
