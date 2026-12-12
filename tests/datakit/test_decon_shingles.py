# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from marin.datakit.decon import ATTRIBUTE_SCHEMA, ITEM_SCHEMA
from marin.datakit.decon_shingles import Question, TextRecord, flag_records, mark_shingles
from marin.datakit.normalize import NormalizedData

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


def _write(path: Path, rows: list[dict], schema: pa.Schema | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), str(path))


def test_a_restated_question_is_flagged_whatever_its_latex_and_added_text():
    records = [TextRecord("restated", RESTATED), TextRecord("clean", CLEAN)]
    flags = flag_records([Question("bench", "bench:1", EVAL_PROBLEM)], {"source": records})
    assert [(flag.record.id, flag.questions) for flag in flags] == [("restated", (("bench", "bench:1"),))]
    assert flags[0].overlap == 1.0


def test_generator_instructions_shared_across_a_source_do_not_match_a_question_that_quotes_them():
    generated = [
        TextRecord(f"generated-{index}", f"Puzzle {index}: arrange {index + 3} colored tiles.\n{GENERATOR_INSTRUCTIONS}")
        for index in range(8)
    ]
    questions = [
        Question("bench", "bench:instructions", f"Puzzle: {GENERATOR_INSTRUCTIONS}"),
        Question("bench", "bench:1", EVAL_PROBLEM),
    ]
    flags = flag_records(questions, {"generator": generated, "math": [TextRecord("restated", RESTATED)]})
    assert [(flag.source, flag.record.id) for flag in flags] == [("math", "restated")]


def test_shingle_marks_cover_every_record_of_every_shard_in_input_order(tmp_path):
    empty = {"suite": "test", "answer": "", "prompt": "", "passage": "", "choices_mode": "none", "reason": ""}
    _write(
        tmp_path / "items/items/bench.parquet",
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
    attributes = mark_shingles(
        normalized=NormalizedData(main_output_dir=str(tmp_path / "normalized"), dup_output_dir="", counters={}),
        items_dir=str(tmp_path / "items/items"),
        output_path=str(tmp_path / "marks"),
    )
    main = Path(attributes.main_output_dir)
    first = pq.read_table(main / "part-00000-of-00002.parquet")
    assert first.schema.equals(ATTRIBUTE_SCHEMA)
    assert first.to_pylist() == [
        {"id": "a0", "partition_id": 0, "contaminated": False, "max_score": 0.0, "matched_items": []},
        {"id": "a1", "partition_id": 0, "contaminated": True, "max_score": 1.0, "matched_items": ["bench:1"]},
    ]
    assert pq.read_table(main / "part-00001-of-00002.parquet").to_pylist() == [
        {"id": "b0", "partition_id": 1, "contaminated": False, "max_score": 0.0, "matched_items": []},
        {"id": "a1", "partition_id": 1, "contaminated": True, "max_score": 1.0, "matched_items": ["bench:1"]},
    ]
    flagged = Path(attributes.flagged_output_dir)
    assert sorted(path.name for path in flagged.glob("*.parquet")) == [
        "part-00000-of-00002.parquet",
        "part-00001-of-00002.parquet",
    ]
    [row] = pq.read_table(flagged / "part-00000-of-00002.parquet").to_pylist()
    assert (row["id"], row["text"], row["matched_evals"]) == ("a1", RESTATED, ["bench"])
    assert attributes.num_partitions == 2
    assert attributes.counters == {"decon/contaminated": 2, "decon/clean": 2}
