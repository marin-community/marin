# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""OlympiadBench OE_TO math publication keeps that subset and asks for and grades multi-part answers in one box."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
from taskcompendium.importers.evalchemy.scorers.olympiad import grade_olympiad
from taskcompendium.runtime.resources import resource_bytes
from taskcompendium.submission import conversation_messages

from experiments.evaluation.catalog import evaluation_benchmarks
from experiments.evaluation.publication_cases import published_cases


def _row(question_id: str, source: str, question: str, final_answer: str, *, multiple: bool) -> dict:
    return {
        "question_id": question_id,
        "subfield": "Number Theory",
        "context": None,
        "question": question,
        "images": [],
        "final_answer": [final_answer],
        "is_multiple_answer": multiple,
        "unit": None,
        "answer_type": "Numerical",
        "error": None,
        "source": source,
    }


def test_publication_selects_text_only_english_math_and_requires_every_part_of_a_multi_part_answer(
    tmp_path, monkeypatch
):
    rows = [
        _row("1", "OE_TO_physics_en_COMP", "How fast is it?", "$3$", multiple=False),
        _row("2", "OE_TO_maths_en_COMP", "Find all $n$ with $n^2 - 153 n + 5796 = 0$.", "$69$,$84$", multiple=True),
        _row("3", "OE_MM_maths_en_COMP", "In the figure <image_1>, find $x$.", "$5$", multiple=False),
        _row("4", "OE_TO_maths_en_COMP", "Compute $2 + 3$.", "$5$", multiple=False),
    ]
    [source] = evaluation_benchmarks()["olympiadbench-oe-to-math"].resolve()

    cases = published_cases(source, lambda file: pq.write_table(pa.Table.from_pylist(rows), file), tmp_path, monkeypatch)

    multi, single = sorted(cases, key=lambda case: "Compute" in case.task.context.events[0].content)
    assert conversation_messages(multi.task.context.events) == [
        {
            "role": "user",
            "content": (
                "Problem: Find all $n$ with $n^2 - 153 n + 5796 = 0$.\n\n"
                "The problem has multiple answers. Please end your solution with "
                '"So the final answer is \\boxed{multiple answers connected with commas}."'
                "\nMark your solution with \\boxed\nAnswer:"
            ),
        }
    ]
    assert conversation_messages(single.task.context.events) == [
        {"role": "user", "content": "Problem: Compute $2 + 3$.\nMark your solution with \\boxed\nAnswer:"}
    ]
    assert multi.item.operation.response_selection == "final_only"
    config = json.loads(resource_bytes(next(r for r in multi.task.resources.verifier if r.path == "config.json")))
    assert config == {"expected": ["69,84"], "judged": True}
    expected = tuple(config["expected"])
    assert grade_olympiad(expected, "So the final answer is \\boxed{84, 69}.").reward == 1
    assert grade_olympiad(expected, "\\boxed{69}").reward == 0
