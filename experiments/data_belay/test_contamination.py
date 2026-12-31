# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from levanter.store.cache import SerialCacheWriter
from levanter.testing.tokenizer import stage_gpt2_tokenizer
from levanter.tokenizers import load_tokenizer
from marin.datakit.decon import DeconAttributes
from marin.datakit.decon_tables import parquet_files, read_table, write_table

from experiments.data_belay import contamination
from experiments.data_belay.contamination import (
    Item,
    marked_items,
    report_marks,
    scored_items,
    write_documents,
)
from experiments.datasets.uncheatable import UNCHEATABLE_SUBSETS

LEVANTER_TESTS = Path(__file__).resolve().parents[2] / "lib" / "levanter" / "tests"

SCORED_ROWS = {
    "math500": [
        {"unique_id": "algebra/1", "problem": r"Find $\cos x$.", "level": 5},
        {"unique_id": "algebra/2", "problem": "What is $1 + 1$?", "level": 1},
    ],
    "mmlu_pro": [
        {"question_id": 7, "question": "Which gas?", "options": ["Oxygen", "Carbon\ndioxide"]},
        {"question_id": 8, "question": "Which gas?", "options": ["Helium", "Nitrogen"]},
    ],
}


def items() -> list[Item]:
    """The same scored rows in each lm-eval format, with two unscored rows."""
    return [
        *(Item(f"{name}-0", name, "") for name in ("piqa", "gsm8k", "humaneval")),
        *(Item(f"uncheatable-{name}-0", f"uncheatable-{name}", "") for name in UNCHEATABLE_SUBSETS),
        Item("h1", "hendrycks_math_algebra", "Problem: Find $\\cos x$.\nAnswer:"),
        Item("h2", "hendrycks_math_algebra", "Problem: What is $1 + 1$?\nAnswer:"),
        Item("outside", "hendrycks_math_algebra", "Problem: Find $\\tan x$.\nAnswer:"),
        Item("m1", "minerva_math_algebra", "Problem:\nFind $\\cos x$.\n\nSolution:"),
        Item("m2", "minerva_math_algebra", "Problem:\nWhat is $1 + 1$?\n\nSolution:"),
        Item("hard", "leaderboard_math_algebra_hard", "Problem:\nFind $\\cos x$.\n\nSolution:"),
        Item("lb7", "leaderboard_mmlu_pro", "Which gas?\nA. Oxygen\nB. Carbon dioxide\nAnswer:"),
        Item("lb8", "leaderboard_mmlu_pro", "Which gas?\nA. Helium\nB. Nitrogen\nAnswer:"),
        Item("lb9", "leaderboard_mmlu_pro", "Which gas?\nA. Helium\nB. Oxygen\nAnswer:"),
        Item(
            "bio7",
            "mmlu_pro_biology",
            "Question:\nWhich gas?\nOptions:\nA. Oxygen\nB. Carbon\ndioxide\nAnswer: Let's think step by step.",
        ),
        Item(
            "bio8",
            "mmlu_pro_biology",
            "Question:\nWhich gas?\nOptions:\nA. Helium\nB. Nitrogen\nAnswer: Let's think step by step.",
        ),
    ]


def test_groups_count_only_the_items_data_belay_scores():
    scored = scored_items(items(), SCORED_ROWS)
    assert {key for key, name in scored.items() if name == "math500"} == {"h1", "h2", "m1", "m2", "hard"}
    assert {key for key, name in scored.items() if name == "mmlu_pro"} == {"bio7", "bio8", "lb7", "lb8"}
    matched = [
        [],
        ["outside", "lb9"],
        ["bio7"],
        ["lb8"],
        ["bio8", "lb8", "uncheatable-bbc_news-0"],
        ["h1", "piqa-0"],
        ["m2"],
        ["hard"],
        ["bbq-test-0"],
    ]
    report = report_marks(matched, scored, documents=len(matched), marks_dir="marks")
    groups = {group.group: group for group in report.groups}

    assert report.marked_documents == 8
    assert {name: group.marked_documents for name, group in groups.items()} == {
        "paloma": None,
        "uncheatable": 1,
        "knowledge": 3,
        "commonsense": 1,
        "math": 3,
        "code": 0,
    }
    assert groups["knowledge"].marked_fraction == pytest.approx(1 / 3)
    assert groups["knowledge"].uncovered == ("trivia_qa", "truthful_qa")
    assert groups["paloma"].covered == ()


def test_an_item_table_without_a_mapped_eval_fails_instead_of_reading_clean():
    without_piqa = [item for item in items() if item.eval != "piqa"]
    with pytest.raises(ValueError, match="piqa"):
        scored_items(without_piqa, SCORED_ROWS)


@pytest.mark.parametrize("missing", ["h1", "m1", "hard", "lb7", "bio7"])
def test_another_format_or_the_same_question_with_other_options_cannot_replace_a_row(missing):
    with pytest.raises(ValueError):
        scored_items([item for item in items() if item.id != missing], SCORED_ROWS)


def test_ambiguous_catalog_prompt_cannot_mark_an_unscored_item():
    other = Item("other", "leaderboard_mmlu_pro", "Which gas? A. Oxygen B. Carbon dioxide Answer:")
    with pytest.raises(ValueError, match="leaderboard_mmlu_pro"):
        scored_items([*items(), other], SCORED_ROWS)


def test_the_scanned_documents_are_the_cache_documents_in_cache_order(tmp_path, monkeypatch):
    monkeypatch.setattr(contamination, "DOCUMENTS_PER_SHARD", 2)
    tokenizer = str(stage_gpt2_tokenizer(LEVANTER_TESTS, tmp_path))
    encoder = load_tokenizer(tokenizer)
    texts = ["Question: what is 2 + 2?\nAnswer: 4", "  indented code\n\tx = 1\n", "caf\u00e9 \u2014 na\u00efve"]
    exemplar = {"input_ids": np.zeros((0,), dtype=np.int32)}
    with SerialCacheWriter(str(tmp_path / "cache"), exemplar) as writer:
        writer.write_batch([{"input_ids": np.array(encoder.encode(text), dtype=np.int32)} for text in texts])

    written = write_documents(str(tmp_path / "cache"), tokenizer, str(tmp_path / "documents"))

    rows = [row for path in parquet_files(written.main_output_dir) for row in read_table(path).to_pylist()]
    assert rows == [{"id": str(index), "text": text} for index, text in enumerate(texts)]
    assert written.counters == {"documents": 3}


def test_marks_missing_a_shard_fail_instead_of_reading_clean(tmp_path):
    main = tmp_path / "marks"
    main.mkdir()
    for shard, matched in enumerate([[[]], [["piqa-0"]]]):
        write_table(pa.table({"matched_items": matched}), str(main / f"part-{shard:05d}.parquet"))
    attributes = DeconAttributes(
        main_output_dir=str(main), flagged_output_dir=str(tmp_path / "flagged"), num_partitions=2, counters={}
    )
    assert marked_items(attributes, documents=2) == [[], ["piqa-0"]]
    with pytest.raises(ValueError):
        marked_items(attributes, documents=3)

    (main / "part-00001.parquet").unlink()
    # The remaining file has the expected row count. The missing partition must still fail.
    with pytest.raises(ValueError):
        marked_items(attributes, documents=1)
