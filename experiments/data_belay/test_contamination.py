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
    ITEM_EVALS,
    Item,
    marked_items,
    report_marks,
    scored_items,
    write_documents,
)

LEVANTER_TESTS = Path(__file__).resolve().parents[2] / "lib" / "levanter" / "tests"

MATH500_ROWS = [{"problem": "What is $1 + 1$?"}]
MMLU_PRO_ROWS = [{"question": "Which gas do plants absorb?", "options": ["Oxygen", "Carbon dioxide"]}]


def items() -> list[Item]:
    """One item for every eval family that ITEM_EVALS names, the scored MATH-500 and MMLU-Pro records as lm-eval
    renders them, and an eval outside the verdict."""
    return [
        *(
            Item(f"{family}-0", family, f"{family} record", ())
            for families in ITEM_EVALS.values()
            for family in families
        ),
        Item("hendrycks_math_algebra-test-1", "hendrycks_math_algebra", "Problem: What is $1 + 1$?\nAnswer:", ()),
        Item(
            "leaderboard_mmlu_pro-test-7",
            "leaderboard_mmlu_pro",
            "Which gas do plants absorb?\nA. Oxygen\nB. Carbon dioxide\nAnswer:",
            (),
        ),
        Item("mmlu_pro_biology-test-3", "mmlu_pro_biology", "Which gas do plants absorb?", ("oxygen", "carbondioxide")),
        Item("bbq-test-0", "bbq", "bbq record", ()),
    ]


def test_groups_count_only_the_items_data_belay_scores():
    scored = scored_items(items(), {"math500": MATH500_ROWS, "mmlu_pro": MMLU_PRO_ROWS})
    matched = [
        [],
        # A MATH problem outside MATH-500 and an MMLU-Pro question outside the sample.
        ["hendrycks_math-0", "mmlu_pro-0"],
        # The scored MMLU-Pro question in both lm-eval renderings, and an Uncheatable record.
        ["mmlu_pro_biology-test-3", "leaderboard_mmlu_pro-test-7", "uncheatable-bbc_news-0"],
        ["hendrycks_math_algebra-test-1", "piqa-0"],
        # An eval that no verdict group reads.
        ["bbq-test-0"],
    ]
    report = report_marks(matched, scored, documents=5, marks_dir="marks")
    groups = {group.group: group for group in report.groups}

    assert report.marked_documents == 4
    assert {name: group.marked_documents for name, group in groups.items()} == {
        "paloma": None,
        "uncheatable": 1,
        "knowledge": 1,
        "commonsense": 1,
        "math": 1,
        "code": 0,
    }
    assert groups["knowledge"].marked_fraction == pytest.approx(0.2)
    assert groups["knowledge"].uncovered == ("trivia_qa", "truthful_qa")
    assert groups["paloma"].covered == ()


def test_an_item_table_without_a_mapped_eval_fails_instead_of_reading_clean():
    without_piqa = [item for item in items() if not item.eval.startswith("piqa")]
    with pytest.raises(ValueError, match="piqa"):
        scored_items(without_piqa, {"math500": MATH500_ROWS, "mmlu_pro": MMLU_PRO_ROWS})


def test_a_scored_row_that_matches_no_item_fails():
    rows = [*MATH500_ROWS, {"problem": "A problem the item table lacks."}]
    with pytest.raises(ValueError, match="1 scored math500 questions match no item"):
        scored_items(items(), {"math500": rows, "mmlu_pro": MMLU_PRO_ROWS})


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
    with pytest.raises(ValueError, match="marks 2 rows for 3 documents"):
        marked_items(attributes, documents=3)

    (main / "part-00001.parquet").unlink()
    with pytest.raises(ValueError, match="1 mark files for 2 partitions"):
        marked_items(attributes, documents=2)
