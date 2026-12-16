# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pytest
from levanter.store.cache import SerialCacheWriter
from levanter.testing.tokenizer import stage_gpt2_tokenizer
from levanter.tokenizers import load_tokenizer
from marin.datakit.decon_tables import parquet_files, read_table

from experiments.data_belay import contamination
from experiments.data_belay.contamination import ITEM_EVALS, report_marks, write_documents

LEVANTER_TESTS = Path(__file__).resolve().parents[2] / "lib" / "levanter" / "tests"

# One item for every eval family that ITEM_EVALS names, plus an eval outside the verdict.
ITEM_EVALS_TABLE = {
    **{f"{family}-0": family for families in ITEM_EVALS.values() for family in families},
    "mmlu_pro_biology-test-3": "mmlu_pro_biology",
    "bbq-test-0": "bbq",
}


def test_marks_count_once_per_group_and_name_the_sets_the_item_table_lacks():
    matched = [
        [],
        # Two knowledge items (an lm-eval leaf and its group's leaderboard copy) and an Uncheatable item.
        ["mmlu_pro_biology-test-3", "leaderboard_mmlu_pro-0", "uncheatable-bbc_news-0"],
        ["hendrycks_math-0"],
        # An eval that no verdict group reads.
        ["bbq-test-0"],
    ]
    report = report_marks(matched, ITEM_EVALS_TABLE, documents=4, marks_dir="marks")
    groups = {group.group: group for group in report.groups}

    assert report.marked_documents == 3
    assert {name: group.marked_documents for name, group in groups.items()} == {
        "paloma": None,
        "uncheatable": 1,
        "knowledge": 1,
        "commonsense": 0,
        "math": 1,
        "code": 0,
    }
    assert groups["knowledge"].marked_fraction == pytest.approx(0.25)
    assert groups["knowledge"].uncovered == ("trivia_qa", "truthful_qa")
    assert groups["paloma"].covered == ()
    assert groups["uncheatable"].uncovered == ()


def test_an_item_table_without_a_mapped_eval_fails_instead_of_reading_clean():
    table = {item: name for item, name in ITEM_EVALS_TABLE.items() if not name.startswith("piqa")}
    with pytest.raises(ValueError, match="piqa"):
        report_marks([], table, documents=0, marks_dir="marks")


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
