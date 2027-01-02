# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from levanter.store.cache import SerialCacheWriter, consolidate_shard_cache_ledgers
from levanter.testing.tokenizer import stage_gpt2_tokenizer
from levanter.tokenizers import load_tokenizer
from marin.datakit.decon import DeconAttributes, DeconKeys
from marin.datakit.decon_tables import parquet_files, read_table, write_table

from experiments.data_belay import contamination
from experiments.data_belay.contamination import (
    Item,
    catalog_items,
    marked_items,
    report_marks,
    scored_items,
    write_documents,
)
from experiments.datakit.decontam.items import ItemTable
from experiments.datasets.uncheatable import UNCHEATABLE_SUBSETS

LEVANTER_TESTS = Path(__file__).resolve().parents[2] / "lib" / "levanter" / "tests"

SCORED_ROWS = {
    "math500": {
        0: {"unique_id": "algebra/1", "problem": r"Find $\cos x$.", "level": 5},
        1: {"unique_id": "algebra/2", "problem": "What is $1 + 1$?", "level": 1},
    },
    "mmlu_pro": {
        0: {"question_id": 7, "question": "Which gas?", "options": ["Oxygen", "Carbon\ndioxide"]},
        1: {"question_id": 8, "question": "Which gas?", "options": ["Helium", "Nitrogen"]},
    },
    "trivia_qa": {1: {"question": "Who wrote Emma?"}, 3: {"question": "Who wrote Emma?"}},
}


def items() -> list[Item]:
    """Scored rows and unscored alternatives in the catalog formats."""
    return [
        *(Item(f"{name}-0", name, "") for name in ("piqa", "gsm8k", "humaneval")),
        *(Item(f"uncheatable-{name}-0", f"uncheatable-{name}", "") for name in UNCHEATABLE_SUBSETS),
        *(Item(f"triviaqa-validation-{i}", "triviaqa", "Question: Who wrote Emma??\nAnswer:") for i in (3, 0, 1)),
        Item("truth1", "truthfulqa_mc1", ""),
        Item("truth2", "truthfulqa_mc2", ""),
        Item("truth_gen", "truthfulqa_gen", ""),
        Item("wino", "winogrande", ""),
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
    assert groups["knowledge"].uncovered == ()
    assert groups["commonsense"].uncovered == ()
    assert groups["paloma"].covered == ()


def test_v7_counts_only_sampled_trivia_rows_and_the_scored_truthfulqa_format():
    scored = scored_items(items(), SCORED_ROWS)
    matched = [
        ["triviaqa-validation-0"],
        ["triviaqa-validation-1", "triviaqa-validation-3"],
        ["truth1", "wino"],
        ["truth2", "truth_gen"],
    ]
    report = report_marks(matched, scored, documents=len(matched), marks_dir="marks")
    groups = {group.group: group for group in report.groups}
    assert report.marked_documents == 4
    assert groups["knowledge"].marked_documents == 2
    assert groups["commonsense"].marked_documents == 1
    assert {key for key, name in scored.items() if name == "trivia_qa"} == {
        "triviaqa-validation-1",
        "triviaqa-validation-3",
    }


def test_triviaqa_rejects_a_different_prompt_at_a_sampled_index():
    rows = {**SCORED_ROWS, "trivia_qa": {1: {"question": "Who wrote Hamlet?"}}}
    with pytest.raises(ValueError, match="triviaqa-validation-1"):
        scored_items(items(), rows)


@pytest.mark.parametrize("missing", ["piqa", "truthfulqa_mc1", "winogrande"])
def test_an_item_table_without_a_mapped_eval_fails_instead_of_reading_clean(missing):
    with pytest.raises(ValueError, match=missing):
        scored_items([item for item in items() if item.eval != missing], SCORED_ROWS)


@pytest.mark.parametrize("missing", ["h1", "m1", "hard", "lb7", "bio7", "triviaqa-validation-1"])
def test_another_format_or_the_same_question_with_other_options_cannot_replace_a_row(missing):
    with pytest.raises(ValueError):
        scored_items([item for item in items() if item.id != missing], SCORED_ROWS)


def test_ambiguous_catalog_prompt_cannot_mark_an_unscored_item():
    other = Item("other", "leaderboard_mmlu_pro", "Which gas? A. Oxygen B. Carbon dioxide Answer:")
    with pytest.raises(ValueError, match="leaderboard_mmlu_pro"):
        scored_items([*items(), other], SCORED_ROWS)


def test_catalog_rejects_an_incomplete_file_even_when_the_eval_is_present(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"piqa": {"expected_records": 2}, "mmlu_pro_law": {"expected_records": 1}}))
    table = ItemTable(items_dir=str(tmp_path), report_path=str(report), counters={"evals": 2, "items": 3})
    keys = DeconKeys(items_dir=str(tmp_path), keys_path="keys", locators_path="locators", width=10, counters={})
    piqa = pa.table({"id": ["p0", "p1"], "eval": ["piqa", "piqa"], "question": ["A?", "B?"]})
    path = str(tmp_path / "piqa.parquet")
    write_table(piqa, path)
    with pytest.raises(FileNotFoundError):
        list(catalog_items(table, keys))

    law = pa.table({"id": ["l0"], "eval": ["mmlu_pro_law"], "question": ["C?"]})
    write_table(law, str(tmp_path / "mmlu_pro_law.parquet"))
    assert {item.id for item in catalog_items(table, keys)} == {"p0", "p1", "l0"}
    write_table(piqa.slice(0, 1), path)
    with pytest.raises(ValueError, match=r"piqa\.parquet"):
        list(catalog_items(table, keys))


def test_the_scanned_documents_are_the_cache_documents_in_cache_order(tmp_path, monkeypatch):
    monkeypatch.setattr(contamination, "DOCUMENTS_PER_SHARD", 3)
    monkeypatch.setattr(contamination, "CACHE_READ_ROWS", 2)
    tokenizer = str(stage_gpt2_tokenizer(LEVANTER_TESTS, tmp_path))
    encoder = load_tokenizer(tokenizer)
    texts = ["Question: what is 2 + 2?\nAnswer: 4", "  indented code\n\tx = 1\n", "caf\u00e9 \u2014 na\u00efve", "Last."]
    exemplar = {"input_ids": np.zeros((0,), dtype=np.int32)}
    cache = tmp_path / "cache"
    shards = [str(cache / "a"), str(cache / "b")]
    for shard, records in zip(shards, [texts[:1], texts[1:]], strict=True):
        with SerialCacheWriter(shard, exemplar) as writer:
            writer.write_batch([{"input_ids": np.array(encoder.encode(text), dtype=np.int32)} for text in records])
    consolidate_shard_cache_ledgers(shards, str(cache), exemplar)

    written = write_documents(str(cache), tokenizer, str(tmp_path / "documents"))

    partitions = [read_table(path) for path in parquet_files(written.main_output_dir)]
    assert [len(part) for part in partitions] == [3, 1]
    rows = [row for part in partitions for row in part.to_pylist()]
    assert rows == [{"id": str(index), "text": text} for index, text in enumerate(texts)]
    assert written.counters == {"documents": 4}


def test_marks_missing_a_shard_fail_instead_of_reading_clean(tmp_path):
    root = tmp_path / "marks"
    main = root / "outputs" / "main"
    main.mkdir(parents=True)
    for shard, matched in enumerate([[[]], [["piqa-0"]]]):
        write_table(pa.table({"matched_items": matched}), str(main / f"part-{shard:05d}.parquet"))
    attributes = DeconAttributes(
        main_output_dir=str(main), flagged_output_dir=str(tmp_path / "flagged"), num_partitions=2, counters={}
    )
    assert list(marked_items(attributes, documents=2, marks_root=str(root))) == [[], ["piqa-0"]]
    with pytest.raises(ValueError):
        list(marked_items(attributes, documents=3, marks_root=str(root)))

    (main / "part-00001.parquet").unlink()
    # The remaining file has the expected row count. The missing partition must still fail.
    with pytest.raises(ValueError) as failure:
        list(marked_items(attributes, documents=1, marks_root=str(root)))
    assert str(root) in str(failure.value) and str(main) not in str(failure.value)

    write_table(pa.table({"matched_items": [[]]}), str(main / "stale.parquet"))
    with pytest.raises(ValueError):
        list(marked_items(attributes, documents=2, marks_root=str(root)))
