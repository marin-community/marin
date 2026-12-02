# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from levanter.store.cache import write_levanter_cache
from levanter.tokenizers import MarinTokenizer
from marin.datakit.decon import NGramConfig, bloom_paths, build_eval_bloom
from marin.execution.artifact import write_artifact

from experiments.data_belay.contamination import (
    MATCHING,
    GroupBloom,
    ScanManifest,
    scan_documents,
    scan_prepared_cache,
)

PROMPT = "In which country was the ancient city of Ephesus located before the modern era?"


def build_bloom(root, ngram: NGramConfig) -> GroupBloom:
    root.mkdir(parents=True, exist_ok=True)
    evals = root / "evals.parquet"
    pq.write_table(pa.Table.from_pylist([{"id": "trivia_qa:0", "text": PROMPT}]), evals)
    with set_current_client(LocalClient()):
        bloom = build_eval_bloom(eval_data_sources=str(evals), output_path=str(root / "bloom"), ngram=ngram)
    write_artifact(bloom, str(root / "bloom"))
    return GroupBloom(bloom_dir=str(root / "bloom"), eval_sets=frozenset({"trivia_qa"}))


@pytest.fixture
def group_bloom(tmp_path):
    return build_bloom(tmp_path, MATCHING)


def test_scan_reports_partial_group_coverage_and_prepared_document_fraction(group_bloom):
    manifest = ScanManifest(groups={"knowledge": group_bloom})
    docs = ["A fresh unrelated question.", PROMPT, PROMPT + "\n\n" + PROMPT]
    report = scan_documents(iter(docs), 3, manifest)
    groups = {result.group: result for result in report.groups}
    assert report.scanned_documents == 3
    assert groups["knowledge"].flagged_documents == 2
    assert groups["knowledge"].fraction_flagged == pytest.approx(2 / 3)
    assert groups["knowledge"].covered == ("trivia_qa",)
    assert groups["knowledge"].uncovered == ("mmlu_pro", "truthful_qa")
    assert groups["paloma"].fraction_flagged is None
    assert "ptb" in groups["paloma"].uncovered


def test_drop_sets_remove_common_ngrams_from_matches(tmp_path, group_bloom):
    drop_dir = tmp_path / "drop"
    drop_dir.mkdir()
    index = pq.read_table(bloom_paths(group_bloom.bloom_dir)[1], columns=["hash"])
    pq.write_table(index, drop_dir / "drop.parquet")
    manifest = ScanManifest(groups={"knowledge": group_bloom}, drop_set_dirs=(str(drop_dir),))
    report = scan_documents(iter([PROMPT]), 1, manifest)
    assert report.drop_set_dirs == (str(drop_dir),)
    assert next(g for g in report.groups if g.group == "knowledge").flagged_documents == 0


def test_unconfigured_groups_report_uncovered_without_opening_cache():
    report = scan_prepared_cache("missing", cast(MarinTokenizer, object()), 10, None)
    assert report.prepared_documents == 10
    assert report.scanned_documents == 0
    assert all(group.uncovered and group.flagged_documents is None for group in report.groups)


def test_reject_bloom_built_with_other_features_and_wrong_group(tmp_path, group_bloom):
    short = build_bloom(tmp_path / "short", NGramConfig(ngram_length=8, min_matched_features=2))
    with pytest.raises(ValueError, match="was built with"):
        scan_documents([], 0, ScanManifest(groups={"knowledge": short}))
    with pytest.raises(ValueError, match="Invalid Bloom coverage"):
        scan_documents([], 0, ScanManifest(groups={"code": group_bloom}))


class ExampleTokenizer:
    bos_token_id = 1
    eos_token_id = 2

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return " ".join({3: PROMPT, 4: "Completely unrelated.", 1: "<bos>", 2: "<eos>"}[i] for i in ids)


def test_scan_reads_actual_cache_boundaries_and_checks_document_count(tmp_path, group_bloom):
    cache = tmp_path / "candidate" / "train"
    records = ({"input_ids": np.array([1, value, 2], dtype=np.int32)} for value in (3, 4, 3))
    write_levanter_cache(records, str(cache), metadata={})
    manifest = ScanManifest(groups={"knowledge": group_bloom})
    tokenizer = cast(MarinTokenizer, ExampleTokenizer())
    report = scan_prepared_cache(str(cache), tokenizer, 3, manifest)
    assert next(g for g in report.groups if g.group == "knowledge").flagged_documents == 2
    with pytest.raises(ValueError, match="Expected 4 prepared documents, scanned 3"):
        scan_prepared_cache(str(cache), tokenizer, 4, manifest)
