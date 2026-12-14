# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.licenses import LicenseVerdict
from marin.processing.tokenize.cache_stats import TokenizedCacheStats

from experiments.data_belay.intake import IntakeReport, RungNeed, SampleStats
from experiments.data_belay.prepare import MANIFEST_NAME, CacheManifest, CachePlan, PreparedCache, drop_records


def write_manifest(root, share: float = 0.2) -> None:
    report = IntakeReport(
        repo="HuggingFaceTB/finemath",
        revision="e92b25a61673",
        config="finemath-4plus",
        split="train",
        text_field="text",
        licenses=("odc-by",),
        license_from_card=True,
        license_verdict=LicenseVerdict.ALLOWED,
        gated=False,
        num_rows=100,
        sample=SampleStats(rows=10, text_bytes=1000, tokens=300),
        estimated_tokens=3000,
        share=share,
        needs=(RungNeed("d512", rung_tokens=10_000, new_tokens=2000, epochs=0.67),),
    )
    plan = CachePlan(str(root), ("a.parquet",), max_rows=50, estimated_tokens=2500, need_tokens=2000)
    root.mkdir()
    (root / MANIFEST_NAME).write_text(CacheManifest(report, plan, TokenizedCacheStats(50, 2600), 0.77).to_json())


def test_train_reads_the_share_and_label_that_prepare_wrote(tmp_path):
    root = tmp_path / "finemath-4plus-train-4ab2d8f8d6"
    write_manifest(root, share=0.2)
    cache = PreparedCache.read(str(root))
    assert cache.share == 0.2
    assert cache.train_cache == f"{root}/train"
    assert cache.candidate.startswith("finemath-4plus-p20-")


def test_two_caches_of_one_dataset_and_share_get_different_run_names(tmp_path):
    # A resampled cache must not train under, or be reported as, the first cache's runs.
    first, second = tmp_path / "sample-a", tmp_path / "sample-b"
    write_manifest(first)
    write_manifest(second)
    assert PreparedCache.read(str(first)).candidate != PreparedCache.read(str(second)).candidate


def test_train_refuses_a_rung_that_repeats_the_cache_past_the_epoch_cap(tmp_path):
    root = tmp_path / "small"
    write_manifest(root, share=0.2)
    cache = PreparedCache.read(str(root))
    # 2,600 cache tokens at a 20% share: 52,000 rung tokens read it exactly 4 times.
    cache.check_rung("d768", 52_000)
    with pytest.raises(ValueError, match="past 4"):
        cache.check_rung("d1024", 60_000)


def test_a_rung_reads_the_cache_and_sees_at_most_the_cache_of_the_dataset(tmp_path):
    root = tmp_path / "small"
    write_manifest(root, share=0.2)
    cache = PreparedCache.read(str(root))
    # 2,600 cache tokens of a dataset of about 3,000.
    below = cache.reading(0.2, 6_500)
    assert (below.tokens, below.epochs, below.dataset_seen) == (1300, pytest.approx(0.5), pytest.approx(1300 / 3000))
    past = cache.reading(0.2, 26_000)
    assert (past.tokens, past.epochs, past.dataset_seen) == (5200, pytest.approx(2.0), pytest.approx(2600 / 3000))


def test_a_removal_list_drops_its_records_and_gives_the_cache_its_own_path(tmp_path):
    kept_file, dirty_file = str(tmp_path / "a.parquet"), str(tmp_path / "b.parquet")
    pq.write_table(pa.table({"id": ["a0", "a1"], "text": ["x", "y"]}), kept_file)
    pq.write_table(pa.table({"id": ["b0", "b1", "b2"], "text": ["p", "q", "r"]}), dirty_file, row_group_size=2)
    removals = str(tmp_path / "removed.parquet")
    pq.write_table(pa.table({"path": [dirty_file, "elsewhere.parquet"], "record": ["b1", "a0"]}), removals)
    plan = CachePlan(str(tmp_path / "cache"), (kept_file, dirty_file), max_rows=10, estimated_tokens=5, need_tokens=5)

    decon_plan, dropped = drop_records(plan, removals)

    assert decon_plan.cache_path != plan.cache_path
    assert decon_plan.files[0] == kept_file
    assert pq.read_table(decon_plan.files[1]).column("id").to_pylist() == ["b0", "b2"]
    assert pq.ParquetFile(decon_plan.files[1]).num_row_groups == 2
    assert (dropped.records, dropped.files) == (1, 1)
