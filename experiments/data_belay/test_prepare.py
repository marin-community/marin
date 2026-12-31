# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from finestore.rl.licenses import LicenseVerdict
from marin.processing.tokenize.cache_stats import TokenizedCacheStats

from experiments.data_belay.contamination import ContaminationReport
from experiments.data_belay.intake import IntakeReport, RungNeed, SampleStats
from experiments.data_belay.prepare import MANIFEST_NAME, CacheManifest, CachePlan, PreparedCache, build_cache
from experiments.datakit.decontam.config import CPU_SCORE_WORKERS
from experiments.datakit.decontam.items import prepared_items_step


def intake(share: float) -> IntakeReport:
    return IntakeReport(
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


def write_manifest(root, share: float = 0.2) -> None:
    report = intake(share)
    plan = CachePlan(str(root), ("a.parquet",), max_rows=50, estimated_tokens=2500, need_tokens=2000)
    root.mkdir()
    contamination = ContaminationReport(documents=50, marked_documents=0, cutoff=0.6, marks_dir="decon", groups=())
    manifest = CacheManifest(report, plan, TokenizedCacheStats(50, 2600), 0.77, contamination)
    (root / MANIFEST_NAME).write_text(manifest.to_json())


def test_prepare_stops_before_reading_training_data_when_the_catalog_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))
    plan = CachePlan(str(tmp_path / "new"), ("missing.parquet",), max_rows=50, estimated_tokens=2500, need_tokens=2000)
    with pytest.raises(RuntimeError) as failure:
        build_cache(intake(0.2), plan, "unused", allow_test_in_train=False, score_workers=CPU_SCORE_WORKERS)
    assert prepared_items_step().output_path in str(failure.value)
    assert not (tmp_path / "new").exists()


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
