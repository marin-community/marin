# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

import haliax as hax

from levanter.data.text.datasets import DatasetComponent, LengthBandDatasetComponent, LmDataConfig
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.data.text.length_bucket import (
    BucketLengthStats,
    DocumentLengthSegment,
    DocumentLengthSegmentIndex,
    DocumentLengthSegmentTokenSeqDataset,
    DocumentLengthStats,
    LengthBucket,
    LengthBucketIndex,
    LengthBucketTokenSeqDataset,
    document_length_stats,
)
from levanter.store.cache import TreeCache, consolidate_shard_cache_ledgers, write_levanter_cache


@dataclass(frozen=True)
class SourceCache:
    cache: TreeCache[dict]
    docs: list[np.ndarray]
    path: Path


@pytest.fixture(params=["consolidated", "sharded"])
def source_cache(tmp_path, request):
    lengths = [4, 9, 5, 20, 0, 4, 11, 5]
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    docs = [np.arange(start, stop, dtype=np.int32) for start, stop in zip(offsets[:-1], offsets[1:], strict=True)]
    path = tmp_path / "cache"
    exemplar = {"input_ids": np.empty(0, dtype=np.int32)}
    if request.param == "consolidated":
        write_levanter_cache([{"input_ids": doc} for doc in docs], str(path), metadata={})
    else:
        shard_paths = []
        for shard, shard_docs in enumerate((docs[:4], docs[4:])):
            shard_path = str(path / f"shard-{shard}")
            write_levanter_cache([{"input_ids": doc} for doc in shard_docs], shard_path, metadata={})
            shard_paths.append(shard_path)
        consolidate_shard_cache_ledgers(shard_paths, str(path), exemplar)
    return SourceCache(TreeCache.load(str(path), exemplar), docs, path)


@pytest.mark.asyncio
async def test_virtual_reads_match_document_filtering_without_cache_writes(source_cache):
    cache, docs, path = source_cache.cache, source_cache.docs, source_cache.path
    before = {file.relative_to(path): file.read_bytes() for file in path.rglob("*") if file.is_file()}
    stats = await document_length_stats(cache, thresholds=(5, 9, 20), chunk_rows=3)
    assert stats.tokens_above == {5: 40, 9: 31, 20: 0}
    index = LengthBucketIndex(cache, 5, statistics=stats, chunk_rows=3)
    for bucket, seq_len, indices in (
        (LengthBucket.SHORT, 6, [2, 0, 2, 1]),
        (LengthBucket.LONG, 10, [3, 0, 2, 1]),
    ):
        expected = np.concatenate([doc for doc in docs if (len(doc) > 5) == (bucket == LengthBucket.LONG)])
        dataset = LengthBucketTokenSeqDataset(index, seq_len, bucket=bucket)
        assert await dataset.async_len() == len(expected) // seq_len
        rows = await dataset.get_batch(indices)
        for row, sequence in zip(rows, indices, strict=True):
            np.testing.assert_array_equal(row["input_ids"], expected[sequence * seq_len : (sequence + 1) * seq_len])
    after = {file.relative_to(path): file.read_bytes() for file in path.rglob("*") if file.is_file()}
    assert after == before


@pytest.mark.asyncio
async def test_disjoint_length_bands_read_only_their_own_documents(source_cache):
    cache, docs = source_cache.cache, source_cache.docs
    stats = await document_length_stats(cache, thresholds=(2, 5, 10), chunk_rows=3)
    segments = (
        DocumentLengthSegment(2, 5),
        DocumentLengthSegment(5, 10),
        DocumentLengthSegment(10, None),
    )
    index = DocumentLengthSegmentIndex(cache, segments, statistics=stats, chunk_rows=3)
    for position, segment in enumerate(segments):
        expected_documents = [
            doc for doc in docs if len(doc) > segment.lower and (segment.upper is None or len(doc) <= segment.upper)
        ]
        assert index.token_count(position) == sum(len(doc) for doc in expected_documents)
        expected = np.concatenate(expected_documents) if expected_documents else np.empty(0, dtype=np.int32)
        dataset = DocumentLengthSegmentTokenSeqDataset(index, 4, segment=position)
        assert await dataset.async_len() == len(expected) // 4
        rows = await dataset.get_batch([0])
        np.testing.assert_array_equal(rows[0]["input_ids"], expected[:4])
    # Documents at or below the first lower bound belong to no band.
    assert sum(index.token_count(position) for position in range(len(segments))) == sum(
        len(doc) for doc in docs if len(doc) > 2
    )


def test_overlapping_length_bands_are_rejected(source_cache):
    stats = DocumentLengthStats(
        num_documents=len(source_cache.docs),
        total_tokens=sum(len(doc) for doc in source_cache.docs),
        tokens_above={5: 31},
        chunk_total_tokens=[27, 31],
        chunk_tokens_above={5: [10, 21]},
    )
    with pytest.raises(ValueError, match="disjoint and ordered"):
        DocumentLengthSegmentIndex(
            source_cache.cache,
            (DocumentLengthSegment(5, 20), DocumentLengthSegment(9, None)),
            statistics=stats,
            chunk_rows=4,
        )


@pytest.mark.asyncio
async def test_stale_band_statistics_fail_on_read(source_cache):
    cache = source_cache.cache
    stats = await document_length_stats(cache, thresholds=(5, 10), chunk_rows=3)
    band = (DocumentLengthSegment(5, 10),)
    # Move band tokens between chunks while keeping every aggregate total intact, so construction
    # succeeds and only the document-offset check can catch it.
    stale = stats.model_copy(
        update={"chunk_tokens_above": {5: [6, 23, 11], 10: [1, 19, 11]}}
    )
    index = DocumentLengthSegmentIndex(cache, band, statistics=stale, chunk_rows=3)
    assert index.token_count(0) == 9
    dataset = DocumentLengthSegmentTokenSeqDataset(index, 4, segment=0)
    with pytest.raises(ValueError, match="disagree with document offsets"):
        await dataset.get_batch([0])


@pytest.mark.asyncio
async def test_stale_chunk_statistics_fail_on_read(source_cache):
    cache = source_cache.cache
    stats = await document_length_stats(cache, thresholds=(5,), chunk_rows=3)
    stale = stats.model_copy(update={"chunk_tokens_above": {5: [10, 19, 11]}})
    index = LengthBucketIndex(cache, 5, statistics=stale, chunk_rows=3)
    dataset = LengthBucketTokenSeqDataset(index, 6, bucket=LengthBucket.SHORT)

    with pytest.raises(ValueError, match="disagree with document offsets"):
        await dataset.get_batch([0])


@pytest.mark.asyncio
async def test_length_band_components_read_disjoint_streams(source_cache, tmp_path):
    cache, docs = source_cache.cache, source_cache.docs
    stats = await document_length_stats(cache, thresholds=(2, 5, 10), chunk_rows=3)
    stats_root = tmp_path / "stats"
    stats_root.mkdir()
    (stats_root / "length_stats.json").write_text(
        BucketLengthStats(chunk_rows=3, buckets={"source": stats}).model_dump_json()
    )
    bands = {"band32k": (2, 5), "band64k": (5, 10), "band128k": (10, None)}
    components = {
        name: LengthBandDatasetComponent(
            child=DatasetComponent(format=TextLmDatasetFormat(), flat_cache=True),
            lower_threshold=low,
            upper_threshold=high,
            stats_path=str(stats_root),
            stats_key="source",
        )
        for name, (low, high) in bands.items()
    }
    config = LmDataConfig(
        components=components,
        tokenizer="passthrough",
        vocab_size=64,
        auto_build_caches=False,
    )
    caches = {name: cache for name in components}
    Pos = hax.Axis("position", 4)
    datasets = config.build_token_datasets(caches, Pos, split="train")
    for name, (low, high) in bands.items():
        expected = np.concatenate(
            [doc for doc in docs if len(doc) > low and (high is None or len(doc) <= high)]
        )
        sequence = datasets[name].as_sync_dataset()[0]
        assert len(datasets[name].as_sync_dataset()) == len(expected) // 4
        np.testing.assert_array_equal(sequence.tokens, expected[:4])


@pytest.mark.asyncio
async def test_length_band_shorter_than_a_sequence_fails_at_build(source_cache, tmp_path):
    cache = source_cache.cache
    stats = await document_length_stats(cache, thresholds=(5, 10), chunk_rows=3)
    stats_root = tmp_path / "stats"
    stats_root.mkdir()
    (stats_root / "length_stats.json").write_text(
        BucketLengthStats(chunk_rows=3, buckets={"source": stats}).model_dump_json()
    )
    component = LengthBandDatasetComponent(
        child=DatasetComponent(format=TextLmDatasetFormat(), flat_cache=True),
        lower_threshold=5,
        upper_threshold=10,
        stats_path=str(stats_root),
        stats_key="source",
    )
    config = LmDataConfig(components={"band": component}, tokenizer="passthrough", vocab_size=64)
    Pos = hax.Axis("position", 10)
    with pytest.raises(ValueError, match="fewer than one 10-token sequence"):
        config.build_token_datasets({"band": cache}, Pos, split="train")
