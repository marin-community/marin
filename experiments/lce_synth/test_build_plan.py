# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the component plan, chunking and the production haystack switch.

These are the properties a 30B-token build depends on: the plan spends the
declared family weights over the declared band budgets, chunks tile a cell
without gaps or overlaps, a chunk boundary does not change any sample's seed, and
the 256k band reads Longmino rather than books.
"""

from __future__ import annotations

import json
from dataclasses import asdict

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.lce_synth import build, haystack, manifest
from experiments.lce_synth.text import WhitespaceCounter, excerpt_chunks

TOTAL_TOKENS = sum(tokens for _, tokens in build.BAND_TOKENS)


def test_component_plan_spends_the_declared_weights_and_budget() -> None:
    cells = build.component_plan()

    planned = sum(cell.planned_tokens for cell in cells)
    assert abs(planned / TOTAL_TOKENS - build.PLAN_HEADROOM) < 1e-3
    for target_tokens, band_tokens in build.BAND_TOKENS:
        band = [cell for cell in cells if cell.target_tokens == target_tokens]
        assert {cell.family for cell in band} == set(build.FAMILY_WEIGHTS)
        for cell in band:
            share = cell.planned_tokens / band_tokens
            assert abs(share - build.FAMILY_WEIGHTS[cell.family] * build.PLAN_HEADROOM) < 1e-4


def test_component_plan_can_be_sliced_to_one_band_and_one_family() -> None:
    cells = build.component_plan(families=["instance_recall"], buckets=[262_144])

    assert len(cells) == 1
    cell = cells[0]
    assert cell.family == "instance_recall"
    assert cell.target_tokens == 262_144
    assert abs(cell.count * cell.target_tokens - 6.0e9 * 0.40 * build.PLAN_HEADROOM) < cell.target_tokens


def test_chunk_tasks_tile_a_cell_without_gaps_or_overlaps() -> None:
    cell = build.CellPlan(family="doc_qa", target_tokens=32_768, count=2_500)

    tasks = build.chunk_tasks(cell, chunk_tokens=32_000_000)

    samples_per_chunk = 32_000_000 // 32_768
    assert sum(task.count for task in tasks) == cell.count
    assert [task.index_offset for task in tasks] == list(range(0, cell.count, samples_per_chunk))
    assert len({task.chunk for task in tasks}) == len(tasks)


def test_a_chunk_boundary_does_not_change_a_sample_seed() -> None:
    cell = build.CellPlan(family="aggregation", target_tokens=65_536, count=600)
    second = build.chunk_tasks(cell, chunk_tokens=65_536 * 200)[1]

    chunked = build.ShardTask(
        family=cell.family,
        target_tokens=cell.target_tokens,
        count=200,
        index_offset=second.index_offset,
        chunk=second.chunk,
    )
    whole = build.ShardTask(family=cell.family, target_tokens=cell.target_tokens, count=600)

    assert build.sample_seed(whole, split="train", index=200, attempt=0) == build.sample_seed(
        chunked, split="train", index=chunked.index_offset, attempt=0
    )
    assert build.sample_seed(chunked, split="train", index=200, attempt=0) != build.sample_seed(
        chunked, split="train", index=201, attempt=0
    )


def test_the_256k_band_reads_longmino_and_shorter_bands_read_books() -> None:
    assert haystack.sources_for(262_144) == (
        "dolma3_longmino_marin/256k-512k",
        "dolma3_longmino_marin/512k-1M",
    )
    assert haystack.sources_for(131_072) == haystack.DEFAULT_HAYSTACK_SOURCES
    assert haystack.sources_for(32_768) == haystack.DEFAULT_HAYSTACK_SOURCES


def test_a_longmino_source_resolves_without_the_datakit_registry(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(haystack, "HERO_DATA_PATHS", str(tmp_path / "absent.json"))

    resolved = haystack.tokenized_source_dir("dolma3_longmino_marin/256k-512k", "s3://marin-us-east-02a/marin")

    assert resolved is not None
    assert resolved.startswith("s3://marin-us-east-02a/marin/dolma3_longmino_marin/256k-512k/")
    assert resolved.endswith(haystack.LONGMINO_MARIN_VERSION)


def test_an_over_long_paragraph_is_split_into_excerpt_sized_pieces() -> None:
    counter = WhitespaceCounter()
    paragraph = " ".join(f"line-{index}" for index in range(5_000))

    chunks = excerpt_chunks(paragraph, target_tokens=200, counter=counter)

    assert len(chunks) > 1
    assert all(counter.count(chunk) <= 200 for chunk in chunks)
    assert " ".join(chunks) == paragraph


def test_shard_files_carry_the_chunk_and_the_stats_sidecar_is_the_commit_marker() -> None:
    task = build.ShardTask(family="doc_qa", target_tokens=32_768, count=10, index_offset=20, chunk=3)

    assert build.shard_path("prefix", task, "train").endswith("data/doc_qa/32k/train-doc_qa-32k-003.parquet")
    assert build.stats_path("prefix", task, "train").endswith("data/doc_qa/32k/train-doc_qa-32k-003.stats.json")


def test_a_cell_manifest_lists_every_chunk_and_survives_a_json_round_trip() -> None:
    task = build.ShardTask(family="aggregation", target_tokens=32_768, count=2, chunk=0)
    stats = build.ShardStats(
        chunk=task.chunk_name,
        cell=task.name,
        family=task.family,
        target_tokens=task.target_tokens,
        index_offset=0,
        split="train",
        samples=2,
        tokens=build.TokenPercentiles(total=66_000, minimum=32_000, p50=33_000, p90=34_000, maximum=34_000),
        answer_tokens=build.AnswerPercentiles(p50=2, p90=3, maximum=3),
        subfamilies={"count_above": 2},
        out_of_band_rejects=0,
        duplicate_rejects=0,
        answer_ordinal_histogram={},
        answer_position_band_histogram={},
        needle_length_ordinal_rank_correlation=0.0,
        natural_pool_source="",
        decon_manifests=["mrcr@test"],
        decon_hits=0,
        decon_hits_by_eval={"mrcr": 0},
        vocab_version="v1",
    )
    stored_stats = _stored_stats(stats)

    manifests = build.cell_manifests(
        [stats],
        {task.chunk_name: "s3://bucket/data/aggregation/32k/train-aggregation-32k-000.parquet"},
        planned_tokens={(task.family, task.target_tokens): 2 * task.target_tokens},
        git_sha="deadbeef",
    )

    stored = json.loads(manifests[0].to_json())
    assert stored["samples"] == 2
    assert stored["tokens"] == 66_000
    assert stored["chunks"][0]["index_offset"] == 0
    assert build._stats_from_dict(stored_stats) == stats


def _stored_stats(stats: build.ShardStats) -> dict:
    """The serialized form ``build.load_chunk`` reads back, without touching storage."""
    return json.loads(json.dumps(asdict(stats)))


def test_aggregation_counts_repeated_question_and_answer_pairs(tmp_path) -> None:
    table = pa.table(
        {
            "sample_id": ["a", "b", "c"],
            "question": ["q1", "q1", "q1"],
            "answer": ["yes", "yes", "no"],
            "actual_tokens": [10, 10, 10],
            "answer_tokens": [1, 1, 1],
        }
    )
    path = tmp_path / "chunk.parquet"
    pq.write_table(table, path)
    cell = build.CellManifest(
        family="doc_qa",
        target_tokens=32_768,
        split="train",
        planned_tokens=3,
        samples=3,
        tokens=30,
        answer_tokens_maximum=1,
        subfamilies={},
        out_of_band_rejects=0,
        duplicate_rejects=0,
        decon_manifests=[],
        decon_hits=0,
        decon_hits_by_eval={},
        haystack_sources=[],
        generator_git_sha="test",
        vocab_version="v1",
        chunks=[
            build.ChunkRecord(
                file=str(path),
                chunk="doc_qa-32k-000",
                index_offset=0,
                samples=3,
                tokens=30,
                answer_tokens_maximum=1,
                decon_hits=0,
            )
        ],
    )

    measurements = manifest.scan_columns([cell])

    assert measurements.duplicates == {"doc_qa-32k": 1}
    assert measurements.duplicate_ids == 0
