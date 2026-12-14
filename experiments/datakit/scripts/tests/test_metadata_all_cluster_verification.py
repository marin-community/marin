# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import sha256, stable_json
from experiments.datakit.scripts.metadata_all_cluster_selection import run_task
from experiments.datakit.scripts.metadata_all_cluster_verification import aggregate, task_config, verify_task
from experiments.datakit.scripts.metadata_cluster_selection import _digest


@pytest.fixture
def all_cluster_run(tmp_path):
    prefix = tmp_path / "marin"
    source_key = "normalized/books/main"
    files = [f"part-{index:05d}-of-00002.parquet" for index in range(2)]
    cluster_paths = [str(prefix / "cluster" / filename) for filename in files]
    source = {
        "marin_source": "books",
        "source_key": source_key,
        "fuzzy_exempt": False,
        "artifact_roots": {
            "cluster": "cluster",
            "decontam": "decontam",
            "quality": "quality",
            "content_type": "types",
        },
        "cluster_shards": cluster_paths,
    }
    inventory = {
        "store_uri": str(prefix / "datakit" / "store"),
        "store_config": {"cluster_view": 2, "split": "train"},
        "store_provenance": {"tree_hash": "fixture"},
        "bucket_edges": {"default": [0.5]},
        "sources": [source],
        "records": {
            "cluster": {"record": {"result": {"output_dir": "cluster"}}},
            "decontam": {"record": {"result": {"main_output_dir": "decontam/main"}}},
            "exact": {"record": {"result": {"sources": {source_key: {"attr_dir": "exact/books"}}}}},
            "fuzzy": {"record": {"result": {"sources": {source_key: {"attr_dir": "fuzzy/books"}}}}},
        },
    }
    a, b, c = "12" * 16, "34" * 16, "56" * 16
    for filename, ids, assigned, contaminated, scores in (
        (files[0], [a, a, b], [0, 0, 1], [False] * 3, [0.4, 0.4, 0.8]),
        (files[1], [c], [1], [True], [0.2]),
    ):
        tables = {
            source_key: {"id": ids},
            "cluster": {"id": ids, "cluster_2": assigned},
            "decontam/main": {"id": ids, "contaminated": contaminated},
            "quality": {"id": ids, "score": scores},
            "types": {"id": ids, "content_type": ["prose"] * len(ids)},
        }
        for directory, data in tables.items():
            path = prefix / directory / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(data), path)
    counts = {cluster_paths[0]: {"0": 2, "1": 1}, cluster_paths[1]: {"1": 1}}
    selection = str(tmp_path / "selection")
    proofs = str(tmp_path / "proofs")
    configs = [task_config(_digest(inventory), _digest(counts), "exact", "fuzzy", rank, 2) for rank in range(2)]
    reports = [
        run_task(inventory, counts, **config, output_prefix=selection, workers=1, batch_size=1) for config in configs
    ]
    store = {
        "output_path": inventory["store_uri"],
        "provenance": inventory["store_provenance"],
        "result": {
            "cluster_view": 2,
            "split": "train",
            "bucket_edges": inventory["bucket_edges"],
            "sources": [{"source_name": "books", "records_out": 3}],
            "buckets": [
                {"cluster_id": 0, "quality_bucket": 0, "total_elements": 2},
                {"cluster_id": 1, "quality_bucket": 1, "total_elements": 1},
            ],
        },
    }
    return inventory, counts, selection, proofs, configs, reports, store


def test_compact_all_cluster_readback_and_source_index(tmp_path, all_cluster_run):
    inventory, counts, selection, proofs, configs, reports, store = all_cluster_run
    for config in configs:
        verify_task(inventory, counts, config, selection, proofs, workers=1)
    store_path = tmp_path / "store.json"
    store_path.write_bytes(stable_json(store))
    output = str(tmp_path / "aggregate")
    seal = aggregate(
        inventory, counts, configs[0], selection, proofs, output, str(store_path), sha256(store_path.read_bytes())
    )
    summary_pin = seal["selection_summary"]
    summary_raw = Path(summary_pin["path"]).read_bytes()
    assert sha256(summary_raw) == summary_pin["sha256"]
    summary = json.loads(summary_raw)
    assert summary["quality_counts_by_cluster"] == {"0": {"0": 2}, "1": {"1": 1}}
    assert summary["selected_occurrences"] == 3
    index_pin = summary["sources"]["books"]["index"]
    index_raw = Path(index_pin["path"]).read_bytes()
    assert sha256(index_raw) == index_pin["sha256"]
    index = json.loads(gzip.decompress(index_raw))
    assert [member["marker_sha256"] for member in index["shards"]] == [
        report["completed"][0]["marker_sha256"] for report in reports
    ]
    assert index["shards"][1]["selected_quality_counts"] == {}
    assert index["shards"][1]["index"] == 1

    # A same-grand-total shift between clusters must never produce a store seal.
    store["result"]["buckets"][0]["total_elements"] = 1
    store["result"]["buckets"][1]["total_elements"] = 2
    store_path.write_bytes(stable_json(store))
    rejected = tmp_path / "rejected"
    with pytest.raises(ValueError, match="cluster and quality"):
        aggregate(
            inventory,
            counts,
            configs[0],
            selection,
            proofs,
            str(rejected),
            str(store_path),
            sha256(store_path.read_bytes()),
        )
    assert not (rejected / "_complete.json").exists()


def test_compact_ledger_mutation_prevents_independent_proof(all_cluster_run):
    inventory, counts, selection, proofs, configs, reports, _ = all_cluster_run
    marker = json.loads(Path(reports[0]["completed"][0]["marker"]).read_bytes())
    path = Path(marker["output"]["path"])
    raw = path.read_bytes()
    path.write_bytes(raw[:8] + bytes([raw[8] ^ 1]) + raw[9:])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_task(inventory, counts, configs[0], selection, proofs, workers=1)
    assert not (Path(proofs) / "task-00000-of-00002.json").exists()
