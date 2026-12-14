# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.datakit.scripts.metadata_all_cluster_selection import LEDGER_SCHEMA, export_shard
from experiments.datakit.store.metadata import ShardManifest, SparseDuplicateSource, iter_cluster_rows


def test_compact_shard_reproduces_each_single_cluster_selection(tmp_path):
    ids = [f"{value:032x}" for value in (1, 2, 3, 4, 5, 1)]
    columns = {
        "normalized": {"id": ids, "source_id": ["ignored"] * 6},
        "decontam": {"id": ids, "contaminated": [False, False, False, True, False, False]},
        "cluster": {"id": ids, "cluster_3": [0, 0, 2, 1, 2, 1]},
        "quality": {"id": ids, "score": [0.1, 0.4, 0.5, 0.7, 0.8, 0.9]},
        "content_type": {"id": ids, "content_type": ["code", None, None, "code", None, "code"]},
        "exact_dedup": {"id": [ids[1]]},
        "dedup": {"id": [ids[2]], "dup_doc": [True]},
    }
    paths = {}
    for name, values in columns.items():
        directory = tmp_path / name
        directory.mkdir()
        path = directory / "part-00000-of-00001.parquet"
        pq.write_table(pa.table(values), path)
        paths[name] = str(path)
    manifest = ShardManifest(
        marin_source="fixture",
        **paths,
        bucket_edges={"default": [0.2, 0.5, 0.7, 0.95], "code": [0.2, 0.6, 0.8, 0.9]},
    )
    binding = SparseDuplicateSource(
        "fixture",
        str(tmp_path / "normalized"),
        ("part-00000-of-00001.parquet",),
        str(tmp_path / "exact_dedup"),
        str(tmp_path / "dedup"),
    )
    args = {
        "assignments": {"0": 2, "1": 2, "2": 2},
        "view": 3,
        "fuzzy_exempt": False,
        "batch_size": 2,
    }
    out = str(tmp_path / "selected")
    marker, digest = export_shard(manifest, binding, output_root=out, **args)
    receipt = json.loads(Path(marker).read_bytes())
    actual = pq.ParquetFile(receipt["output"]["path"]).read()
    assert actual.schema == LEDGER_SCHEMA
    assert export_shard(manifest, binding, output_root=out, **args) == (marker, digest)
    for cluster in range(3):
        rows = iter_cluster_rows(
            manifest,
            cluster_view=3,
            target_cluster=cluster,
            fuzzy_exempt=False,
            duplicate_source=binding,
        )
        expected = [(row["normalized_row"], bytes.fromhex(row["id"]), row["quality_bucket"]) for row in rows]
        assert expected == [
            (row["normalized_row"], row["id"], row["quality_bucket"])
            for row in actual.to_pylist()
            if row["cluster_id"] == cluster
        ]
    assert actual["normalized_row"].to_pylist() == [0, 4, 5]
    with pytest.raises(ValueError, match="Frozen census differs"):
        export_shard(manifest, binding, output_root=str(tmp_path / "wrong"), **(args | {"assignments": {"0": 6}}))
    assert not (tmp_path / "wrong" / "_complete.json").exists()
