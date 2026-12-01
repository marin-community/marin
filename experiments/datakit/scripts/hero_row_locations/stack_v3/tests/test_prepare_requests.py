# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the package-local preparation path with explicit manifests and storage."""

import hashlib
import json
import sqlite3
from contextlib import closing

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.datakit.scripts.hero_row_locations.stack_v3 import frozen_selection, prepare_requests


def test_prepare_and_merge_verified_checkpoint(tmp_path, monkeypatch):
    canonical = "c" * 32
    quality_bucket = 3
    normalized_root = tmp_path / "normalized"
    normalized_root.mkdir()
    name = "part-00000-of-00001.parquet"
    normalized = normalized_root / name
    pq.write_table(
        pa.Table.from_pylist(
            [{"id": "a" * 32, "source_id": other, "commit_id": "unselected"} for other in range(2)]
            + [{"id": canonical, "source_id": 7, "commit_id": "frozen-commit"}]
        ),
        normalized,
        row_group_size=2,
    )
    selected_row = {
        "id": canonical,
        "source_id": "7",
        "marin_source": "stack-v3",
        "cluster_id": 22,
        "normalized_shard": str(normalized),
        "normalized_row": 2,
        "quality_bucket": quality_bucket,
    }
    ledger_path = tmp_path / "ledger.parquet"
    pq.write_table(pa.Table.from_pylist([selected_row]), ledger_path)
    completion = tmp_path / "ledger.json"
    count_digest = hashlib.sha256(f'["{canonical}",2]\n'.encode()).hexdigest()
    ledger = {
        "output": str(ledger_path),
        "cluster_path": str(tmp_path / "cluster" / name),
        "completion_marker": str(completion),
        "ordered_occurrences_sha256": count_digest,
        "selected_occurrences": 1,
        "quality_counts": {"3": 1},
    }
    completion.write_text(
        json.dumps(
            ledger
            | {
                "target_cluster": 22,
                "manifest": {
                    "marin_source": "stack-v3",
                    "cluster": ledger["cluster_path"],
                    "normalized": str(normalized),
                },
            }
        )
    )
    selected_index = tmp_path / "selected.sqlite"
    with closing(sqlite3.connect(selected_index)) as connection, connection:
        connection.execute("CREATE TABLE selected(id BLOB PRIMARY KEY, occurrences INTEGER)")
        connection.execute("INSERT INTO selected VALUES (?, ?)", (bytes.fromhex(canonical), 1))
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "target_cluster": 22,
                "sources": [
                    {
                        "marin_source": "stack-v3",
                        "manifest_sha256": frozen_selection.FROZEN_SOURCE_SHA256,
                        "selected_occurrences": 1,
                        "ledgers": [ledger],
                    }
                ],
            }
        )
    )
    inventory = tmp_path / "inventory.json"
    inventory.write_text(
        json.dumps(
            {
                "sources": [
                    {
                        "marin_source": "stack-v3",
                        "normalized_shard_count_hint": 1,
                        "normalized_outputs": {"main_output_dir": str(normalized_root)},
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(frozen_selection, "PLAN_SHA256", prepare_requests.file_hash(selection))
    monkeypatch.setattr(frozen_selection, "INVENTORY_SHA256", prepare_requests.file_hash(inventory))
    monkeypatch.setattr(frozen_selection, "SELECTED_INDEX_SHA256", prepare_requests.file_hash(selected_index))
    monkeypatch.setattr(prepare_requests, "EXPECTED_OCCURRENCES", 1)
    monkeypatch.setattr(prepare_requests, "EXPECTED_QUALITIES", {"3": 1})

    plan_path = tmp_path / "prepare.json"
    prepare_requests.make_plan(plan_path, str(selection), str(inventory), str(selected_index))
    plan_sha256 = prepare_requests.file_hash(plan_path)
    plan = prepare_requests.plan_bytes(str(plan_path), plan_sha256)
    prefix = str(tmp_path / "checkpoints")
    prepare_requests.worker(plan, plan_sha256, prefix, [0], 1)
    normalized.unlink()
    prepare_requests.worker(plan, plan_sha256, prefix, [0], 1)
    output = tmp_path / "requests.parquet"
    prepare_requests.merge(plan, plan_sha256, prefix, output)
    rows = pq.read_table(output).to_pylist()
    assert rows == [
        {
            "id": canonical,
            "repo_id": 7,
            "commit_id": "frozen-commit",
            "normalized_shard": str(normalized),
            "normalized_row": 2,
            "quality_bucket": 3,
        }
    ]
    manifest = json.loads(output.with_suffix(".json").read_bytes())
    assert manifest["parquet_sha256"] == prepare_requests.file_hash(output)
    assert manifest["shards"][0]["ledger_order_sha256"] == count_digest
