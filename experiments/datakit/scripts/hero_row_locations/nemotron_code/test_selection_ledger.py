# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the explicit larger cap needed by frozen SFT selection ledgers."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import MIB, selected_ledger, stable_json


def test_large_frozen_ledger_requires_explicit_byte_cap(tmp_path):
    main = tmp_path / "main"
    normalized = str(main / "part.parquet")
    data, marker = tmp_path / "metadata.parquet", tmp_path / "_complete.json"
    source = {
        "source": "nemotron_sft/sft_code",
        "target_cluster": 13,
        "normalized_main_output_dir": str(main),
        "normalized_duplicate_output_dir": str(tmp_path / "dups"),
    }
    identity = "b" * 32
    pq.write_table(
        pa.table(
            {
                "id": [identity],
                "marin_source": [source["source"]],
                "cluster_id": [13],
                "quality_bucket": [2],
                "normalized_shard": [normalized],
                "normalized_row": [4],
                "unprojected_column": [bytes(9 * MIB)],
            }
        ),
        data,
        compression=None,
    )
    receipt = {
        "selected_occurrences": 1,
        "quality_counts": {"2": 1},
        "ordered_occurrences_sha256": "d" * 64,
    }
    marker.write_bytes(
        stable_json(
            receipt
            | {
                "manifest": {"normalized": normalized, "marin_source": source["source"]},
                "output": str(data),
                "target_cluster": 13,
            }
        )
    )
    ledger = receipt | {"selection_marker": str(marker), "selection_ledger": str(data), "cluster_path": normalized}
    with pytest.raises(ValueError, match="byte cap"):
        selected_ledger(source, ledger)
    selected, main_uri, dup_uri, _, _ = selected_ledger(source, ledger, max_bytes=16 * MIB)
    assert selected["id"].to_pylist() == [identity]
    assert selected["normalized_row"].to_pylist() == [4] and selected["quality_bucket"].to_pylist() == [2]
    assert main_uri == normalized and dup_uri == str(tmp_path / "dups/part.parquet")
