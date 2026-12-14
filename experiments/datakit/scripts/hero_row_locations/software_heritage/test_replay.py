# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Software Heritage carrier coordinates and exclusions."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.datakit.scripts.hero_row_locations.software_heritage.compact_keys import KEYS, extract_ids
from experiments.datakit.scripts.hero_row_locations.software_heritage.compact_replay import reconcile
from experiments.datakit.scripts.hero_row_locations.software_heritage.replay import (
    CARRIER_FIELDS,
    SCHEMA,
    scan_identities,
)


def test_blob_scan_preserves_duplicate_physical_rows_and_excludes_audited_empty() -> None:
    git_hash = "1" * 40
    plain_hash = "2" * 40
    source = pa.Table.from_pylist(
        [
            {"sha1_git": git_hash, "sha1": plain_hash, "content": b"abc", "present": True},
            {"sha1_git": git_hash, "sha1": plain_hash, "content": b"", "present": True},
            {"sha1_git": git_hash, "sha1": plain_hash, "content": b"", "present": False},
            {"sha1_git": "3" * 40, "sha1": "4" * 40, "content": b"other", "present": True},
            {"sha1_git": git_hash, "sha1": plain_hash, "content": b"abc", "present": True},
        ],
        schema=SCHEMA,
    )
    buffer = pa.BufferOutputStream()
    pq.write_table(source, buffer, row_group_size=2)
    with pq.ParquetFile(buffer.getvalue()) as file:
        witnesses = scan_identities(
            file,
            index=7,
            expected_rows=5,
            selected={git_hash},
            exclusions=[{"raw_row": 1, "expected_sha1_git": git_hash, "expected_sha1": plain_hash}],
        )
        all_witnesses = scan_identities(
            file,
            index=7,
            expected_rows=5,
            selected=None,
            exclusions=[{"raw_row": 1, "expected_sha1_git": git_hash, "expected_sha1": plain_hash}],
        )
    assert witnesses.to_pylist() == [
        {"sha1_git": bytes.fromhex(git_hash), "sha1": bytes.fromhex(plain_hash), "file_index": 7, "file_row": ordinal}
        for ordinal in (0, 4)
    ]
    assert all_witnesses["file_row"].to_pylist() == [0, 3, 4]
    assert all_witnesses["sha1_git"].to_pylist() == [
        bytes.fromhex(git_hash),
        bytes.fromhex("3" * 40),
        bytes.fromhex(git_hash),
    ]


def test_compact_keys_read_each_selected_normalized_row(tmp_path):
    ids = ["01" * 16, "02" * 16, "01" * 16]
    blobs = ["01" * 20, "02" * 20, "01" * 20]
    path = tmp_path / "normalized.parquet"
    pq.write_table(pa.table({"id": ids, "source_id": blobs}), path)
    selection = pa.table({"normalized_row": [0, 2], "id": [bytes.fromhex(ids[0]), bytes.fromhex(ids[2])]})
    with pq.ParquetFile(path) as parquet:
        assert extract_ids(parquet, selection) == [bytes.fromhex(blobs[0]), bytes.fromhex(blobs[2])]
        wrong = selection.set_column(0, "normalized_row", pa.array([1, 2]))
        with pytest.raises(ValueError, match="differs from its normalized occurrence"):
            extract_ids(parquet, wrong)


def test_compact_replay_retains_duplicate_carriers_and_partitions_missing_occurrences():
    git_hash = b"a" * 20
    canonical = b"c" * 16
    selected = pa.Table.from_pylist(
        [
            dict(id=canonical, sha1_git=git_hash, ledger_index=0, normalized_row=0, quality_bucket=2, cluster_id=6),
            dict(id=canonical, sha1_git=git_hash, ledger_index=0, normalized_row=1, quality_bucket=4, cluster_id=13),
            dict(id=b"d" * 16, sha1_git=b"b" * 20, ledger_index=0, normalized_row=3, quality_bucket=4, cluster_id=13),
        ],
        schema=KEYS,
    )
    carrier = pa.Table.from_pylist(
        [dict(sha1_git=git_hash, sha1=b"e" * 20, file_index=0, file_row=row) for row in (1, 2)],
        schema=CARRIER_FIELDS,
    )
    tables, counts = reconcile(selected, carrier, [4], [3])
    assert tables["matched"]["normalized_row"].to_pylist() == [0, 1]
    assert tables["missing"]["normalized_row"].to_pylist() == [3]
    assert tables["carrier"]["file_row"].to_pylist() == [1, 2]
    assert counts["ambiguous_matched_occurrences"] == 2
    assert counts["matched_quality_counts_by_cluster"] == {"6": {"2": 1}, "13": {"4": 1}}
    assert counts["unmatched_quality_counts_by_cluster"] == {"13": {"4": 1}}
    with pytest.raises(ValueError, match="coordinate appears multiple times"):
        reconcile(selected, pa.concat_tables([carrier, carrier]), [4], [3])
    empty_tables, empty_counts = reconcile(selected.slice(0, 0), carrier.slice(0, 0), [4], [3])
    assert all(not len(table) for table in empty_tables.values())
    assert empty_counts["matched_occurrences"] == 0
