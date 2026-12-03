# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Software Heritage carrier coordinates and exclusions."""

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.datakit.scripts.hero_row_locations.software_heritage.replay import SCHEMA, scan_identities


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
    assert witnesses.to_pylist() == [
        {"sha1_git": bytes.fromhex(git_hash), "sha1": bytes.fromhex(plain_hash), "file_index": 7, "file_row": ordinal}
        for ordinal in (0, 4)
    ]
