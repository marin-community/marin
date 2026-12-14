# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SEC EDGAR locator projection regressions."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.datakit.scripts.hero_row_locations import sec_edgar


def test_duckdb_retains_physical_offsets_for_filtered_rows(tmp_path):
    pytest.importorskip("duckdb")
    original = tmp_path / "filings.parquet"
    pq.write_table(pa.table({"id": ["first", "discard", "third"], "content": ["filing", "", "filing"]}), original)
    canonical_ids = {"first": "01" * 16, "third": "03" * 16}

    def replay(records):
        (row,) = records
        if row["content"]:
            yield {"id": canonical_ids[row["id"]]}

    table, physical = sec_edgar.parquet_coordinates(original, 42, replay, id_field="id", text_field="content")

    assert physical == 3
    assert table.to_pylist() == [
        {"provider_uuid": bytes.fromhex(canonical_ids["first"]), "file_index": 42, "file_row": 0},
        {"provider_uuid": bytes.fromhex(canonical_ids["third"]), "file_index": 42, "file_row": 2},
    ]
