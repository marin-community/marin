# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pyarrow as pa
import pytest

from experiments.datakit.scripts.hero_row_locations import (
    compact_selection_keys,
    original_rows,
)
from experiments.datakit.scripts.hero_row_locations import (
    hplt_partial_witnesses as partial,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import publish_marker, sha256, stable_json


def test_partial_witnesses_count_only_unique_frozen_main_and_preserve_all_candidates(tmp_path):
    def uuid(suffix):
        return b"\0" + bytes([suffix]) * 15

    bindings = pa.Table.from_pylist(
        [
            {
                "provider_uuid": uuid(native),
                "id": uuid(canonical),
                "ledger_index": 0,
                "normalized_row": row,
                "quality_bucket": 4,
                "is_main": main,
                "cluster_id": 16,
            }
            for native, canonical, row, main in (
                (1, 11, 0, True),
                (2, 12, 1, True),
                (2, 12, 2, True),
                (3, 13, 3, True),
                (3, 14, 4, False),
                (4, 14, 4, True),
                (5, 14, 4, False),
            )
        ],
        schema=compact_selection_keys.KEY_SCHEMA,
    )
    original = pa.Table.from_arrays(
        [[uuid(i) for i in (1, 1, 2, 3, 5)], [0, 1, 0, 0, 1], [0, 0, 1, 2, 1]],
        schema=original_rows.PROVIDER_SCHEMA,
    )
    root = str(tmp_path / "out")
    pins = {
        "partition": 0,
        "keys": [original_rows.write_table(bindings, tmp_path, "keys.parquet", root, 16384)],
        "provider": [original_rows.write_table(original, tmp_path, "original.parquet", root, 16384)],
    }
    path = root + "/input.json"
    publish_marker(path, pins)
    plan = {
        "root": root,
        "parts": [{"path": path, "sha256": sha256(stable_json(pins))}],
        "file_rows": [3, 2, 1],
        "excluded_original_files": [{"index": 2}],
        "selected_occurrences": 5,
        "selected_quality_counts_by_cluster": {"16": {"4": 5}},
        "binding": {},
        "frozen_eligible_rows_outside_verified_scope": 1,
    }
    digest = sha256(stable_json(plan))
    partial.partition(plan, digest, 0, tmp_path, independent_audit=False)
    partial.partition(plan, digest, 0, tmp_path, independent_audit=True)
    result = partial.seal_witnesses(plan, digest)
    assert result["witnessed_occurrences_lower_bound"] == 1
    assert result["witnessed_quality_counts_by_cluster"] == {"16": {"4": 1}}
    assert result["unverified_quality_counts_by_cluster"] == {"16": {"4": 4}}
    assert result["complete_source_locators"] is False
    observed, main_scope = partial.witnesses(bindings, original, plan["file_rows"], {2})
    assert observed["normalized_row"].to_pylist() == [0, 0, 1, 2, 3, 4, 4]
    assert main_scope["credited_witness"].to_pylist() == [True, False, False, False, False]

    omitted_file = original.set_column(1, "file_index", pa.array([2, 1, 0, 0, 1], type=pa.int32()))
    with pytest.raises(ValueError, match="unpinned or duplicated coordinates"):
        partial.witnesses(bindings, omitted_file, plan["file_rows"], {2})
