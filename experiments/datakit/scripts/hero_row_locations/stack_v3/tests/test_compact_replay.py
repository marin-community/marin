# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pyarrow as pa

from experiments.datakit.scripts.hero_row_locations.stack_v3.compact_keys import KEYS
from experiments.datakit.scripts.hero_row_locations.stack_v3.compact_projection import PROVIDER
from experiments.datakit.scripts.hero_row_locations.stack_v3.compact_replay import reconcile


def test_stack_v3_keeps_commit_exactness_and_all_alternative_originals():
    canonical = bytes(16)
    selected = pa.Table.from_arrays(
        [
            [canonical] * 5,
            [10, 10, 10, 10, 12],
            ["a", "a", None, "removed", None],
            [0] * 5,
            list(range(5)),
            [3, 7, 3, 3, 7],
            [1, 2, 1, 2, 1],
        ],
        schema=KEYS,
    )
    carrier = pa.Table.from_arrays(
        [
            [canonical, canonical, canonical, canonical, bytes.fromhex("01" * 16)],
            [10, 10, 10, 11, 10],
            ["a", "a", "b", "a", "removed"],
            [0, 1, 2, 3, 4],
            [0] * 5,
        ],
        schema=PROVIDER,
    )
    tables, counts = reconcile(selected, carrier, [5], [5])
    assert tables["matched"]["normalized_row"].to_pylist() == [0, 1, 2]
    assert tables["matched"]["file_row_count"].to_pylist() == [2, 2, 3]
    assert tables["missing"]["normalized_row"].to_pylist() == [3, 4]
    assert tables["carrier"]["file_row"].to_pylist() == [0, 1, 2]
    assert counts["matched_quality_counts_by_cluster"] == {"3": {"1": 2}, "7": {"2": 1}}
    assert counts["ambiguous_matched_occurrences"] == 3
    assert counts["matched_without_frozen_commit"] == 1


def test_stack_v3_empty_partitions_preserve_frozen_unmatched_counts():
    selected = pa.Table.from_arrays([[bytes(16)], [10], [None], [0], [0], [0], [0]], schema=KEYS)
    carrier = pa.Table.from_batches([], schema=PROVIDER)
    tables, counts = reconcile(selected, carrier, [1], [])
    assert tables["missing"].equals(selected)
    assert counts["unmatched_occurrences"] == 1
    assert not len(tables["matched"]) and not len(tables["carrier"])
