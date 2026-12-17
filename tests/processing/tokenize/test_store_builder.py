# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from levanter.store.cache import TreeCache
from marin.processing.tokenize.store_builder import build_from_datasets
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset


@pytest.mark.parametrize("drop_all", [False, True])
def test_build_from_datasets_with_empty_filtered_shards(tmp_path, drop_all):
    source_shards = [[[1, 2], [3]], [[4], [5, 6]], [[7, 8]]]
    dropped = {1, 3, 4, 5, 7} if drop_all else {4, 5}
    dataset = (
        Dataset.from_list(source_shards)
        .flat_map(lambda rows: rows)
        .filter(lambda row: row[0] not in dropped)
        .map(lambda row: {"input_ids": np.asarray(row, dtype=np.int64)})
    )

    output_path = str(tmp_path / "train")
    with ZephyrContext(max_workers=2) as ctx:
        ledger = build_from_datasets(ctx=ctx, dataset=dataset, output_path=output_path)

    cache = TreeCache.load(output_path, {"input_ids": np.zeros(0, dtype=np.int64)})
    expected = [] if drop_all else [[1, 2], [3], [7, 8]]
    assert len(cache) == len(expected)
    if expected:
        assert [record["input_ids"].tolist() for record in cache.get_batch_sync(range(len(cache)))] == expected
    assert sorted(ledger.shard_rows.values()) == ([] if drop_all else [1, 2])
