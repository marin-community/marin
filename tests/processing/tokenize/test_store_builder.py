# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from fray.local_backend import LocalClient
from fray.types import ResourceConfig
from marin.processing.tokenize.store_builder import build_from_datasets
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset


@pytest.fixture
def zephyr_context(tmp_path):
    client = LocalClient()
    context = ZephyrContext(
        client=client,
        max_workers=2,
        resources=ResourceConfig(cpu=1, ram="512m"),
        chunk_storage_prefix=str(tmp_path / "chunks"),
        name="store-builder-test",
    )
    with context:
        yield context
    client.shutdown(wait=True)


def _records(shard: int, count: int) -> list[dict]:
    return [{"id": f"{shard}-{i}", "input_ids": np.arange(i + 1, dtype=np.int32)} for i in range(count)]


def _build(context, tmp_path, rows_per_shard: list[int]):
    # Each source item lands in its own shard, so a zero count gives a shard with no records.
    dataset = Dataset.from_list(list(enumerate(rows_per_shard))).flat_map(lambda item: _records(*item))
    return build_from_datasets(ctx=context, dataset=dataset, output_path=str(tmp_path / "cache"))


def test_build_leaves_empty_shards_out_of_the_ledger(tmp_path, zephyr_context):
    ledger = _build(zephyr_context, tmp_path, [2, 0, 3])

    assert ledger.total_num_rows == 5
    assert sorted(ledger.shard_rows) == ["part-00000-of-00003", "part-00002-of-00003"]
    assert ledger.field_counts["input_ids"] == (1 + 2) + (1 + 2 + 3)


def test_build_with_only_empty_shards_gives_an_empty_ledger(tmp_path, zephyr_context):
    ledger = _build(zephyr_context, tmp_path, [0, 0])

    assert ledger.total_num_rows == 0
    assert ledger.shard_rows == {}
