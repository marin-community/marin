# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import weakref
from contextlib import closing
from typing import Sequence

import jax
import numpy as np
import pytest

import haliax
from haliax import Axis
from haliax.partitioning import ResourceAxis

from levanter.data.dataset import AsyncDataset, ListAsyncDataset
from levanter.data.loader import DataLoader, check_sharded_consistency
from levanter.data.mixture import MixtureDataset
from levanter.data.text.examples import LmExample
from levanter.schedule import ScheduleStep

from levanter.testing.helpers import skip_if_not_enough_devices, use_test_mesh


def _small_dataset(seq_len=128, num_sequences=200) -> AsyncDataset[Sequence[int]]:
    sequences = [np.arange(seq_len) + 1000 * i for i in range(num_sequences)]

    return ListAsyncDataset(sequences)


@pytest.mark.tpu
@skip_if_not_enough_devices(2)
def test_local_batched_data_loading_model_axis_2():
    devices = jax.devices()
    model_axis_size = 2

    with use_test_mesh(tensor_parallelism=model_axis_size) as mesh, haliax.axis_mapping({"batch": ResourceAxis.DATA}):

        seq_len = 128
        cache = _small_dataset(seq_len)
        loader = DataLoader(cache, len(devices), max_buffered_batches=10, mesh=mesh, axis_resources=None)

        batches = list(loader)
        for batch in batches:
            check_sharded_consistency(batch, check_disjoint_indices_are_different=True)


def test_local_batched_data_loading_model_axis_1():
    devices = jax.devices()
    model_axis_size = 1

    with use_test_mesh(tensor_parallelism=model_axis_size) as mesh, haliax.axis_mapping({"batch": ResourceAxis.DATA}):

        seq_len = 128
        cache = _small_dataset(seq_len)
        loader = DataLoader(cache, len(devices), max_buffered_batches=10, mesh=mesh, axis_resources=None)

        batches = list(loader)
        for batch in batches:
            check_sharded_consistency(batch, check_disjoint_indices_are_different=True)


@skip_if_not_enough_devices(2)
def test_prefetch_keeps_batch_and_feature_sharding_for_mixed_examples():
    width = Axis("width", 4)
    rows = np.arange(4 * len(jax.devices()), dtype=np.int32).reshape(-1, 4)
    dataset = ListAsyncDataset([(row, haliax.named(row, width)) for row in rows])
    with use_test_mesh(tensor_parallelism=2) as mesh, haliax.axis_mapping({"batch": "data", "width": "model"}):
        loader = DataLoader(dataset, len(rows), mesh=mesh, max_buffered_batches=2)
        ((raw, named),) = loader

    np.testing.assert_array_equal(raw, rows)
    np.testing.assert_array_equal(named.array, rows)
    assert named.axes == (Axis("batch", len(rows)), width)
    assert raw.addressable_shards[0].data.shape == (2, 4)
    assert named.array.addressable_shards[0].data.shape == (2, 2)


@pytest.mark.multidevice
@skip_if_not_enough_devices(2)
def test_loader_shards_packed_lm_examples_by_position():
    rows = np.arange(4 * len(jax.devices()), dtype=np.int32).reshape(-1, 4)
    segments = np.array([0, 0, 1, 1], dtype=np.int32)
    dataset = ListAsyncDataset([LmExample.causal(row, segment_ids=segments) for row in rows])
    with use_test_mesh(tensor_parallelism=2) as mesh:
        loader = DataLoader(dataset, len(rows), mesh=mesh, axis_resources={"batch": "data", "position": "model"})
        (batch,) = loader

    np.testing.assert_array_equal(batch.tokens, rows)
    query, key = batch.attn_mask.segment_ids
    np.testing.assert_array_equal(query, np.broadcast_to(segments, rows.shape))
    for array in (batch.tokens, batch.loss_weight, query):
        assert array.addressable_shards[0].data.shape == (2, 2)
    assert key.addressable_shards[0].data.shape == (2, 4)


def test_loader_rejects_empty_finite_dataset():
    with use_test_mesh(tensor_parallelism=1) as mesh, haliax.axis_mapping({"batch": ResourceAxis.DATA}):
        dataset = ListAsyncDataset([])
        with pytest.raises(ValueError, match="finite but has length 0"):
            DataLoader(dataset, 1, max_buffered_batches=0, mesh=mesh, axis_resources=None)


def test_loader_builds_over_a_mixture_that_starts_past_index_zero():
    first_index = 1000
    sequences = np.arange(40).reshape(10, 4)
    mixture = MixtureDataset(
        {"only": ListAsyncDataset(list(sequences))},
        {"only": 1.0},
        8,
        randomize_blocks=False,
        key=0,
        first_index=first_index,
    )
    dataset = mixture.map(lambda sequence: sequence + 1)
    batch_size = len(jax.devices())

    with use_test_mesh(tensor_parallelism=1) as mesh, haliax.axis_mapping({"batch": ResourceAxis.DATA}):
        loader = DataLoader(dataset, batch_size, max_buffered_batches=0, mesh=mesh, axis_resources=None)
        with closing(loader.iter_from_step(first_index // batch_size)) as batches:
            batch = next(batches)

    np.testing.assert_array_equal(np.asarray(batch)[0], sequences[0] + 1)


@pytest.mark.parametrize("buffered_batches", [-1, 0, 2])
def test_loader_close_releases_prefetch_iterator_and_preserves_resume(buffered_batches):
    with use_test_mesh(tensor_parallelism=1) as mesh, haliax.axis_mapping({"batch": ResourceAxis.DATA}):
        batch_size = len(jax.devices())
        dataset = ListAsyncDataset([np.asarray([i]) for i in range(1000 * batch_size)])
        loader = DataLoader(dataset, batch_size, max_buffered_batches=buffered_batches, fetch_batch_size=1, mesh=mesh)
        with closing(loader.iter_from_step(0)) as iterator:
            iterator_ref = weakref.ref(iterator)
            np.testing.assert_array_equal(next(iterator).reshape(-1), np.arange(batch_size))
        with pytest.raises(StopIteration):
            next(iterator)
        del iterator
        # The producer thread used to retain the iterator after a sample was dropped.
        assert iterator_ref() is None
        with closing(loader.iter_from_step(2)) as resumed:
            np.testing.assert_array_equal(next(resumed).reshape(-1), np.arange(2 * batch_size, 3 * batch_size))


class StructuredDataset(AsyncDataset):
    def __init__(self, seq_len):
        super().__init__()
        self.seq_len = seq_len
        self.begin = 0
        self.end = 256
        self.stride = 1

    async def async_len(self) -> int:
        return (self.end - self.begin) // self.stride

    async def getitem_async(self, index: int) -> dict:
        index = self.begin + index * self.stride
        return {
            "input_ids": np.arange(self.seq_len, dtype=np.int32) + index * 1000,
            "labels": np.arange(self.seq_len, dtype=np.int32) + index * 1000,
            "extra": {
                "input_ids": np.arange(self.seq_len, dtype=np.int32) + index * 1000,
                "mask": np.arange(self.seq_len * 2, dtype=np.int32).reshape(-1, 2) + index * 1000,
            },
        }

    def is_finite(self) -> bool:
        return True

    async def get_batch(self, indices: Sequence[int]):
        out = await asyncio.gather(*(self.getitem_async(i) for i in indices))
        return out


def test_structured_batches_model_axis_1():
    devices = jax.devices()
    model_axis_size = 1

    with use_test_mesh(tensor_parallelism=model_axis_size) as mesh, haliax.axis_mapping({"batch": ResourceAxis.DATA}):
        seq_len = 128
        dataset = StructuredDataset(seq_len)
        loader = DataLoader(dataset, len(devices), max_buffered_batches=10, mesh=mesh, axis_resources=None)

        batches = list(loader)
        for batch in batches:
            check_sharded_consistency(batch, check_disjoint_indices_are_different=True)


@pytest.mark.tpu
@skip_if_not_enough_devices(2)
def test_structured_batches_model_axis_2():
    devices = jax.devices()
    model_axis_size = 2

    with use_test_mesh(tensor_parallelism=model_axis_size) as mesh, haliax.axis_mapping({"batch": ResourceAxis.DATA}):
        seq_len = 128
        dataset = StructuredDataset(seq_len)
        loader = DataLoader(dataset, len(devices), max_buffered_batches=10, mesh=mesh, axis_resources=None)

        batches = list(loader)
        for batch in batches:
            check_sharded_consistency(batch, check_disjoint_indices_are_different=True)


class StructuredDatasetWithNames(AsyncDataset):
    def __init__(self, Height: Axis, Width: Axis, begin, end, stride):
        super().__init__()
        self.Height = Height
        self.Width = Width
        self.begin = begin
        self.end = end
        self.stride = stride

    def is_finite(self) -> bool:
        return True

    async def get_batch(self, indices: Sequence[int]):
        out = await asyncio.gather(*(self.getitem_async(i) for i in indices))
        return out

    async def async_len(self) -> int:
        return (self.end - self.begin) // self.stride

    async def getitem_async(self, index: int) -> dict:
        index = self.begin + index * self.stride
        return {
            "input_ids": self._gen_image(index),
            "labels": self._gen_image(index),
            "extra": {
                "input_ids": self._gen_image(index),
                "mask": haliax.arange(self.Height) + index * 1000,
            },
        }

    def _gen_image(self, index):
        image = (
            np.arange(self.Height.size * self.Width.size, dtype=np.int32).reshape(self.Height.size, self.Width.size)
            + index * 1000
        )

        return haliax.named(image, (self.Height, self.Width))

    def __iter__(self):
        for i in range(self.begin, self.end, self.stride):
            yield self[i]


def test_structured_batches_model_axis_1_with_names():
    devices = jax.devices()
    model_axis_size = 1

    with use_test_mesh(tensor_parallelism=model_axis_size) as mesh, haliax.axis_mapping({"batch": ResourceAxis.DATA}):
        Height = Axis("Height", 16)
        Width = Axis("Width", 16)
        dataset = StructuredDatasetWithNames(Height, Width, 0, len(devices) * 10, 1)
        loader = DataLoader(dataset, len(devices), max_buffered_batches=0, mesh=mesh, axis_resources=None)

        batches = list(loader)
        for batch in batches:
            check_sharded_consistency(batch, check_disjoint_indices_are_different=True)

        assert len(batches) == 10


@skip_if_not_enough_devices(2)
def test_structured_batches_model_axis_1_non_divisible_batch_size():
    with use_test_mesh(tensor_parallelism=1) as mesh, haliax.axis_mapping({"batch": ResourceAxis.DATA}):
        Height = Axis("Height", 16)
        Width = Axis("Width", 16)
        dataset = StructuredDatasetWithNames(Height, Width, 0, 10, 1)
        loader = DataLoader(
            dataset, 1, max_buffered_batches=0, mesh=mesh, axis_resources=None, allow_nondivisible_batch_size=True
        )

        batches = list(loader)
        for batch in batches:
            check_sharded_consistency(batch, check_disjoint_indices_are_different=False)

        # check that it crashes if allow_non_divisible_batch_size is False
        with pytest.raises(ValueError):
            DataLoader(
                dataset, 1, max_buffered_batches=0, mesh=mesh, axis_resources=None, allow_nondivisible_batch_size=False
            )

        assert len(batches) == 10


@skip_if_not_enough_devices(2)
def test_structured_batches_model_axis_2_with_names():
    devices = jax.devices()
    model_axis_size = 2

    with use_test_mesh(tensor_parallelism=model_axis_size) as mesh, haliax.axis_mapping({"batch": ResourceAxis.DATA}):
        Height = Axis("Height", 16)
        Width = Axis("Width", 16)
        dataset = StructuredDatasetWithNames(Height, Width, 0, 256, 1)
        loader = DataLoader(dataset, len(devices), max_buffered_batches=10, mesh=mesh, axis_resources=None)

        batches = list(loader)
        for batch in batches:
            check_sharded_consistency(batch, check_disjoint_indices_are_different=True)


@skip_if_not_enough_devices(4)
def test_structured_batches_model_axis_2_subsharded():
    """This tests data loading if individual datums are sharded too"""
    devices = jax.devices()
    model_axis_size = 2

    Height = Axis("Height", 16)
    Width = Axis("Width", 16)
    with (
        use_test_mesh(tensor_parallelism=model_axis_size) as mesh,
        haliax.axis_mapping({"batch": ResourceAxis.DATA, Height.name: ResourceAxis.MODEL}),
    ):
        dataset = StructuredDatasetWithNames(Height, Width, 0, 256, 1)
        loader = DataLoader(dataset, len(devices), max_buffered_batches=10, mesh=mesh, axis_resources=None)

        for batch in iter(loader):
            check_sharded_consistency(batch, check_disjoint_indices_are_different=True)


@pytest.mark.parametrize("model_axis_size", [1, 2])
def test_loader_with_batch_scheduler(model_axis_size):
    schedule = [ScheduleStep(start=0, value=8), ScheduleStep(start=10, value=16), ScheduleStep(start=20, value=32)]

    if len(jax.devices()) % model_axis_size != 0:
        pytest.skip("This test requires the number of devices to divide model_axis_size")

    if 32 % (len(jax.devices()) // model_axis_size) != 0:
        pytest.skip("This test requires the number of devices to divide 32")

    with use_test_mesh(tensor_parallelism=model_axis_size) as mesh, haliax.axis_mapping({"batch": ResourceAxis.DATA}):
        seq_len = 128
        cache = _small_dataset(seq_len, num_sequences=1000)
        loader = DataLoader(
            cache, schedule, max_buffered_batches=10, mesh=mesh, axis_resources=None, pad_final_batch=False
        )

        for step, batch in enumerate(loader):
            if step < 10:
                assert len(batch) == 8
            elif step < 20:
                assert len(batch) == 16
            else:
                assert len(batch) == 32, f"step: {step} len: {len(batch)}"

        # total steps: 10 * 8 + 10 * 16 = 240, (1000 - 240) // 32 = 23
        assert step == 20 + 22


@pytest.mark.parametrize("model_axis_size", [1, 2])
def test_padded_final_batch(model_axis_size):
    schedule = [ScheduleStep(start=0, value=8), ScheduleStep(start=10, value=16), ScheduleStep(start=20, value=32)]

    if len(jax.devices()) % model_axis_size != 0:
        pytest.skip("This test requires the number of devices to divide model_axis_size")

    if 32 % (len(jax.devices()) // model_axis_size) != 0:
        pytest.skip("This test requires the number of devices to divide 32")

    with use_test_mesh(tensor_parallelism=model_axis_size) as mesh, haliax.axis_mapping({"batch": ResourceAxis.DATA}):
        seq_len = 128
        cache = _small_dataset(seq_len, num_sequences=1007)
        loader = DataLoader(
            cache, schedule, max_buffered_batches=10, mesh=mesh, axis_resources=None, pad_final_batch=True
        )

        for step, batch in enumerate(loader):
            if step < 10:
                assert len(batch) == 8
            elif step < 20:
                assert len(batch) == 16
            else:
                assert len(batch) == 32

        # total steps: 10 * 8 + 10 * 16 = 240, (1007 - 240) // 32 = 23
        assert step == 20 + 23

        # last batch should be padded
        assert len(batch) == 32
        # ensure all the padded examples are all 0's
        num_padding = 32 - (1007 - 240) % 32
        assert np.all(batch[-num_padding:] == 0)
