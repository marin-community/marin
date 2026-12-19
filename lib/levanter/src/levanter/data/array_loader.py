# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import dataclasses
import logging
import time
import warnings
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Generic, TypeVar

import jax
import numpy as np
from jax.sharding import NamedSharding
from optax.tree_utils import tree_zeros_like


from levanter.data.dataset import AsyncDataset
from levanter.schedule import BatchSchedule, IntSchedule
from levanter.utils.background_iterable import BackgroundIterator
from levanter.utils.mesh import local_cpu_mesh
from levanter.utils.thread_utils import AsyncIteratorWrapper, blocking_wait

Ex = TypeVar("Ex")

_TensorSliceIndex = tuple[slice, ...]
logger = logging.getLogger(__name__)


# NOTE: In general there are a lot of different indices flying around. Here's a quick guide:
# - `step` or `batch_number` or `bn` is the training step or batch number
# - `global` indices refer to the index into the datastore
# - `local` indices refer to the index into the batch. These start at 0 for every batch and go up to the batch size.

# That is, for each batch, we have:
# global_offset = global_offset_at_step(bn)
# batch_size = batch_size_at_step(bn)
# local_data_to_global_map = {i: global_offset + i for i in range(batch_size)}

# But note that we only load the data we need for our local devices, so we only load a subset of the data for each batch.


@dataclass
class _Batch(Generic[Ex]):
    index: int
    global_data_offset: int
    global_size: int
    data_by_local_index: dict[int, Ex]


class ArrayDataLoader(Iterable[Ex]):
    """Load local examples into global JAX arrays sharded along the leading batch dimension.

    A batch size schedule controls dataset offsets, including when resuming from a step.
    Set max_buffered_batches to zero for on-demand loading or None for unbounded prefetch.
    """

    def __init__(
        self,
        data: AsyncDataset[Ex],
        batch_size: int | IntSchedule,
        *,
        batch_sharding: NamedSharding,
        max_buffered_batches: int | None = 64,
        fetch_batch_size: int = 32,
        pad_final_batch: bool = True,
        allow_nondivisible_batch_size: bool = False,
    ):
        if fetch_batch_size < 1:
            raise ValueError("fetch_batch_size must be at least 1")

        self.max_buffered_batches = max_buffered_batches
        self.fetch_batch_size = fetch_batch_size
        self.data_store = data
        self.scheduler = BatchSchedule(batch_size)
        self.mesh = batch_sharding.mesh
        self._batch_sharding = batch_sharding
        if len(batch_sharding.spec) > 1:
            raise ValueError("Only the leading example dimension can be sharded")
        self._data_axis_size = self.mesh.size // batch_sharding.shard_shape((self.mesh.size,))[0]

        self._allow_non_divisible_batch_size = allow_nondivisible_batch_size
        self._pad_final_batch = pad_final_batch

        with local_cpu_mesh():
            # It's important that all data loading happens CPU side. We might relax this one day.
            if self.data_store.is_finite():
                current_len = blocking_wait(self.data_store.async_len())
                if current_len <= 0:
                    raise ValueError(
                        "AsyncDataset is finite but has length 0. DataLoader cannot be initialized on an empty "
                        "finite dataset."
                    )

        if not self._allow_non_divisible_batch_size:
            self._check_batch_size_divisibility()

    def _check_batch_size_divisibility(self):
        for size in self.scheduler.unique_batch_sizes():
            if size % self._data_axis_size != 0:
                raise ValueError(
                    f"Batch size {size} is not divisible by data axis size {self._data_axis_size}. "
                    "This will lead to incorrect sharding. Set allow_non_divisible_batch_size=True to allow this."
                )

    def local_data_indices_by_device_for_step(self, step: int) -> dict[jax.Device, range]:
        """

        Returns the 0-based indices of the data that should be loaded by each device for a given step.

        That is, if we are on step i with a fixed batch size of b, then device d should load the data at indices
        [step * bs + (d * local_bs), step * bs + ((d + 1) * local_bs) ) where local_bs is the number of data points
        that device d should load.

        In the case where the batch size is not divisible by the number of devices, the last device(s) will
        have fewer specified indices. The caller is responsible for handling this case.
        """
        batch_size = self.scheduler.batch_size_at_step(step)
        local_indices = self.compute_local_device_indices_for_bs(batch_size)

        return local_indices

    def rounded_batch_size_at_step(self, step: int) -> int:
        return self._round_batch_size(self.scheduler.batch_size_at_step(step))

    def _batch_template(self, example: Ex, size: int):
        return jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct((size, *leaf.shape), leaf.dtype, sharding=self._batch_sharding),
            example,
        )

    def _round_batch_size(self, size: int) -> int:
        if size % self._data_axis_size == 0:
            return size

        if not self._allow_non_divisible_batch_size and not self._pad_final_batch:
            raise ValueError(f"Batch size {size} is not divisible by data axis size {self._data_axis_size}")

        out = _round_to_nearest_multiple(size, self._data_axis_size)

        warnings.warn(
            f"Padding batch size {size} to {out} to be divisible by data axis size {self._data_axis_size}."
            f"\n This results in a per-device batch size of {out // self._data_axis_size}. (Extra data is zeros.)"
        )

        return out

    @lru_cache
    def compute_local_device_indices_for_bs(self, bs) -> dict[jax.Device, range]:
        """Return the local indices for each device for a given batch size and sharding."""
        rounded_bs = self._round_batch_size(bs)
        local_indices_map = self._batch_sharding.addressable_devices_indices_map((rounded_bs,))
        # we just want all the indices
        local_device_indices: dict[jax.Device, range] = {
            device: range(*idx[0].indices(rounded_bs)) for device, idx in local_indices_map.items() if idx is not None
        }
        local_device_indices_clipped = {
            device: range(max(0, r.start), min(rounded_bs, r.stop)) for device, r in local_device_indices.items()
        }
        return local_device_indices_clipped

    def __iter__(self):
        return self.iter_from_step(None)

    def iter_from_step(self, start_from_batch: int | None = None):
        # sometimes we pass in an array for the start_from_batch, so we need to check for that
        start_from_batch = int(start_from_batch) if start_from_batch is not None else None
        return DataLoaderIterator(self, start_from_batch=start_from_batch)

    def has_len(self):
        return self.data_store.is_finite()

    def __len__(self):
        if not self.has_len():
            raise ValueError("DataLoader has no length")
        total_length = blocking_wait(self.data_store.async_len())
        step = self.scheduler.find_step_containing_offset(total_length) + 1
        return step


class DataLoaderIterator(Iterator[Ex]):
    def __init__(self, data_loader: ArrayDataLoader[Ex], start_from_batch: int | None = None):
        self.dl = data_loader
        self._start_from_batch = start_from_batch
        buffered_batches = self.dl.max_buffered_batches
        self._batches: AsyncIteratorWrapper | BackgroundIterator[Ex] | None
        if buffered_batches is not None and buffered_batches <= 0:
            self._batches = AsyncIteratorWrapper(self._produce_batches())
        else:
            self._batches = _JaxCpuBackgroundIterator(self._produce_batches, max_capacity=buffered_batches)

    def __next__(self):
        if self._batches is None:
            raise StopIteration
        time_start = time.time()
        batch = next(self._batches)
        elapsed = time.time() - time_start
        if elapsed > 0.5:
            qsize = self._batches.qsize() if isinstance(self._batches, BackgroundIterator) else "N/A"
            logger.warning(
                "Data loader stalled %.3fs. queue_size=%s fetch_batch_size=%d max_buffered=%s",
                elapsed,
                qsize,
                self.dl.fetch_batch_size,
                self.dl.max_buffered_batches,
            )
        return batch

    def __del__(self):
        if hasattr(self, "_batches"):
            self.close()

    def close(self) -> None:
        """Stop batch production and release prefetched batches before returning."""
        batches = self._batches
        if batches is None:
            return
        self._batches = None
        if isinstance(batches, BackgroundIterator):
            batches.stop()
        else:
            batches.close()

    async def _produce_batches(self):
        with local_cpu_mesh():
            batch_number = self._start_from_batch or 0
            done = False
            while not done:
                target_next_batch_number = batch_number + self.dl.fetch_batch_size
                max_achievable_batch_number, final_batch_size = await self._dataset_get_available_batch_number(
                    target_next_batch_number
                )

                assert batch_number <= max_achievable_batch_number <= target_next_batch_number

                if max_achievable_batch_number < target_next_batch_number:
                    done = True

                next_batch_numbers = list(
                    range(batch_number, min(target_next_batch_number, max_achievable_batch_number))
                )

                if len(next_batch_numbers) == 0:
                    logger.debug(f"Breaking because no more data available at batch number {batch_number}")
                    break

                batches = [
                    _Batch(
                        bn,
                        self.dl.scheduler.global_data_offset_by_step(bn),
                        self.dl.scheduler.batch_size_at_step(bn),
                        {},
                    )
                    for bn in next_batch_numbers
                ]

                if final_batch_size is not None:
                    batches[-1] = dataclasses.replace(batches[-1], global_size=final_batch_size)

                batch_of_batches: list[_Batch[Ex]] = await self._do_retrieve_batch_of_batches(batches)

                for batch in batch_of_batches:
                    batch = self._batchify_local_data(batch)
                    yield batch

                batch_number = next_batch_numbers[-1] + 1

            logger.debug(f"DataLoaderIterator finished at batch number {batch_number}")

    async def _dataset_get_available_batch_number(self, target_max_batch_number: int) -> tuple[int, int | None]:
        """
        Check if the data store has enough data to support the given batch number.
        For finite datasets, this returns the highest reachable batch.

        Returns:
            int: The batch number that the data store has data for.
            int | None: The size of the final batch if the final batch is partial and needs to be padded.
        """
        if self.dl.data_store.is_finite():
            next_end = self.dl.scheduler.global_data_offset_by_step(target_max_batch_number)
            available_len = await self.dl.data_store.async_len()

            at_the_end = available_len < next_end

            if available_len < next_end:
                target_max_batch_number = self.dl.scheduler.find_step_containing_offset(available_len)
                next_end = self.dl.scheduler.global_data_offset_by_step(target_max_batch_number)
                logger.debug(f"Data store exhausted after {target_max_batch_number} batches.")

            # if we are padding the final batch, we want to see if there is data past the end of the last batch
            if at_the_end and self.dl._pad_final_batch:
                if available_len > next_end:
                    partial_batch_size = available_len - next_end
                    logger.debug(f"Partial batch size: {partial_batch_size}")
                    return target_max_batch_number + 1, partial_batch_size
                else:
                    # exact match
                    return target_max_batch_number, None

        return target_max_batch_number, None

    def _batchify_local_data(self, batch: _Batch[Ex]) -> Ex:
        """
        Stacks the individual examples (pytrees) into a single example (pytree) with the batch axis added
        and creates a global array for each leaf of the example.
        """
        cache: dict[tuple[int, int], list[np.ndarray]] = {}
        padded_batch_size = self.dl.rounded_batch_size_at_step(batch.index)

        # Tagged evaluation may switch example types between batches.
        example = next(iter(batch.data_by_local_index.values()))
        example_tree = jax.tree.structure(example)
        padding = tree_zeros_like(example) if batch.global_size < padded_batch_size else None

        def get_local_batch(begin: int, end: int) -> list[np.ndarray]:
            if (begin, end) in cache:
                return cache[(begin, end)]

            local_data = []
            for i in range(begin, end):
                try:
                    local_data.append(batch.data_by_local_index[i])
                except KeyError:
                    assert i >= batch.global_size and padding is not None
                    local_data.append(padding)

            leaves = [example_tree.flatten_up_to(item) for item in local_data]
            batch_leaves = [np.stack(column) for column in zip(*leaves, strict=True)]
            cache[(begin, end)] = batch_leaves
            return batch_leaves

        def make_global_array(leaf_index: int, template: jax.ShapeDtypeStruct):
            def get_data(indices: _TensorSliceIndex):
                begin, end, stride = indices[0].indices(padded_batch_size)
                if stride != 1:
                    raise ValueError("Stride must be 1")
                return get_local_batch(begin, end)[leaf_index][(slice(None), *indices[1:])]

            return jax.make_array_from_callback(template.shape, template.sharding, get_data)

        templates, structure = jax.tree.flatten(self.dl._batch_template(example, padded_batch_size))
        return structure.unflatten([make_global_array(i, template) for i, template in enumerate(templates)])

    async def _do_retrieve_batch_of_batches(self, batch_specs: list[_Batch[None]]) -> list[_Batch[Ex]]:
        """
        Retrieve the data for a batch of batches.

        - For each batch number, we get the mapping from our local devices to the indices in the data store that we need
          to load.
        - We then load the data for all the devices for all the batch numbers.
        - we then return each batch as a dictionary from device to the data for that device.
        """
        global_indices_for_each_batch = []

        for batch in batch_specs:
            global_offset = batch.global_data_offset
            local_indices_for_device = self.dl.local_data_indices_by_device_for_step(batch.index)

            distinct_local_indices_this_batch = set()
            for indices in local_indices_for_device.values():
                for local_index in indices:
                    if local_index >= batch.global_size:
                        assert self.dl._pad_final_batch or self.dl._allow_non_divisible_batch_size
                        continue

                    distinct_local_indices_this_batch.add(local_index)

            if not distinct_local_indices_this_batch:
                # A host with only padding still needs the current batch’s structure.
                distinct_local_indices_this_batch.add(0)
            global_indices_for_this_batch = [global_offset + i for i in distinct_local_indices_this_batch]
            global_indices_for_each_batch.append(global_indices_for_this_batch)

        # flattened view so we can load all the data at once
        indices_for_this_batch_of_batches: list[int] = [
            i for indices in global_indices_for_each_batch for i in indices
        ]
        individual_datums = await self.run_and_report_slowness(
            self.dl.data_store.get_batch(indices_for_this_batch_of_batches),
            f"Waiting for {len(indices_for_this_batch_of_batches)} items.",
        )

        # unflatten
        global_map: dict[int, Ex] = {}
        for i, datum in enumerate(individual_datums):
            global_map[indices_for_this_batch_of_batches[i]] = datum

        out: list[_Batch[Ex]] = []

        for batch, global_indices_batch in zip(batch_specs, global_indices_for_each_batch, strict=False):
            local_index_to_example = {}
            for global_index in global_indices_batch:
                local_index = global_index - batch.global_data_offset
                local_index_to_example[local_index] = global_map[global_index]

            out.append(dataclasses.replace(batch, data_by_local_index=local_index_to_example))  # type: ignore

        return out

    async def run_and_report_slowness(self, coro, description: str):
        threshold = 10.0
        task = asyncio.create_task(coro)

        async def watchdog():
            total = 0.0

            while not task.done():
                await asyncio.sleep(threshold)
                total += threshold
                if not task.done():
                    logging.warning(f"Data loading is taking a long time: {total:.1f} seconds. {description}")

        watchdog_task = asyncio.create_task(watchdog())

        try:
            result = await task
            return result
        finally:
            watchdog_task.cancel()


class _JaxCpuBackgroundIterator(BackgroundIterator[Ex]):
    """
    We want the thread to only use the CPU device.
    """

    def __init__(self, producer_fn: Callable[[], Iterator[Ex] | AsyncIterator[Ex]], max_capacity: int | None):
        super().__init__(producer_fn, max_capacity)

    def _fill_queue_with_batches(self):
        with local_cpu_mesh():
            super()._fill_queue_with_batches()


def _round_to_nearest_multiple(x: int, multiple: int) -> int:
    return ((x + multiple - 1) // multiple) * multiple
