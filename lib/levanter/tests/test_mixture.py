# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from typing import Sequence

import jax
import numpy as np
import pytest

from levanter.data.dataset import ListAsyncDataset, PermutationDataset
from levanter.data.mixture import MixtureDataset
from levanter.data.dataset import AsyncDataset
from levanter.data.mixture import ConcatDataset, StopStrategy, rescale_mixture_schedule_for_batch_schedule
from levanter.schedule import BatchSchedule, ScheduleStep


def datasets():
    ds1 = ListAsyncDataset([1, 2, 3, 4, 5])
    ds2 = ListAsyncDataset([10, 20, 30, 40, 50])
    ds3 = ListAsyncDataset([100, 200, 300, 400, 500])
    return {"ds1": ds1, "ds2": ds2, "ds3": ds3}


def weights():
    return {"ds1": 0.5, "ds2": 0.3, "ds3": 0.2}


def block_size():
    return 10


def key():
    return jax.random.PRNGKey(42)


@pytest.mark.parametrize(
    "stage_weights",
    [
        {"present": 0.5, "missing": 0.5},
        [(0, {"present": 1.0}), (10, {"present": 0.5, "missing": 0.5})],
    ],
    ids=["initial", "later-stage"],
)
def test_missing_weighted_source_raises_instead_of_dropping_its_samples(stage_weights):
    with pytest.raises(ValueError, match="Weighted datasets are missing.*missing"):
        MixtureDataset({"present": ListAsyncDataset([1, 2, 3])}, stage_weights, 10, key=key())


@pytest.mark.asyncio
async def test_integer_allocation_does_not_repeat_or_omit_examples():
    block_size = 64_000
    split = 1001
    sources = {
        "small": ListAsyncDataset(list(range(split))),
        "large": ListAsyncDataset(list(range(split, block_size))),
    }
    mixture = MixtureDataset(
        sources,
        {"small": split / block_size, "large": (block_size - split) / block_size},
        block_size,
        key=key(),
        randomize_blocks=False,
    )
    samples = await mixture.get_batch(list(range(block_size)))
    assert sorted(samples) == list(range(block_size))


class InfiniteCounterDataset(AsyncDataset[int]):
    async def async_len(self) -> int:
        raise ValueError("Infinite dataset has no length")

    def is_finite(self) -> bool:
        return False

    async def get_batch(self, indices: Sequence[int]) -> Sequence[int]:
        return [1000 + idx for idx in indices]


@pytest.mark.asyncio
async def test_mixture_dataset_getitem():
    mixture_ds = MixtureDataset(datasets(), weights(), 10, key=key(), randomize_blocks=False)

    item = await mixture_ds.getitem_async(0)
    assert item in [1, 10, 100], f"Unexpected item: {item}"


@pytest.mark.asyncio
async def test_mixture_dataset_get_batch():
    mixture_ds = MixtureDataset(datasets(), weights(), 10, key=key(), randomize_blocks=False)

    batch = await mixture_ds.get_batch([0, 1, 2])
    assert len(batch) == 3
    assert all(item in [1, 2, 3, 10, 20, 30, 100, 200, 300] for item in batch)


@pytest.mark.asyncio
async def test_mixture_dataset_block_assignments():
    mixture_ds = MixtureDataset(datasets(), weights(), 10, key=key())

    block_assignment = mixture_ds._get_block(0)
    assert block_assignment is not None
    assert len(block_assignment) == 10


@pytest.mark.asyncio
async def test_mixture_dataset_stop_strategy_first():
    mixture_ds = MixtureDataset(
        datasets(),
        weights(),
        10,
        key=key(),
        randomize_blocks=False,
        stop_strategy=StopStrategy.FIRST_STOP_STRATEGY,
    )

    assert mixture_ds.is_finite()
    assert await mixture_ds.async_len() == 5
    assert await mixture_ds.get_batch([0, 1, 2, 3, 4]) == [1, 2, 3, 4, 5]


@pytest.mark.asyncio
async def test_mixture_dataset_stop_strategy_all():
    mixture_ds = MixtureDataset(
        datasets(),
        weights(),
        10,
        key=key(),
        randomize_blocks=False,
        stop_strategy=StopStrategy.ALL_STOP_STRATEGY,
    )

    assert mixture_ds.is_finite()
    assert await mixture_ds.async_len() == 29
    assert await mixture_ds.getitem_async(10) == 1  # wraparound of ds1
    assert await mixture_ds.getitem_async(28) == 500


@pytest.mark.asyncio
async def test_mixture_dataset_all_strategy_can_exhaust_before_tail_stage():
    staged_weights = [(0, {"ds1": 0.5, "ds2": 0.5}), (20, {"ds1": 1.0, "ds2": 0.0})]
    dses = {"ds1": ListAsyncDataset([1, 2, 3, 4, 5]), "ds2": ListAsyncDataset([10, 20, 30, 40, 50])}
    mixture_ds = MixtureDataset(
        dses,
        staged_weights,
        10,
        key=key(),
        randomize_blocks=False,
        stop_strategy=StopStrategy.ALL_STOP_STRATEGY,
    )

    assert mixture_ds.is_finite()
    assert await mixture_ds.async_len() == 10


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(8))
async def test_first_strategy_length_stays_inside_shuffled_final_block(seed):
    # The final block holds samples 8..11 of a 10-sample source; shuffling can put 10 or 11 before 9.
    source = list(range(10))
    mixture_ds = MixtureDataset(
        {"ds": ListAsyncDataset(source)},
        {"ds": 1.0},
        4,
        key=jax.random.PRNGKey(seed),
        stop_strategy=StopStrategy.FIRST_STOP_STRATEGY,
    )

    batch = await mixture_ds.get_batch(list(range(await mixture_ds.async_len())))

    assert len(set(batch)) == len(batch)
    assert set(range(8)) <= set(batch) <= set(source)


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(8))
async def test_all_strategy_serves_every_sample_of_shuffled_final_block(seed):
    sources = {"ds1": list(range(10)), "ds2": [100, 101, 102]}
    mixture_ds = MixtureDataset(
        {name: ListAsyncDataset(values) for name, values in sources.items()},
        {"ds1": 0.75, "ds2": 0.25},
        4,
        key=jax.random.PRNGKey(seed),
        stop_strategy=StopStrategy.ALL_STOP_STRATEGY,
    )

    batch = await mixture_ds.get_batch(list(range(await mixture_ds.async_len())))

    assert set(batch) == set(sources["ds1"]) | set(sources["ds2"])


@pytest.mark.asyncio
async def test_mixture_dataset_first_strategy_exhausts_before_tail_stage():
    staged_weights = [(0, {"finite": 1.0, "infinite": 0.0}), (10, {"finite": 0.0, "infinite": 1.0})]
    dses = {"finite": ListAsyncDataset([1, 2, 3, 4, 5]), "infinite": InfiniteCounterDataset()}
    mixture_ds = MixtureDataset(
        dses,
        staged_weights,
        10,
        key=key(),
        randomize_blocks=False,
        stop_strategy=StopStrategy.FIRST_STOP_STRATEGY,
    )

    assert mixture_ds.is_finite()
    assert await mixture_ds.async_len() == 5
    assert await mixture_ds.get_batch([0, 1, 2, 3, 4]) == [1, 2, 3, 4, 5]


@pytest.mark.asyncio
async def test_mixture_dataset_stop_strategy_restart():
    mixture_ds = MixtureDataset(
        datasets(), weights(), block_size=10, key=key(), stop_strategy=StopStrategy.RESTART_STRATEGY
    )

    with pytest.raises(ValueError):
        await mixture_ds.async_len()


@pytest.mark.asyncio
async def test_mixture_dataset_simulated_data_size():
    weights = {"ds1": 1 / 3, "ds2": 1 / 3, "ds3": 1 / 3}
    mixture_ds = MixtureDataset(
        {name: dataset.slice_dataset(end_index=1) for name, dataset in datasets().items()},
        weights,
        block_size=10,
        key=key(),
        randomize_blocks=False,
        stop_strategy=StopStrategy.RESTART_STRATEGY,
    )
    for _ in range(10):
        batch = await mixture_ds.get_batch([0, 1, 2])
        assert len(batch) == 3
        assert all(item in [1, 10, 100] for item in batch)

    mixture_ds = MixtureDataset(
        {name: dataset.slice_dataset(end_index=2) for name, dataset in datasets().items()},
        weights,
        block_size=10,
        key=key(),
        randomize_blocks=False,
        stop_strategy=StopStrategy.RESTART_STRATEGY,
    )
    for _ in range(10):
        batch = await mixture_ds.get_batch([0, 1, 2])
        assert len(batch) == 3
        assert all(item in [1, 2, 10, 20, 100, 200] for item in batch)


@pytest.mark.asyncio
async def test_mixture_dataset_normalized_weights():
    weights = {"ds1": 0, "ds2": 0.5, "ds3": 0.5}
    mixture_ds = MixtureDataset(datasets(), weights, block_size=10, key=key(), randomize_blocks=False)

    batch = await mixture_ds.get_batch([0, 1, 2])
    assert len(batch) == 3
    assert all(item in [10, 20, 30, 100, 200, 300] for item in batch)


@pytest.mark.asyncio
async def test_mixture_dataset_unpermuted_ids():
    mixture_ds = MixtureDataset(datasets(), weights(), block_size=10, key=key())

    unpermuted_ids = mixture_ds._compute_unpermuted_ids(
        mixture_ds._compute_expected_counts_per_block(weights(), block_size())
    )
    assert len(unpermuted_ids) == 10
    assert unpermuted_ids[0] >> 32 in range(3)  # Ensure the dataset ID is valid


@pytest.mark.asyncio
async def test_mixture_dataset_remap_indices():
    dses = datasets()
    mixture_ds = MixtureDataset(dses, weights(), block_size=10, key=key())

    remapped_indices = await mixture_ds._remap_indices(dses["ds1"], [0, 1, 2])
    assert len(remapped_indices) == 3
    assert remapped_indices == [0, 1, 2]

    # check wrap around
    len_ds1 = await dses["ds1"].async_len()
    remapped_indices = await mixture_ds._remap_indices(dses["ds1"], [len_ds1 - 1, len_ds1, len_ds1 + 1])
    assert len(remapped_indices) == 3

    assert remapped_indices == [len_ds1 - 1, 0, 1]


@pytest.mark.asyncio
async def test_mixture_dataset_restart_rejects_empty_finite_dataset():
    dses = {"empty": ListAsyncDataset([]), "full": ListAsyncDataset([10, 20, 30])}
    mixture_ds = MixtureDataset(
        dses,
        {"empty": 0.5, "full": 0.5},
        block_size=4,
        key=key(),
        randomize_blocks=False,
        stop_strategy=StopStrategy.RESTART_STRATEGY,
    )

    with pytest.raises(ValueError, match="empty finite dataset"):
        await mixture_ds.get_batch([0])


@pytest.mark.parametrize(
    "start_offsets",
    [{"ds1": 1, "ds2": 2}, {"ds1": 1, "ds2": 2, "ds3": 3, "typo": 4}],
    ids=["missing", "extra"],
)
def test_mixture_dataset_start_offsets_must_name_exactly_the_active_datasets(start_offsets):
    with pytest.raises(ValueError, match="start_offsets must name exactly"):
        MixtureDataset(datasets(), weights(), block_size(), key=key(), start_offsets=start_offsets)


@pytest.mark.asyncio
async def test_mixture_dataset_respects_weights():
    w = weights()
    mixture_ds = MixtureDataset(datasets(), w, block_size(), key=key())

    # Check that the dataset respects the weights
    num_samples = 1000
    samples = await mixture_ds.get_batch(list(range(num_samples)))

    counts = {"ds1": 0, "ds2": 0, "ds3": 0}
    for sample in samples:
        if sample < 10:
            counts["ds1"] += 1
        elif sample < 100:
            counts["ds2"] += 1
        else:
            counts["ds3"] += 1

    for dataset, count in counts.items():
        assert abs(count / num_samples - w[dataset]) < 0.1, f"Dataset {dataset} has unexpected weight"


@pytest.mark.asyncio
async def test_mixture_dataset_randomizes_blocks():
    mixture_ds = MixtureDataset(datasets(), weights(), block_size=10, key=key())

    block_assignment_1 = mixture_ds._get_block(0)
    block_assignment_2 = mixture_ds._get_block(0)

    assert np.all(block_assignment_1 == block_assignment_2), "Block assignments should be randomized"

    block_assignment_3 = mixture_ds._get_block(1)
    assert not np.all(block_assignment_1 == block_assignment_3), "Block assignments should be randomized"


@pytest.mark.asyncio
async def test_mixture_dataset_samples_all_elements():
    mixture_ds = MixtureDataset(datasets(), weights(), block_size=10, key=key())

    num_samples = 1000
    samples = await mixture_ds.get_batch(list(range(num_samples)))

    assert len(samples) == num_samples
    assert set(samples) == {1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 100, 200, 300, 400, 500}


def test_rescale_mixture_schedule_for_batch_schedule():
    mixture_schedule = [(0, {"ds1": 0.5, "ds2": 0.5}), (10, {"ds1": 0.2, "ds2": 0.8})]
    batch_schedule = BatchSchedule([ScheduleStep(start=0, value=10), ScheduleStep(start=5, value=20)])

    rescaled_schedule = rescale_mixture_schedule_for_batch_schedule(mixture_schedule, batch_schedule)

    expected_schedule = [(0, {"ds1": 0.5, "ds2": 0.5}), (150, {"ds1": 0.2, "ds2": 0.8})]
    assert rescaled_schedule == expected_schedule

    # double check changing on the cusp
    batch_schedule = BatchSchedule([ScheduleStep(start=0, value=10), ScheduleStep(start=10, value=20)])

    rescaled_schedule = rescale_mixture_schedule_for_batch_schedule(mixture_schedule, batch_schedule)

    expected_schedule = [(0, {"ds1": 0.5, "ds2": 0.5}), (100, {"ds1": 0.2, "ds2": 0.8})]

    assert rescaled_schedule == expected_schedule


def test_rescale_mixture_schedule_counts_from_the_start_step():
    mixture_schedule = [(0, {"ds1": 0.5, "ds2": 0.5}), (3, {"ds1": 0.2, "ds2": 0.8})]
    batch_schedule = BatchSchedule([ScheduleStep(start=0, value=10), ScheduleStep(start=5, value=20)])

    rescaled_schedule = rescale_mixture_schedule_for_batch_schedule(mixture_schedule, batch_schedule, start_step=4)

    # The run starts at offset 40; stage step 3 is step 7, at offset 5 * 10 + 2 * 20 = 90.
    assert rescaled_schedule == [(0, {"ds1": 0.5, "ds2": 0.5}), (50, {"ds1": 0.2, "ds2": 0.8})]


# --- ConcatDataset tests ---


@pytest.mark.asyncio
async def test_concat_dataset_getitem_consistent_with_get_batch():
    ds1 = ListAsyncDataset([1, 2, 3])
    ds2 = ListAsyncDataset([10, 20])
    concat = ConcatDataset({"a": ds1, "b": ds2})
    batch = await concat.get_batch([0, 1, 2, 3, 4])
    for i in range(5):
        assert await concat.getitem_async(i) == batch[i]


@pytest.mark.asyncio
async def test_concat_with_permutation_is_a_permutation():
    """Every index maps to a unique element — no duplicates, no missing."""
    ds1 = ListAsyncDataset(list(range(50)))
    ds2 = ListAsyncDataset(list(range(50, 100)))
    concat = ConcatDataset({"a": ds1, "b": ds2})
    shuffled = PermutationDataset(concat, key=key())
    total = await shuffled.async_len()
    batch = await shuffled.get_batch(list(range(total)))
    assert sorted(batch) == list(range(100))


@pytest.mark.asyncio
async def test_concat_with_permutation_nests_in_mixture_dataset():
    """ConcatDataset + PermutationDataset can be used as a MixtureDataset component."""
    ds1 = ListAsyncDataset(list(range(10)))
    ds2 = ListAsyncDataset(list(range(10, 20)))
    concat = ConcatDataset({"a": ds1, "b": ds2})
    shuffled = PermutationDataset(concat, key=key())

    ds3 = ListAsyncDataset(list(range(100, 110)))
    mixture = MixtureDataset(
        {"flat": shuffled, "other": ds3},
        {"flat": 0.5, "other": 0.5},
        block_size=10,
        key=key(),
        randomize_blocks=False,
    )

    batch = await mixture.get_batch(list(range(20)))
    assert len(batch) == 20
    all_values = set(range(20)) | set(range(100, 110))
    assert all(item in all_values for item in batch)
