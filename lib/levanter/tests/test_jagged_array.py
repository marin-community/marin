# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import math
import tempfile

import fsspec
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import rigging.filesystem.cross_region as cross_region
from rigging.filesystem.cross_region import TransferBudget, TransferBudgetExceeded
from rigging.filesystem.storage_path import StoragePath

import levanter.store.jagged_array as jagged_array
from levanter.store.jagged_array import JaggedArrayStore, PreparedBatch, _ts_open_async, charge_store_read_budget


def _reject_mkdirs(self) -> None:
    raise AssertionError(f"read-only open attempted to create {self}")


def test_cross_region_store_budget_retries_after_rejected_charge(tmp_path, monkeypatch):
    path = f"gs://marin-us-central2/{tmp_path.name}"
    memory_fs = fsspec.filesystem("memory")
    memory_fs.pipe(f"{tmp_path.name}/data", b"x" * 1000)
    budget = TransferBudget(limit_bytes=500)

    monkeypatch.delenv(cross_region.MARIN_CROSS_REGION_OVERRIDE_ENV, raising=False)
    monkeypatch.setattr(cross_region, "cached_marin_region", lambda: "us-central1")
    monkeypatch.setattr(
        cross_region,
        "_cached_bucket_location",
        lambda bucket: "us-central2" if bucket == "marin-us-central2" else None,
    )
    monkeypatch.setattr(cross_region, "_global_transfer_budget", budget)
    monkeypatch.setattr(jagged_array, "url_to_fs", lambda _: (memory_fs, tmp_path.name))

    with pytest.raises(TransferBudgetExceeded):
        charge_store_read_budget(path)
    assert budget.bytes_used == 0

    budget.reset(limit_bytes=2000)
    charge_store_read_budget(path)
    charge_store_read_budget(path)
    assert budget.bytes_used == 1000


def test_read_only_open_does_not_create_directories(tmp_path, monkeypatch):
    path = str(tmp_path / "store")
    writer = JaggedArrayStore.open(path, mode="w", item_rank=1, dtype=jnp.int32)
    writer.append(np.array([1, 2, 3], dtype=np.int32))

    monkeypatch.setattr(StoragePath, "mkdirs", _reject_mkdirs)
    reader = JaggedArrayStore.open(path, mode="r", item_rank=1, dtype=jnp.int32)

    np.testing.assert_array_equal(reader[0], np.array([1, 2, 3], dtype=np.int32))


@pytest.mark.asyncio
async def test_jagged_array_round_trips_empty_multidimensional_rows(tmp_path):
    path = str(tmp_path / "store")
    rows = [np.empty(shape, dtype=np.float32) for shape in [(0, 3, 4), (2, 0, 7), (2, 3, 0), (0, 0, 0)]]
    rows.append(np.arange(6, dtype=np.float32).reshape(1, 2, 3))
    writer = JaggedArrayStore.open(path, mode="w", item_rank=3, dtype=np.float32)
    writer.extend(rows[:2])
    await writer.extend_async(rows[2:])

    reader = await JaggedArrayStore.open_async(path, mode="r", item_rank=3, dtype=np.float32)
    indices = list(range(len(rows)))
    for actual in (await reader.get_batch(indices), reader.get_batch_sync(indices)):
        for expected, row in zip(rows, actual, strict=True):
            np.testing.assert_array_equal(row, expected)
    for index, expected in enumerate(rows):
        np.testing.assert_array_equal(reader[index], expected)
        np.testing.assert_array_equal(await reader.get_item_async(index), expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_metadata", [True, False])
async def test_repeated_row_zero_batches_preserve_every_complete_prefix(tmp_path, cache_metadata):
    rows = [np.asarray([10, 11, 12, 13, 14], np.int32), np.asarray([20, 21], np.int32)]
    writer = JaggedArrayStore.open(
        str(tmp_path / "store"), mode="w", item_rank=1, dtype=jnp.int32, cache_metadata=cache_metadata
    )
    writer.extend(rows)
    reader = JaggedArrayStore.open(
        str(tmp_path / "store"), mode="r", item_rank=1, dtype=jnp.int32, cache_metadata=cache_metadata
    )
    indices = [1, 0, 0, 1, 0]
    for batch in (reader.get_batch_sync(indices), await reader.get_batch(indices)):
        for index, actual in zip(indices, batch, strict=True):
            np.testing.assert_array_equal(actual, rows[index])


@pytest.mark.asyncio
async def test_read_only_open_async_does_not_create_directories(tmp_path, monkeypatch):
    path = str(tmp_path / "store")
    writer = JaggedArrayStore.open(path, mode="w", item_rank=1, dtype=jnp.int32)
    writer.append(np.array([1, 2, 3], dtype=np.int32))

    monkeypatch.setattr(StoragePath, "mkdirs", _reject_mkdirs)
    reader = await JaggedArrayStore.open_async(path, mode="r", item_rank=1, dtype=jnp.int32)

    np.testing.assert_array_equal(await reader.get_item_async(0), np.array([1, 2, 3], dtype=np.int32))


@pytest.mark.asyncio
async def test_read_only_open_async_missing_store_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        await JaggedArrayStore.open_async(str(tmp_path / "missing"), mode="r", item_rank=1, dtype=jnp.int32)


def test_write_open_creates_missing_parent_directories(tmp_path):
    path = tmp_path / "missing" / "nested" / "store"

    writer = JaggedArrayStore.open(str(path), mode="w", item_rank=1, dtype=jnp.int32)
    writer.append(np.array([1, 2, 3], dtype=np.int32))

    np.testing.assert_array_equal(writer[0], np.array([1, 2, 3], dtype=np.int32))


def test_write_open_validates_uri_before_creating_directories(monkeypatch):
    monkeypatch.setattr(StoragePath, "mkdirs", _reject_mkdirs)

    with pytest.raises(ValueError, match="Unsupported URI scheme"):
        JaggedArrayStore.open("mirror://cache/store", mode="w", item_rank=1, dtype=jnp.int32)


@pytest.mark.asyncio
async def test_write_open_async_validates_uri_before_creating_directories(monkeypatch):
    monkeypatch.setattr(StoragePath, "mkdirs", _reject_mkdirs)

    with pytest.raises(ValueError, match="Unsupported URI scheme"):
        await _ts_open_async("mirror://cache/store/data", jnp.int32, [0], mode="w")


@pytest.mark.parametrize("cache_metadata", [True, False])
def test_append_and_get(cache_metadata):
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = JaggedArrayStore.open(tmpdir, item_rank=2, dtype=jnp.float32, cache_metadata=cache_metadata)

        data1 = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        data2 = jnp.array([[5.0]])

        builder.append(data1)
        builder.append(data2)

        assert len(builder) == 2

        result1 = builder[0]
        assert jnp.all(result1 == data1)

        result2 = builder[1]
        assert jnp.all(result2 == data2)

        # result_slice = builder[0:2]
        # assert isinstance(result_slice, JaggedArray)


@pytest.mark.parametrize("cache_metadata", [True, False])
def test_extend_with_multiple(cache_metadata):
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = JaggedArrayStore.open(tmpdir, item_rank=2, dtype=jnp.float32, cache_metadata=cache_metadata)

        data1 = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        data2 = jnp.array([[5.0]])

        builder.extend([data1, data2])

        assert len(builder) == 2

        result1 = builder[0]
        assert jnp.all(result1 == data1)

        result2 = builder[1]
        assert jnp.all(result2 == data2)


@pytest.mark.parametrize("cache_metadata", [True, False])
def test_extend_with_prepared_batch(cache_metadata):
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = JaggedArrayStore.open(tmpdir, item_rank=2, dtype=jnp.float32, cache_metadata=cache_metadata)

        data1 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
        data2 = np.array([[5.0]], dtype=jnp.float32)
        prepared = PreparedBatch.from_batch([data1, data2])

        builder.extend(prepared)

        assert len(builder) == 2

        result1 = builder[0]
        assert jnp.all(result1 == data1)

        result2 = builder[1]
        assert jnp.all(result2 == data2)

        # extendd with more data
        data3 = jnp.array([[6.0, 7.0], [8.0, 9.0]])
        data4 = jnp.array([[10.0]])
        prepared2 = PreparedBatch.from_batch([data3, data4])

        builder.extend(prepared2)

        assert len(builder) == 4

        result3 = builder[2]
        assert jnp.all(result3 == data3)

        result4 = builder[3]
        assert jnp.all(result4 == data4)


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_metadata", [True, False])
async def test_extend_with_prepared_batch_async(cache_metadata):
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = JaggedArrayStore.open(tmpdir, item_rank=2, dtype=jnp.float32, cache_metadata=cache_metadata)

        data1 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
        data2 = np.array([[5.0]], dtype=jnp.float32)
        prepared = PreparedBatch.from_batch([data1, data2])

        await builder.extend_async(prepared)

        assert len(builder) == 2

        result1 = builder[0]
        assert jnp.all(result1 == data1)

        result2 = builder[1]
        assert jnp.all(result2 == data2)

        # extendd with more data
        data3 = jnp.array([[6.0, 7.0], [8.0, 9.0]])
        data4 = jnp.array([[10.0]])
        prepared2 = PreparedBatch.from_batch([data3, data4])

        await builder.extend_async(prepared2)

        assert len(builder) == 4

        result3 = builder[2]
        assert jnp.all(result3 == data3)

        result4 = builder[3]
        assert jnp.all(result4 == data4)


def test_append_error():
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = JaggedArrayStore.open(tmpdir, item_rank=1, dtype=jnp.float32)
        with pytest.raises(ValueError):
            builder.append(jnp.array([[1.0, 2.0]]))


@pytest.mark.parametrize("cache_metadata", [True, False])
def test_append_single_rank(cache_metadata):
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = JaggedArrayStore.open(tmpdir, item_rank=1, dtype=jnp.float32, cache_metadata=cache_metadata)

        data = jnp.array([1.0, 2.0, 3.0])
        builder.append(data)

        assert len(builder) == 1

        result = builder[0]
        assert jnp.all(result == data)


@pytest.mark.parametrize("cache_metadata", [True, False])
def test_append_multi_rank(cache_metadata):
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = JaggedArrayStore.open(tmpdir, item_rank=2, dtype=jnp.float32, cache_metadata=cache_metadata)

        data1 = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        data2 = jnp.array([[5.0, 6.0], [7.0, 8.0]])

        builder.append(data1)
        builder.append(data2)

        assert len(builder) == 2

        result1 = builder[0]
        assert jnp.all(result1 == data1)

        result2 = builder[1]
        assert jnp.all(result2 == data2)


def test_getitem_out_of_bounds():
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = JaggedArrayStore.open(tmpdir, item_rank=2, dtype=jnp.float32)

        data = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        builder.append(data)

        with pytest.raises(IndexError):
            builder[2]


def test_step_slicing():
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = JaggedArrayStore.open(tmpdir, item_rank=2, dtype=jnp.float32)

        rows = [np.full((i + 1, 2), float(i), dtype=np.float32) for i in range(5)]
        for row in rows:
            builder.append(row)

        for item, expected_rows in [
            (slice(None, None, 2), [rows[0], rows[2], rows[4]]),
            (slice(1, None, 2), [rows[1], rows[3]]),
            (slice(None, None, -2), [rows[4], rows[2], rows[0]]),
        ]:
            result = builder[item]
            assert len(result) == len(expected_rows)
            for actual, expected in zip(result, expected_rows):
                np.testing.assert_array_equal(actual, expected)


async def create_builder_with_data(
    directory, num_sequences: int, sequence_length: int | tuple[int, ...], cache_metadata: bool = True
) -> JaggedArrayStore:
    if isinstance(sequence_length, int):
        sequence_length = (sequence_length,)

    """Helper function to create a JaggedArrayStore with specific data."""
    seed = jax.random.PRNGKey(num_sequences * math.prod(sequence_length))

    builder = await JaggedArrayStore.open_async(
        directory, item_rank=len(sequence_length), dtype=jnp.int64, cache_metadata=cache_metadata
    )
    for i in range(num_sequences):
        key, seed = jax.random.split(seed)
        data = jax.random.randint(key, sequence_length, 0, 100)
        await builder.append_async(data)

    return builder


def create_builder_with_data_sync(
    directory, num_sequences: int, sequence_length: int | tuple[int, ...], cache_metadata: bool = True
) -> JaggedArrayStore:
    if isinstance(sequence_length, int):
        sequence_length = (sequence_length,)

    """Helper function to create a JaggedArrayStore with specific data."""
    seed = jax.random.PRNGKey(num_sequences * math.prod(sequence_length))

    builder = JaggedArrayStore.open(
        directory, item_rank=len(sequence_length), dtype=jnp.int64, cache_metadata=cache_metadata
    )
    for i in range(num_sequences):
        key, seed = jax.random.split(seed)
        data = jax.random.randint(key, sequence_length, 0, 100)
        builder.append(data)

    return builder


@pytest.mark.asyncio
async def test_trim_to_size_async():
    tmpdir = tempfile.TemporaryDirectory().name
    builder = await create_builder_with_data(tmpdir, num_sequences=10, sequence_length=1000)

    # Initial size
    initial_size = len(builder)
    assert initial_size == 10

    expected_data = list([builder[i] for i in range(10)])

    # Trim to smaller size
    await builder.trim_to_size_async(5)
    new_size = len(builder)
    assert new_size == 5

    # Verify the data integrity
    trimmed_data = await builder.data[0:5000].read()
    assert jnp.all(trimmed_data == jnp.concatenate(expected_data[:5]))

    # Trim to zero size
    await builder.trim_to_size_async(0)
    new_size = len(builder)
    assert new_size == 0

    # Verify the data integrity
    trimmed_data = await builder.data[0:5000].read()
    assert jnp.all(trimmed_data == 0)


@pytest.mark.asyncio
async def test_trim_to_size_larger_than_current():
    tmpdir = tempfile.TemporaryDirectory().name
    builder = await create_builder_with_data(tmpdir, num_sequences=10, sequence_length=1000)
    expected_data = list([builder[i] for i in range(10)])

    # Initial size
    initial_size = len(builder)
    assert initial_size == 10

    # Trim to a larger size than current (should not change)
    await builder.trim_to_size_async(15)
    new_size = len(builder)
    assert new_size == 10

    # Verify the data integrity
    trimmed_data = await builder.data[0:10000].read()
    assert np.array_equal(trimmed_data, jnp.concatenate(expected_data[:10]))


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_metadata", [True, False])
async def test_trim_to_size_with_shapes_async(cache_metadata):
    tmpdir = tempfile.TemporaryDirectory().name
    builder = await create_builder_with_data(
        tmpdir, num_sequences=10, sequence_length=(10, 100), cache_metadata=cache_metadata
    )
    expected_shapes = list(await builder.shapes[0:10].read())

    # Trim to smaller size
    await builder.trim_to_size_async(5)
    new_size = len(builder)
    assert new_size == 5

    # Verify the shapes integrity
    trimmed_shapes = await builder.shapes[0:5].read()
    assert np.array_equal(trimmed_shapes, jnp.stack(expected_shapes[:5]))


@pytest.mark.parametrize("cache_metadata", [True, False])
def test_trim_to_size_sync(cache_metadata):
    tmpdir = tempfile.TemporaryDirectory().name
    builder = create_builder_with_data_sync(
        tmpdir, num_sequences=10, sequence_length=1000, cache_metadata=cache_metadata
    )

    # Initial size
    initial_size = len(builder)
    assert initial_size == 10

    expected_data = list([builder[i] for i in range(10)])

    # Trim to smaller size
    builder.trim_to_size(5)
    new_size = len(builder)
    assert new_size == 5

    # Verify the data integrity
    trimmed_data = builder.data[0:5000].read().result()
    assert jnp.all(trimmed_data == jnp.concatenate(expected_data[:5]))

    # Trim to zero size
    builder.trim_to_size(0)
    new_size = len(builder)
    assert new_size == 0

    # Verify the data integrity
    trimmed_data = builder.data[0:10000].read().result()
    assert jnp.all(trimmed_data == 0)


@pytest.mark.asyncio
async def test_get_batch_single_item():
    tmpdir = tempfile.TemporaryDirectory().name
    builder = await create_builder_with_data(tmpdir, num_sequences=10, sequence_length=1000)

    # Retrieve a single item using get_batch
    batch = await builder.get_batch([3])
    result = batch[0]

    expected_data = await builder.get_item_async(3)

    assert np.array_equal(result, expected_data)


@pytest.mark.asyncio
async def test_get_batch_multiple_items():
    tmpdir = tempfile.TemporaryDirectory().name
    builder = await create_builder_with_data(tmpdir, num_sequences=10, sequence_length=1000)

    # Retrieve multiple items using get_batch
    indices = [1, 4, 7]
    batch = await builder.get_batch(indices)

    for idx, result in zip(indices, batch):
        expected_data = await builder.get_item_async(idx)
        assert np.array_equal(result, expected_data)


@pytest.mark.asyncio
async def test_get_batch_out_of_order():
    tmpdir = tempfile.TemporaryDirectory().name
    builder = await create_builder_with_data(tmpdir, num_sequences=10, sequence_length=1000)

    # Retrieve items out of order using get_batch
    indices = [7, 2, 5]
    batch = await builder.get_batch(indices)

    for idx, result in zip(indices, batch):
        expected_data = await builder.get_item_async(idx)
        assert np.array_equal(result, expected_data)


@pytest.mark.asyncio
async def test_get_batch_with_shapes():
    tmpdir = tempfile.TemporaryDirectory().name
    builder = await create_builder_with_data(tmpdir, num_sequences=10, sequence_length=(10, 100))

    # Retrieve multiple items using get_batch
    indices = [0, 3, 6]
    batch = await builder.get_batch(indices)

    for idx, result in zip(indices, batch):
        expected_data = await builder.get_item_async(idx)
        assert np.array_equal(result, expected_data)


@pytest.mark.asyncio
async def test_get_batch_empty():
    tmpdir = tempfile.TemporaryDirectory().name
    builder = await create_builder_with_data(tmpdir, num_sequences=10, sequence_length=1000)

    # Retrieve an empty batch
    batch = await builder.get_batch([])

    assert batch == []


def test_extend_with_python_lists():
    """Extending a JaggedArrayStore with Python lists should use the fast path
    (PreparedBatch.from_sequences) and produce identical results to numpy arrays."""
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = JaggedArrayStore.open(tmpdir, item_rank=1, dtype=jnp.int64)

        lists = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
        builder.extend(lists)

        assert len(builder) == 3
        np.testing.assert_array_equal(builder[0], np.array([1, 2, 3]))
        np.testing.assert_array_equal(builder[1], np.array([4, 5]))
        np.testing.assert_array_equal(builder[2], np.array([6, 7, 8, 9]))

        # Extend again to verify offsets accumulate correctly
        builder.extend([[10, 11]])
        assert len(builder) == 4
        np.testing.assert_array_equal(builder[3], np.array([10, 11]))


def test_from_batch_with_python_lists_matches_numpy():
    """PreparedBatch.from_batch with Python lists should produce the same result as with numpy arrays."""
    lists = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
    arrays = [np.array(lst, dtype=np.int64) for lst in lists]

    from_lists = PreparedBatch.from_batch(lists)
    from_arrays = PreparedBatch.from_batch(arrays)

    # dtype may differ (int64 inferred vs int32 explicit) but values must match
    np.testing.assert_array_equal(from_lists.data, from_arrays.data)
    np.testing.assert_array_equal(from_lists.offsets, from_arrays.offsets)
    assert from_lists.shapes is None
    assert from_arrays.shapes is None


if __name__ == "__main__":
    pytest.main()
