# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import os
import threading
import uuid
from dataclasses import dataclass
from typing import Optional, Sequence

import jax.numpy as jnp
import numpy as np
import tensorstore as ts

from rigging.filesystem.cross_region import is_cross_region_url, record_transfer
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath

from levanter.tensorstore_serialization import build_kvstore_spec


CACHE_BYTES_LIMIT = int(os.getenv("LEVANTER_TS_CACHE_LIMIT", "1000000000"))

# zarr suggests 1MB chunk size
# at 4 bytes this is 256k elements
DEFAULT_CHUNK_SIZE = 256 * 1024
DEFAULT_WRITE_CHUNK_SIZE = DEFAULT_CHUNK_SIZE * 512


@dataclass(frozen=True)
class BloscCodec:
    """Blosc settings used when creating a jagged-array store."""

    compressor: str
    compression_level: int


DEFAULT_BLOSC_CODEC = BloscCodec("zstd", 1)


_READ_CONTEXT: ts.Context | None = None
_READ_CONTEXT_LOCK = threading.Lock()
_READ_CACHE_SETTINGS = {"total_bytes_limit": CACHE_BYTES_LIMIT}


def set_jagged_array_read_cache_bytes(total_bytes_limit: int) -> None:
    """Set the shared TensorStore read cache size before opening any stores."""
    if total_bytes_limit <= 0:
        raise ValueError("total_bytes_limit must be positive")
    with _READ_CONTEXT_LOCK:
        if _READ_CONTEXT is not None:
            raise RuntimeError("Jagged array read cache is already initialized")
        _READ_CACHE_SETTINGS["total_bytes_limit"] = total_bytes_limit


def _read_context() -> ts.Context:
    global _READ_CONTEXT
    with _READ_CONTEXT_LOCK:
        if _READ_CONTEXT is None:
            # TensorStore only shares cache_pool entries across stores that share a Context.
            _READ_CONTEXT = ts.Context({"cache_pool": _READ_CACHE_SETTINGS})
    return _READ_CONTEXT


# Distinct datastore paths already charged against the cross-region transfer
# budget in this process. Reads of the bulk token/offset chunks go through
# tensorstore's native GCS driver, which bypasses fsspec and the cross-region
# guard, so we charge a store's full on-disk size once when its reader opens.
_charged_store_reads: set[str] = set()
_charged_store_reads_lock = threading.Lock()


def charge_store_read_budget(path: Optional[str]) -> None:
    """Charge a tokenized datastore's on-disk size to the cross-region budget.

    Stats the store at ``path`` and records its total size against the shared
    transfer budget, so a job streaming a remote datastore is accounted for by
    the same budget that guards fsspec reads. The full size is charged once, up
    front, rather than per batch, since the tensorstore reads themselves are
    invisible to the budget. Each distinct store path is charged once per
    process; a no-op for local or same-region paths.

    The ``du`` stat pass only runs when ``path`` is actually cross-region, so
    the common same-region and local opens pay nothing beyond a cached region
    lookup.
    """
    if not path or path == "memory" or not is_cross_region_url(path):
        return
    with _charged_store_reads_lock:
        if path in _charged_store_reads:
            return
    fs, fs_path = url_to_fs(path)
    try:
        total_bytes = fs.du(fs_path, total=True)
    except FileNotFoundError:
        return
    with _charged_store_reads_lock:
        if path in _charged_store_reads:
            return
        record_transfer(total_bytes, path)
        _charged_store_reads.add(path)


@contextlib.contextmanager
def _no_cache_read_context():
    """Use a disposable, zero-byte-cache read context for the duration of the block."""
    global _READ_CONTEXT
    with _READ_CONTEXT_LOCK:
        prev = _READ_CONTEXT
        _READ_CONTEXT = ts.Context({"cache_pool": {"total_bytes_limit": 0}})
    try:
        yield
    finally:
        with _READ_CONTEXT_LOCK:
            _READ_CONTEXT = prev


@dataclass
class PreparedBatch:
    """
    A batch of data that has been prepared for storage in a jagged array.
    """

    data: np.ndarray
    offsets: np.ndarray
    shapes: Optional[np.ndarray]

    def astype(self, dtype):
        return PreparedBatch(self.data.astype(dtype), self.offsets, self.shapes)

    @property
    def num_rows(self):
        return len(self.offsets)

    @staticmethod
    def from_batch(items: Sequence, item_rank: Optional[int] = None) -> "PreparedBatch":
        if items and not hasattr(items[0], "ndim"):
            if (item_rank or 1) == 1:
                return PreparedBatch._from_sequences(items)
            items = [np.asarray(x) for x in items]
        data, offsets, shapes = _prepare_batch(items, item_rank)
        return PreparedBatch(data, offsets, shapes)

    @staticmethod
    def _from_sequences(items: Sequence[Sequence]) -> "PreparedBatch":
        """Build from Python sequences without per-item numpy conversion.
        Pre-allocates a single flat array and copies each sequence into it."""
        lengths = np.array([len(item) for item in items], dtype=np.int64)
        offsets = np.cumsum(lengths)
        total = int(offsets[-1]) if len(offsets) else 0
        dtype = np.result_type(items[0][0]) if items and len(items[0]) > 0 else np.int64
        data = np.empty(total, dtype=dtype)
        pos = 0
        for item, length in zip(items, lengths):
            end = pos + int(length)
            data[pos:end] = item
            pos = end
        return PreparedBatch(data, offsets, None)

    @staticmethod
    def concat(batches: Sequence["PreparedBatch"]) -> "PreparedBatch":
        data = np.concatenate([batch.data for batch in batches])
        shapes = np.concatenate([batch.shapes for batch in batches]) if batches[0].shapes is not None else None
        # offsets have to be adjusted by adding the previous offset
        totals = np.cumsum([0] + [batch.data.size for batch in batches])
        offsets = np.concatenate([batch.offsets + total for batch, total in zip(batches, totals)])

        return PreparedBatch(data, offsets, shapes)


def _prepare_batch(arrays, item_rank):
    if item_rank is None:
        item_rank = arrays[0].ndim

    if item_rank > 1:
        shapes = np.array([data.shape[:-1] for data in arrays], dtype=np.int64)
    else:
        shapes = None

    for row, data in enumerate(arrays):
        if data.ndim != item_rank:
            raise ValueError(f"Expected data to have rank {item_rank}, but got {data.ndim}")
        if shapes is not None and data.size == 0 and data.shape[-1] > 0:
            # An earlier axis is zero, so the last dimension cannot be inferred from the size.
            # Store it in the first zero axis using its negative value.
            shapes[row, data.shape.index(0)] = -data.shape[-1]

    offsets = np.array([data.size for data in arrays], dtype=np.int64)
    offsets = np.cumsum(offsets)
    data = np.concatenate([data.reshape(-1) for data in arrays])
    return data, offsets, shapes


def _reshape_row(data: np.ndarray, shape_prefix: np.ndarray) -> np.ndarray:
    if data.size:
        return data.reshape(*shape_prefix, -1)

    # Empty rows with no encoded dimension have a zero final axis.
    last_dimension = max(0, -int(shape_prefix.min()))
    return data.reshape(*np.maximum(shape_prefix, 0), last_dimension)


@contextlib.contextmanager
def _index_error_on_out_of_range(item):
    """Translate tensorstore's out-of-bounds ValueError into an ``IndexError`` for ``item``."""
    try:
        yield
    except ValueError as e:
        # ts raises a ValueError for an index out of bounds OUT_OF_RANGE
        if "OUT_OF_RANGE" in str(e):
            raise IndexError(f"JaggedArrayStore index out of range: {item}") from e
        raise


@dataclass
class JaggedArrayStore:
    """
    A jagged array is a collection of arrays of varying lengths.
    We represent this as a single array with an accompanying array of offsets.

    Note that JAX doesn't really support jagged arrays, so we have to be careful about how we use them.
    Typically, we just use these for data loading.

    PERFORMANCE: accessing an individual row (or a single small slice of the underlying data) is very slow.
    Where ever possible, use get_batch to get multiple rows at once for as large a batch as possible.
    High latency, but high throughput.
    """

    # Note that offsets, data and shapes have very large length and you shouldn't read() them directly without slicing
    offsets: ts.TensorStore  # offsets of the start of each array, except that index[0] is the number of arrays
    data: ts.TensorStore
    shapes: Optional[ts.TensorStore]  # (len(offsets), len(data.shape)-1)
    item_rank: int = 1
    _cache_metadata: bool = False
    _cached_num_rows: Optional[int] = None
    _cached_data_size: Optional[int] = None

    @staticmethod
    async def open_async(
        path: Optional[str],
        *,
        mode="a",
        item_rank=1,
        dtype,
        cache_metadata: bool = False,
        write_codec: BloscCodec = DEFAULT_BLOSC_CODEC,
    ) -> "JaggedArrayStore":
        offset_path = _extend_path(path, "offsets")
        offsets = await _ts_open_async(offset_path, jnp.int64, [1], mode=mode, write_codec=write_codec)

        data_path = _extend_path(path, "data")
        data = await _ts_open_async(data_path, dtype, [0], mode=mode, write_codec=write_codec)

        if item_rank > 1:
            shape_path = _extend_path(path, "shapes")
            shapes = await _ts_open_async(
                shape_path, jnp.int64, [0, item_rank - 1], mode=mode, write_codec=write_codec
            )
        else:
            shapes = None

        return JaggedArrayStore(offsets, data, shapes, item_rank, cache_metadata)

    @staticmethod
    def open(
        path: Optional[str],
        *,
        mode="a",
        item_rank=1,
        dtype,
        cache_metadata: bool = False,
        write_codec: BloscCodec = DEFAULT_BLOSC_CODEC,
    ) -> "JaggedArrayStore":
        offset_path = _extend_path(path, "offsets")
        offsets = _ts_open_sync(offset_path, jnp.int64, [1], mode=mode, write_codec=write_codec)

        data_path = _extend_path(path, "data")
        data = _ts_open_sync(data_path, dtype, [0], mode=mode, write_codec=write_codec)

        if item_rank > 1:
            shape_path = _extend_path(path, "shapes")
            shapes = _ts_open_sync(shape_path, jnp.int64, [0, item_rank - 1], mode=mode, write_codec=write_codec)
        else:
            shapes = None

        return JaggedArrayStore(offsets, data, shapes, item_rank, cache_metadata)

    @property
    def num_rows(self):
        if self._cached_num_rows is not None:
            return self._cached_num_rows
        result = int(self.offsets[0].read().result())
        if self._cache_metadata:
            self._cached_num_rows = result
        return result

    async def num_rows_async(self):
        if self._cached_num_rows is not None:
            return self._cached_num_rows
        result = int(await self.offsets[0].read())
        if self._cache_metadata:
            self._cached_num_rows = result
        return result

    @property
    def data_size(self):
        if self._cached_data_size is not None:
            return self._cached_data_size
        result = int(self.offsets[self.num_rows].read().result())
        if self._cache_metadata:
            self._cached_data_size = result
        return result

    async def data_size_async(self):
        if self._cached_data_size is not None:
            return self._cached_data_size
        result = int(await self.offsets[self.num_rows].read())
        if self._cache_metadata:
            self._cached_data_size = result
        return result

    async def append_async(self, data: Sequence):
        await self.extend_async([data])

    def append(self, data: Sequence):
        self.extend([data])

    async def trim_to_size_async(self, size: int):
        """
        Trims so we have exactly `size` rows in the jagged array.
        """
        if size >= len(self):
            return

        current_data_size = self.data_size
        current_num_rows = await self.num_rows_async()

        offsets_fut = self.offsets[size + 1 : current_num_rows + 1].write(0)

        if size == 0:
            new_max = 0
        else:
            new_max = int(await self.offsets[size].read())

        f1 = self.offsets[0].write(size)

        # Trim the shapes
        if self.shapes is not None:
            shape_fut = self.shapes[size:current_num_rows].write(
                np.zeros(self.shapes.shape[1:], dtype=self.shapes.dtype.name)
            )
        else:
            shape_fut = None

        data_fut = self.data[new_max:current_data_size].write(np.zeros((), dtype=self.data.dtype.name))
        await f1

        await shape_fut if shape_fut is not None else None
        await data_fut
        await offsets_fut

        if self._cache_metadata:
            self._cached_num_rows = size
            self._cached_data_size = new_max

    def trim_to_size(self, size: int):
        if size >= self.num_rows:
            return

        old_len = len(self)
        old_data_size = self.data_size

        if self.shapes is not None:
            shape_fut = self.shapes[size:old_len].write(np.zeros(self.shapes.shape[1:], dtype=self.shapes.dtype.name))
        else:
            shape_fut = None

        f1 = self.offsets[0].write(size)

        if size == 0:
            new_max = 0
        else:
            new_max = int(self.offsets[size].read().result())
        data_fut = self.data[new_max:old_data_size].write(np.zeros((), dtype=self.data.dtype.name))

        f1.result()
        offsets_fut = self.offsets[size + 1 : old_len + 1].write(0)

        data_fut.result()
        offsets_fut.result()

        if shape_fut is not None:
            shape_fut.result()

        if self._cache_metadata:
            self._cached_num_rows = size
            self._cached_data_size = new_max

    async def extend_async(self, arrays: Sequence[Sequence] | PreparedBatch):
        if isinstance(arrays, PreparedBatch):
            prepared = arrays
        else:
            prepared = PreparedBatch.from_batch(arrays, self.item_rank)
        data = prepared.data
        new_offsets = prepared.offsets
        shapes = prepared.shapes

        num_rows = await self.num_rows_async()
        num_added = len(new_offsets)
        current_data_size = self.data_size

        new_offsets = new_offsets + current_data_size

        # Write to resized arrays concurrently, adjusting offsets explicitly
        write_tasks = [
            self.data[current_data_size : current_data_size + len(data)].write(data),
            self.offsets[num_rows + 1 : num_rows + num_added + 1].write(new_offsets),
        ]
        if self.shapes is not None:
            write_tasks.append(self.shapes[num_rows : num_rows + num_added].write(shapes))
        await asyncio.gather(*write_tasks)

        # Update num_rows
        await self.offsets[0].write(num_rows + num_added)

        if self._cache_metadata:
            self._cached_num_rows = num_rows + num_added
            self._cached_data_size = current_data_size + len(data)

    def extend(self, arrays: Sequence[Sequence] | PreparedBatch):
        if isinstance(arrays, PreparedBatch):
            prepared = arrays
        else:
            prepared = PreparedBatch.from_batch(arrays, self.item_rank)

        data = prepared.data
        new_offsets = prepared.offsets
        shapes = prepared.shapes

        if shapes is None and self.item_rank > 1:
            raise ValueError("Shapes must be provided for non-vector data")
        elif shapes is not None and shapes.shape[1] != self.item_rank - 1:
            raise ValueError(f"Shapes must have {self.item_rank - 1} dimensions, but got {shapes.shape[1]}")

        num_rows = self.num_rows
        num_added = len(new_offsets)
        current_data_size = self.data_size

        new_offsets = new_offsets + current_data_size

        write_tasks = [
            self.data[current_data_size : current_data_size + len(data)].write(data),
            self.offsets[num_rows + 1 : num_rows + num_added + 1].write(new_offsets),
        ]
        if self.shapes is not None:
            write_tasks.append(self.shapes[num_rows : num_rows + num_added].write(shapes))

        # Update num_rows. We want to make sure this comes after the other data is committed to avoid a race
        for task in write_tasks:
            task.result()

        self.offsets[0].write(num_rows + num_added).result()

        if self._cache_metadata:
            self._cached_num_rows = num_rows + num_added
            self._cached_data_size = current_data_size + len(data)

    def reload(self) -> "JaggedArrayStore":
        """Re-open the underlying tensorstores so size information reflects concurrent writes."""
        offsets = ts.open(_unshaped_spec(self.offsets, retain_context=False), **_reload_kwargs())
        data = ts.open(_unshaped_spec(self.data, retain_context=False), **_reload_kwargs())
        shapes = (
            None
            if self.shapes is None
            else ts.open(_unshaped_spec(self.shapes, retain_context=False), **_reload_kwargs()).result()
        )

        offsets = offsets.result()
        data = data.result()

        return JaggedArrayStore(offsets, data, shapes, self.item_rank)

    def __len__(self):
        return self.num_rows

    async def get_item_async(self, item):
        if isinstance(item, slice):
            raise NotImplementedError("Slicing not supported")
        else:
            with _index_error_on_out_of_range(item):
                start, stop, _ = await self._bounds_for_rows_async(item, item + 1)
                data = await self.data[start:stop].read()

                if self.shapes is not None:
                    shapes = np.array(self.shapes[item])
                    data = _reshape_row(data, shapes)
                return data

    async def get_batch(self, indices: Sequence[int]) -> Sequence[np.ndarray]:
        # get indices
        all_indices_fut = self._bounds_for_rows_batch_async(indices)

        # shapes, if applicable
        if self.shapes is not None:
            with ts.Batch():
                shapes_futs = [self.shapes[i].read() for i in indices]

        all_indices = await all_indices_fut

        # get data
        with ts.Batch():
            data_futs = [self.data[start:stop].read() for start, stop in all_indices]

        data = await asyncio.gather(*data_futs)

        if self.shapes is not None:
            shapes = await asyncio.gather(*shapes_futs)

            data = [_reshape_row(d, s) for d, s in zip(data, shapes)]

        return data

    def get_batch_sync(self, indices: Sequence[int]) -> Sequence[np.ndarray]:
        all_indices = self._bounds_for_rows_batch(indices)

        with ts.Batch():
            # shapes, if applicable
            if self.shapes is not None:
                shapes_futs = [self.shapes[i].read() for i in indices]

            data_futs = [self.data[start:stop].read() for start, stop in all_indices]

        data = [d.result() for d in data_futs]

        if self.shapes is not None:
            shapes = [s.result() for s in shapes_futs]  # noqa
            data = [_reshape_row(d, s) for d, s in zip(data, shapes)]

        return data

    def __getitem__(self, item):
        if isinstance(item, slice):
            start, stop, step = item.indices(len(self))
            return self.get_batch_sync(list(range(start, stop, step)))
        else:
            with _index_error_on_out_of_range(item):
                start, stop, _ = self._bounds_for_rows(item, item + 1)
                data = self.data[start:stop].read().result()

                if self.shapes is not None:
                    shapes = np.array(self.shapes[item])
                    data = _reshape_row(data, shapes)
                return data

    def _bounds_for_rows(self, start, stop):
        num_rows = self.num_rows
        if start >= num_rows or stop > num_rows:
            raise IndexError("Index out of bounds")
        start, stop, step = slice(start, stop).indices(num_rows)
        offsets = self.offsets[start : stop + 1].read().result()
        data_start, data_stop = offsets[0], offsets[-1]
        if start == 0:
            # The first offset is the number of rows
            data_start = 0
            offsets[0] = 0

        return data_start, data_stop, offsets

    def _bounds_for_rows_batch(self, indices):
        num_rows = self.num_rows
        offsets_futs: list = []

        with ts.Batch():
            for index in indices:
                if index >= num_rows or index < 0:
                    raise IndexError("Index out of bounds")
                offsets = self.offsets[index : index + 2].read()
                offsets_futs.append(offsets)

        offsets = [fut.result() for fut in offsets_futs]
        offsets = [
            (0 if index == 0 else offset[0], offset[-1]) for index, offset in zip(indices, offsets, strict=True)
        ]

        return offsets

    async def _bounds_for_rows_batch_async(self, indices):
        num_rows = await self.num_rows_async()
        offsets_futs: list = []

        with ts.Batch():
            for index in indices:
                if index >= num_rows or index < 0:
                    raise IndexError("Index out of bounds")
                offsets = self.offsets[index : index + 2].read()
                offsets_futs.append(offsets)

        offsets = await asyncio.gather(*[fut for fut in offsets_futs])
        offsets = [
            (0 if index == 0 else offset[0], offset[-1]) for index, offset in zip(indices, offsets, strict=True)
        ]

        return offsets

    async def _bounds_for_rows_async(self, start, stop):
        offsets = await self.offsets[start : stop + 1].read()
        data_start, data_stop = offsets[0], offsets[-1]
        if start == 0:
            # The first offset is the number of rows
            data_start = 0
            offsets[0] = 0

        return data_start, data_stop, offsets


def _unshaped_spec(store: ts.TensorStore, *, retain_context: bool = True) -> ts.Spec:
    spec = store.spec(retain_context=retain_context)
    return spec


def _reload_kwargs() -> dict:
    """Fresh context + recheck so reload picks up mutations from the writer."""
    return {
        "context": ts.Context({"cache_pool": _READ_CACHE_SETTINGS}),
        "recheck_cached_data": True,
    }


def _ts_open_kwargs(mode: str) -> dict:
    if mode == "r":
        return {
            "context": _read_context(),
            "recheck_cached_data": False,
        }
    return {"context": ts.Context({"cache_pool": {}})}


def _ts_open_sync(
    path: Optional[str], dtype: jnp.dtype, shape, *, mode, write_codec: BloscCodec = DEFAULT_BLOSC_CODEC
):
    mode_config = _mode_to_open_mode(mode)
    open_spec = _get_spec(path, shape, write_codec=None)
    create_spec = _get_spec(path, shape, write_codec=write_codec)

    if path is not None and mode != "r":
        StoragePath(path).parent.mkdirs()

    open_kwargs = _ts_open_kwargs(mode)

    # Basically, we want to load the existing shape metadata if it exists.
    # When we're deleting the store anyway, there is no metadata to reuse and this open always fails.
    if not mode_config["open_mode"].delete_existing:
        try:
            return ts.open(open_spec, **open_kwargs, **mode_config).result()
        except FileNotFoundError:
            pass
        except ValueError:
            pass

    # TODO: groups?
    try:
        if create_spec.get("kvstore", {}).get("path", "").startswith("memory://"):
            raise ValueError("No kvstore specified in spec, cannot open TensorStore")
        return ts.open(
            create_spec,
            dtype=jnp.dtype(dtype).name,
            shape=[2**54, *shape[1:]],
            **open_kwargs,
            **mode_config,
        ).result()
    except ValueError as e:
        if "NOT_FOUND" in str(e):
            raise FileNotFoundError(f"File not found: {path}") from e
        else:
            raise e


async def _ts_open_async(
    path: Optional[str], dtype: jnp.dtype, shape, *, mode, write_codec: BloscCodec = DEFAULT_BLOSC_CODEC
):
    mode_config = _mode_to_open_mode(mode)
    open_spec = _get_spec(path, shape, write_codec=None)
    create_spec = _get_spec(path, shape, write_codec=write_codec)

    if path is not None and mode != "r":
        StoragePath(path).parent.mkdirs()

    open_kwargs = _ts_open_kwargs(mode)

    # Basically, we want to load the existing shape metadata if it exists.
    # When we're deleting the store anyway, there is no metadata to reuse and this open always fails.
    if not mode_config["open_mode"].delete_existing:
        try:
            return await ts.open(open_spec, **open_kwargs, **mode_config)
        except FileNotFoundError:
            pass
        except ValueError:
            pass

    # TODO: groups?
    try:
        return await ts.open(
            create_spec,
            dtype=jnp.dtype(dtype).name,
            shape=[2**54, *shape[1:]],
            **open_kwargs,
            **mode_config,
        )
    except ValueError as e:
        if "NOT_FOUND" in str(e):
            raise FileNotFoundError(f"File not found: {path}") from e
        raise


def _get_spec(path, shape, *, write_codec: BloscCodec | None):
    if path is None:
        random_name = str(uuid.uuid4())
        spec = ts.Spec({"driver": "zarr", "kvstore": f"memory://{random_name}"})
    else:
        kvstore = build_kvstore_spec(path)
        spec = {"driver": "zarr3", "kvstore": kvstore}
        if write_codec is not None:
            spec["metadata"] = {
                "chunk_grid": {
                    "name": "regular",
                    "configuration": {"chunk_shape": [DEFAULT_WRITE_CHUNK_SIZE, *shape[1:]]},
                },
                "codecs": [
                    {
                        "name": "sharding_indexed",
                        "configuration": {
                            "chunk_shape": [DEFAULT_CHUNK_SIZE, *shape[1:]],
                            "codecs": [
                                {
                                    "name": "blosc",
                                    "configuration": {
                                        "cname": write_codec.compressor,
                                        "clevel": write_codec.compression_level,
                                    },
                                }
                            ],
                        },
                    },
                ],
            }
    return spec


def _mode_to_open_mode(mode: str):
    if mode == "r":
        return {"open_mode": ts.OpenMode(open=True)}
    elif mode == "w":
        return {"open_mode": ts.OpenMode(create=True, delete_existing=True)}
    elif mode == "a":
        return {"open_mode": ts.OpenMode(create=True, open=True, delete_existing=False)}
    else:
        raise ValueError(f"Invalid mode: {mode}")


def _extend_path(path: Optional[str], extra: str):
    if path == "memory" or path is None:
        return path
    else:
        return os.path.join(path, extra)
