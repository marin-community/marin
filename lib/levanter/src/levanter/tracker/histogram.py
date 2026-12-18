# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from typing import TypeAlias

import equinox
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P
from jaxtyping import ArrayLike, Scalar

ReduceMesh: TypeAlias = tuple[str, ...]

TILE_SIZE = 1024  # tile width for the chunked histogram loop; can tune based on memory pressure


class Histogram(equinox.Module):
    """Bucket payload for a summary statistic."""

    bucket_limits: jax.Array
    bucket_counts: jax.Array

    def to_numpy_histogram(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array(self.bucket_counts), np.array(self.bucket_limits)


class SummaryStats(equinox.Module):
    """Summary statistics for an array, optionally including a histogram.

    ``mean``/``variance``/``rms`` are computed at construction rather than on
    access, so reading them from a background thread never calls JAX.
    """

    min: Scalar
    max: Scalar
    num: Scalar
    nonzero_count: Scalar
    sum: Scalar
    sum_squares: Scalar
    mean: Scalar
    variance: Scalar
    rms: Scalar
    histogram: Histogram | None = None

    @staticmethod
    def from_reduced_values(
        min: Scalar,
        max: Scalar,
        num: Scalar,
        nonzero_count: Scalar,
        sum: Scalar,
        sum_squares: Scalar,
        histogram: Histogram | None = None,
    ) -> "SummaryStats":
        """Build a ``SummaryStats`` from already-reduced summary values."""
        mean = sum / num
        variance = (sum_squares / num) - (mean**2)
        rms = jnp.sqrt(sum_squares / num)
        return SummaryStats(min, max, num, nonzero_count, sum, sum_squares, mean, variance, rms, histogram)

    @staticmethod
    def from_array(
        array: jax.Array,
        num_bins: int = 31,
        *,
        include_histogram: bool = True,
        min_value: Scalar | None = None,
        max_value: Scalar | None = None,
    ) -> "SummaryStats":
        return SummaryStats.from_sharded_array(
            array,
            num_bins=num_bins,
            include_histogram=include_histogram,
            min_value=min_value,
            max_value=max_value,
        )

    @staticmethod
    def from_sharded_array(
        array: jax.Array,
        num_bins: int = 31,
        *,
        include_histogram: bool = True,
        min_value: Scalar | None = None,
        max_value: Scalar | None = None,
        spec: P | None = None,
    ) -> "SummaryStats":
        min = array.min() if min_value is None else jnp.asarray(min_value, dtype=array.dtype)
        max = array.max() if max_value is None else jnp.asarray(max_value, dtype=array.dtype)
        nonzero_count = jnp.count_nonzero(array)
        num = jnp.asarray(array.size, dtype=nonzero_count.dtype)
        sum = array.sum()
        sum_squares = (array**2).sum()
        histogram = None
        if include_histogram:
            edges = jnp.histogram_bin_edges(jnp.stack([min, max]), bins=num_bins)
            counts = sharded_histogram_array(array, edges, spec=spec)
            histogram = Histogram(edges, counts)
        return SummaryStats.from_reduced_values(min, max, num, nonzero_count, sum, sum_squares, histogram)

    def to_numpy_histogram(self) -> tuple[np.ndarray, np.ndarray]:
        if self.histogram is None:
            raise ValueError("SummaryStats does not include a histogram")
        return self.histogram.to_numpy_histogram()


def sharded_histogram_array(a: jax.Array, bin_edges: ArrayLike, *, spec: P | None = None) -> jnp.ndarray:
    if spec is None:
        spec = _array_spec(a)
    flattened_spec = _flattened_spec(spec)

    if len(flattened_spec) == 0:
        return _single_shard_histogram_array(a, bin_edges, ())

    def _wrapped_hist(arr: jax.Array, edges: jax.Array) -> jax.Array:
        return _single_shard_histogram_array(arr, bin_edges=edges, reduce_mesh=flattened_spec)

    return jax.shard_map(
        _wrapped_hist,
        in_specs=(spec, P(None)),
        out_specs=P(None),
        check_vma=False,
    )(a, bin_edges)


def _single_shard_histogram_array(a: jax.Array, bin_edges: jax.Array, reduce_mesh: ReduceMesh) -> jax.Array:
    """Histogram counts for one shard with the last bin inclusive."""
    a = a.flatten()
    num_bins = bin_edges.shape[0] - 1
    orig_len = a.shape[0]
    padded_len = ((orig_len + TILE_SIZE - 1) // TILE_SIZE) * TILE_SIZE
    pad_len = padded_len - orig_len

    if pad_len > 0:
        a = jnp.pad(a, (0, pad_len))

    left_edges = bin_edges[:-1][:, None]
    right_edges = bin_edges[1:][:, None]
    is_last_bin = (jnp.arange(num_bins) == (num_bins - 1))[:, None]

    def _body(tile_index: int, running_counts: jax.Array) -> jax.Array:
        start = tile_index * TILE_SIZE
        tile = jax.lax.dynamic_slice_in_dim(a, start, TILE_SIZE, axis=0)
        valid = (start + jnp.arange(TILE_SIZE)) < orig_len
        tile_exp = tile[None, :]
        in_bin = (tile_exp >= left_edges) & ((tile_exp < right_edges) | (is_last_bin & (tile_exp <= right_edges)))
        return running_counts + (in_bin & valid[None, :]).sum(axis=1, dtype=jnp.int32)

    counts = jax.lax.fori_loop(0, padded_len // TILE_SIZE, _body, jnp.zeros((num_bins,), dtype=jnp.int32))

    if len(reduce_mesh):
        counts = jax.lax.psum(counts, axis_name=reduce_mesh)
    return counts


def _flattened_spec(spec: P) -> ReduceMesh:
    out: list[str] = []
    for s in spec:
        if isinstance(s, tuple):
            out.extend(s)
        elif s is None:
            pass
        else:
            out.append(s)

    return tuple(out)


def _array_spec(a: jax.Array) -> P:
    abstract = jax.typeof(a)
    sharding = getattr(abstract, "sharding", None)
    spec = getattr(sharding, "spec", None)
    if spec is not None:
        return spec

    sharding = getattr(a, "sharding", None)
    spec = getattr(sharding, "spec", None)
    if spec is not None:
        return spec

    return P(*([None] * a.ndim))
