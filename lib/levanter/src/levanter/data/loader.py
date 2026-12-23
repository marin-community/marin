# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import functools
from collections import defaultdict
from itertools import batched
from typing import TypeVar

import jax
import numpy as np
from jax import numpy as jnp
from jax import tree_util as jtu
from jax._src.mesh import get_concrete_mesh
from jax.experimental import multihost_utils
from jax.sharding import Mesh, NamedSharding
from jaxtyping import PyTree
from optax.tree_utils import tree_zeros_like

import haliax as hax
from haliax import is_named_array
from haliax.partitioning import ResourceMapping

from levanter.data.array_loader import ArrayDataLoader
from levanter.data.dataset import AsyncDataset
from levanter.grug.attention import AttentionMask
from levanter.data.text.examples import LmExample
from levanter.schedule import IntSchedule
from levanter.utils.mesh import local_cpu_mesh

Ex = TypeVar("Ex")


class DataLoader(ArrayDataLoader[Ex]):
    """Load named or mixed examples using the logical axis mapping for each leaf."""

    def __init__(
        self,
        data: AsyncDataset[Ex],
        batch_size: int | IntSchedule | hax.Axis,
        *,
        batch_axis_name: str | None = None,
        max_buffered_batches: int | None = 64,
        mesh: Mesh | None = None,
        axis_resources: ResourceMapping | None = None,
        fetch_batch_size: int = 32,
        pad_final_batch: bool = True,
        allow_nondivisible_batch_size: bool = False,
    ):
        if mesh is None:
            mesh = get_concrete_mesh()
        if isinstance(batch_size, hax.Axis):
            assert batch_axis_name is None
            batch_axis_name = batch_size.name
            batch_size = batch_size.size

        self.batch_axis_name = batch_axis_name or "batch"
        self.axis_resources = (
            hax.partitioning.current_thread_local_mapping() if axis_resources is None else axis_resources
        )
        super().__init__(
            data,
            batch_size,
            batch_sharding=hax.partitioning.sharding_for_axis(self.batch_axis_name, self.axis_resources, mesh),
            max_buffered_batches=max_buffered_batches,
            fetch_batch_size=fetch_batch_size,
            pad_final_batch=pad_final_batch,
            allow_nondivisible_batch_size=allow_nondivisible_batch_size,
        )

    def batch_axis_at_step(self, step: int):
        return hax.Axis(self.batch_axis_name, self.rounded_batch_size_at_step(step))

    def _batch_template(self, example: Ex, size: int):
        batch = hax.Axis(self.batch_axis_name, size)

        def token_template(array, axis="position"):
            if array.ndim == 0:
                return template(array)
            axes = (batch, hax.Axis(axis, array.shape[-1]))
            sharding = NamedSharding(self.mesh, hax.partitioning.pspec_for_axis(axes, self.axis_resources))
            return jax.ShapeDtypeStruct((size, *array.shape), array.dtype, sharding=sharding)

        def template(leaf):
            if isinstance(leaf, LmExample):
                # The query and key segment IDs can share storage but use different logical axes.
                result = jax.tree.map(token_template, leaf)
                if leaf.attn_mask.segment_ids is not None:
                    query, key = leaf.attn_mask.segment_ids
                    segments = (token_template(query), token_template(key, "key_position"))
                    result = dataclasses.replace(
                        result, attn_mask=dataclasses.replace(result.attn_mask, segment_ids=segments)
                    )
                return result
            if not is_named_array(leaf):
                return jax.ShapeDtypeStruct((size, *leaf.shape), leaf.dtype, sharding=self._batch_sharding)
            axes = (batch, *leaf.axes)
            sharding = NamedSharding(self.mesh, hax.partitioning.pspec_for_axis(axes, self.axis_resources))
            shape = jax.ShapeDtypeStruct((size, *leaf.array.shape), leaf.dtype, sharding=sharding)
            return hax.NamedArray(shape, axes)

        return jax.tree.map(template, example, is_leaf=lambda x: is_named_array(x) or isinstance(x, LmExample))


def _make_dummy_instance(batch, Pos):
    """
    Creates a dummy instance matching the shape of the provided batch.
    If the dataset is exhausted and a full batch is needed, this function returns a dummy instance
    with all elements set to zero and a segment mask filled with -1. This design ensures that the dummy
    instance does not contribute to the loss during training.
    """
    dummy_instance: LmExample = tree_zeros_like(batch[0])
    dummy_segment_mask = jnp.full(Pos.size, -1, dtype=jnp.int32)
    dummy_attn = AttentionMask.causal().with_segment_ids(dummy_segment_mask)
    dummy_instance = dataclasses.replace(dummy_instance, attn_mask=dummy_attn)
    return dummy_instance


def stack_batches(example_iterator, Pos, Batch):
    """
    Stack examples from an iterator into a batch.

    Args:
        Batch: The batch axis.
        Pos: The position axis.
        example_iterator: An iterator of examples.

    Returns:
        A batch of examples.
    """
    # add timer here as well and profile
    with local_cpu_mesh():
        for chunk in batched(example_iterator, Batch.size):
            batch = list(chunk)
            if len(batch) < Batch.size:
                dummy_instance = _make_dummy_instance(batch, Pos)
                batch.extend([dummy_instance] * (Batch.size - len(batch)))
            yield stack_tree(Batch, batch)


@functools.partial(jax.jit, static_argnums=(0,))
def stack_tree(batch_name, individual_datums):
    def _stack_leaves_unchecked(*leaves):
        if is_named_array(leaves[0]):
            return hax.stack(batch_name, leaves)
        else:
            return jnp.stack(leaves)

    return jax.tree.map(_stack_leaves_unchecked, *individual_datums, is_leaf=is_named_array)


def check_sharded_consistency(tree: PyTree, check_disjoint_indices_are_different: bool = False):
    """Checks the following consistency conditions on an array:
    - all replicas have the same data
    - if check_disjoint_indices_are_different is True, then all shards with disjoint indices have different data
    """
    # index is a tuple[slice, ...], slices are obnoxiously not hashable so we have to convert to tuple

    def check_array(array):
        def _to_tuple(index: tuple[slice, ...]) -> tuple[tuple[int, int], ...]:
            my_indices: tuple[tuple[int, int], ...] = tuple(
                s.indices(axis_size)[0:2] for axis_size, s in zip(array.shape, index, strict=False)
            )

            return my_indices

        replicas_by_index = defaultdict(list)
        for shard in array.global_shards:
            replicas_by_index[_to_tuple(shard.index)].append(shard)

        # global shards is not necessarily sorted consistently, so we have to sort the indices
        sorted_indices = sorted(replicas_by_index.keys())

        # ok now get canonical versions of each index
        replica_0_arrays = {}

        for index in sorted_indices:
            shards = replicas_by_index[index]
            try:
                leader = next(s for s in shards if s.replica_id == 0)
            except StopIteration:
                raise ValueError("No replica 0 for index", index)

            data = leader.data
            if data is None:
                shard_shape = [s[1] - s[0] for s in index]
                data = jnp.zeros(shard_shape, dtype=array.dtype)

            replica_0_array = multihost_utils.broadcast_one_to_all(data, is_source=leader.data is not None)
            replica_0_arrays[index] = replica_0_array

        for shard in array.addressable_shards:
            replica_0_array = replica_0_arrays[_to_tuple(shard.index)]
            assert shard.data is not None

            if not np.array_equal(shard.data, replica_0_array, equal_nan=True):
                raise ValueError("Shard data does not match replica 0 data", shard, replica_0_array)

            if check_disjoint_indices_are_different:
                for other_index, other_array in replica_0_arrays.items():
                    if other_index == _to_tuple(shard.index):
                        continue

                    if shard.index != other_index:
                        if np.array_equal(shard.data, other_array, equal_nan=True):
                            raise ValueError(
                                "Shard data is the same as another shard with disjoint indices", shard, other_array
                            )

    for leaf in jtu.tree_leaves(tree):
        check_array(leaf)
