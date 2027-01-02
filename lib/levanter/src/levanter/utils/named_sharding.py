# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import functools
import warnings
from typing import Optional, TypeVar

import equinox as eqx
import haliax as hax
import haliax.partitioning
import jax
import numpy as np
from haliax import is_named_array
from haliax._src.util import index_where
from haliax.jax_utils import is_jax_array_like
from haliax.partitioning import ResourceMapping
from jax import numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec
from jaxtyping import PyTree


T = TypeVar("T", bound=PyTree)


def zeros_like_tree(tree: T, axis_mapping: Optional[ResourceMapping] = None, dtype: Optional[jnp.dtype] = None) -> T:
    """
    Creates a tree of zeros with the same structure as the input tree. If the input tree contains NamedArrays, then
    those will be sharded according to the axis_mapping (or the context axis mapping if not provided).
    """
    _zeros = functools.partial(_zeros_like, axis_mapping, dtype)
    acc = jax.tree_util.tree_map(_zeros, tree, is_leaf=is_named_array)
    return acc


def _zeros_like(mapping, dtype, n):
    if isinstance(n, hax.NamedArray):
        return hax.shard(hax.zeros_like(n, dtype=dtype), mapping)
    elif is_jax_array_like(n):
        return jnp.zeros_like(n, dtype)
    else:
        assert jnp.isscalar(n)
        if dtype is None:
            # if it's a nan, we want to go to 0
            if n != n:
                return 0
            return n - n
        else:
            return jnp.zeros((), dtype=dtype)


def broadcast_shard(x: T, out_axis_specs: PyTree[PartitionSpec], source: int = 0) -> T:
    """Broadcast arrays from the source host and place them with the given partition specs."""
    current_mesh = hax.partitioning._get_mesh()
    assert current_mesh is not None, "broadcast_shard requires an active mesh"

    axis_names = current_mesh.axis_names

    valid_device_for_process = index_where(lambda d: d.host_id == source, current_mesh.devices.flatten())
    sharding = NamedSharding(
        current_mesh,
        PartitionSpec(
            axis_names,
        ),
    )

    def pre_jit(x):
        if jax.process_index() == source:
            inp = np.asarray(jax.device_get(x))
        else:
            inp = np.zeros(x.shape, dtype=x.dtype)

        shape = (len(jax.devices()),) + inp.shape
        inp = np.expand_dims(inp, axis=0)
        out = jax.make_array_from_callback(shape, sharding, lambda _: inp)

        return out

    def in_jit(x, pspec):
        if isinstance(x, hax.NamedArray):
            arr = x.array
        else:
            arr = x
        arr = jax.lax.with_sharding_constraint(arr[valid_device_for_process], pspec)

        if isinstance(x, hax.NamedArray):
            return hax.named(arr, x.axis_names)
        else:
            return arr

    x = jax.tree.map(pre_jit, x)
    out = eqx.filter_jit(jax.tree.map)(in_jit, x, out_axis_specs, is_leaf=is_named_array)

    return out


def sharded_tree_size(
    tree, mesh: Optional[haliax.partitioning.MeshLike] | None = None, mapping: ResourceMapping | None = None
) -> int:
    """
    Returns the size of a sharded tree, in bytes. If the tree is sharded, this returns the size of a per-device shard.

    If mesh is None, uses the current mesh.
    If mapping is None, uses the current mapping.

    For named arrays, this uses the provided mesh and mapping to determine the sharding.
    For real jax.Arrays, uses their existing sharding.
    Inside jit or with ShapeDTypeStruct, see if there is a sharding. If not, assumes unsharded.
    For other arrays, assumes unsharded.

    Args:
        tree: the tree to measure
        mesh: the mesh to use for sharding. If None, uses the current mesh.
    """
    if mesh is None:
        mesh = jax.sharding.get_abstract_mesh()

    if mapping is None:
        mapping = haliax.partitioning.current_thread_local_mapping()

    def _mesh_axis_size(axis_name) -> int:
        if mesh is None:
            return 1
        return mesh.shape[axis_name]

    def _shards_for_pspec(pspec):
        if mesh is None or pspec is None:
            return 1

        count = 1
        for axis in pspec:
            if axis is None:
                continue
            if isinstance(axis, tuple):
                for sub_axis in axis:
                    count *= _mesh_axis_size(sub_axis)
            else:
                count *= _mesh_axis_size(axis)
        return count

    def _size(x):
        if isinstance(x, hax.NamedArray):
            pspec = haliax.partitioning.pspec_for(x, mapping)
            num_shards = _shards_for_pspec(pspec)
            x_a = x.array
            if hasattr(x_a, "nbytes"):
                return x_a.nbytes // num_shards
            else:
                return x_a.size * x_a.dtype.itemsize // num_shards
        elif is_jax_array_like(x):
            sharding = getattr(x, "sharding", None)
            pspec = getattr(sharding, "spec", None) if sharding is not None else None
            if pspec is None and sharding is not None:
                warnings.warn(
                    f"{x} has sharding {sharding} but no spec. Assuming unsharded. If you see this, please report a bug."
                )
            num_shards = _shards_for_pspec(pspec)

            # ShapeDtypeStruct doesn't have nbytes
            if hasattr(x, "nbytes"):
                total = x.nbytes
            else:
                shape = getattr(x, "shape", None)
                dtype = getattr(x, "dtype", None)
                if shape is None or dtype is None:
                    raise ValueError("Unable to determine byte size for JAX array-like leaf without shape/dtype")
                total = int(np.prod(shape)) * np.dtype(dtype).itemsize

            return total // num_shards if num_shards > 0 else total
        else:
            assert jnp.isscalar(x)
            return jnp.dtype(type(x)).itemsize

    return sum(jax.tree.leaves(jax.tree.map(_size, tree, is_leaf=is_named_array)))


def named_array_and_spec(leaf: hax.NamedArray) -> tuple[jax.Array, PartitionSpec]:
    """Resolve physical placement using the active model mapping."""
    return leaf.array, haliax.partitioning.pspec_for_axis(leaf.axes)


def named_restore_sharding(leaf: hax.NamedArray, mapping, mesh):
    """Resolve the underlying checkpoint array's placement from its logical axes."""
    sharding = haliax.partitioning.sharding_for_axis(leaf.axes, mapping, mesh)
    return jax.tree.map(lambda _: sharding, leaf)


def named_checkpoint_merge(init_and_merge, mapping, donate_args):
    """Compile the checkpoint merge function with the named parameter mapping."""
    return hax.named_jit(init_and_merge, axis_resources=mapping, out_axis_resources=mapping, donate_args=donate_args)
