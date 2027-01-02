# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import contextlib
from typing import Any, Callable, Optional, TypeVar

import jax
import numpy as np
from jax._src.mesh import get_concrete_mesh
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
from jaxtyping import PRNGKeyArray, PyTree


from levanter.gradients import is_arrayish

T = TypeVar("T", bound=PyTree)
L = TypeVar("L")


@contextlib.contextmanager
def use_cpu_device():
    """Temporarily sets the default device to CPU"""
    cpu = jax.local_devices(backend="cpu")[0]
    with jax.default_device(cpu):
        yield cpu


def _flatten_axis_resource(axis_resource: Any) -> tuple[str, ...]:
    if axis_resource is None:
        return ()
    if isinstance(axis_resource, str):
        return (axis_resource,)
    if isinstance(axis_resource, tuple | list):
        names: list[str] = []
        for axis in axis_resource:
            names.extend(_flatten_axis_resource(axis))
        return tuple(names)
    return ()


def axis_resource_is_explicit(mesh: Mesh, axis_resource: Any) -> bool:
    """Return True iff all axis names in ``axis_resource`` map to explicit mesh axes."""
    axis_types = dict(zip(mesh.axis_names, mesh.axis_types, strict=True))
    axis_names = _flatten_axis_resource(axis_resource)
    if len(axis_names) == 0:
        return False
    for axis_name in axis_names:
        axis_type = axis_types.get(axis_name)
        if axis_type is None or axis_type != AxisType.Explicit:
            return False
    return True


def parameter_count(model: PyTree):
    # especially with jax.vjp, we get duplicate arrays and want to uniq them
    # NB we need to use object identity here, mostly because of ShapedDtypeStruct
    leaves = {id(x): x for x in jax.tree_util.tree_leaves(model) if is_arrayish(x)}
    return sum(x.size for x in leaves.values())


def move_tree_to_memory_kind(tree: T, *, memory_kind: str) -> T:
    """Move JAX array leaves in ``tree`` to ``memory_kind`` while preserving structure."""

    def _move_leaf(leaf):
        if isinstance(leaf, jax.Array):
            sharding = getattr(leaf, "sharding", None)
            if sharding is None:
                # Traced leaves inside jit do not expose concrete sharding metadata.
                # Treat as no-op and rely on explicit `device_put(..., out_shardings=...)`
                # at jit boundaries when memory-kind transfers are required.
                return leaf
            if sharding.memory_kind == memory_kind:
                return leaf
            return jax.device_put(leaf, sharding.with_memory_kind(memory_kind))
        return leaf

    return jax.tree.map(_move_leaf, tree)


def key_iterator(key: PRNGKeyArray | int):
    if isinstance(key, int):
        key = jax.random.PRNGKey(key)
    while True:
        key, subkey = jax.random.split(key)
        yield subkey


def best_effort_sharding(shape, *, devices=None, mesh=None):
    """Choose a staging sharding across non-replica mesh axes when the shape permits."""
    if hasattr(shape, "shape"):
        shape = shape.shape

    if devices is None:
        devices = jax.devices()

    if mesh is None:
        # TODO: we shouldn't be getting a concrete mesh here. Need to fix/remove this whole function
        mesh = get_concrete_mesh()

    if mesh is None or mesh.empty:
        device_shape = (len(devices),)
        # we want to shard an array with shape shape across len(devices)
        # each axis in the array has to be divisible by the corresponding axis in device_shape, so
        # we iterate from the right, taking the gcd of the shape and the left-most axis of device_shape
        num_devices = device_shape[0]

        for i in range(len(shape) - 1, -1, -1):
            shape_i = shape[i]
            gcd = np.gcd(shape_i, num_devices)
            num_devices //= gcd
            device_shape = (num_devices, gcd) + device_shape[1:]

        device_mesh = np.array(devices).reshape(list(device_shape))
        axis_names = [f"d{i}" for i in range(len(shape))]
        mesh = Mesh(device_mesh, ["b"] + axis_names)
        sharding = NamedSharding(mesh, PartitionSpec(*axis_names))
        return sharding
    else:
        # This is a staging layout, not the model's final layout. Limiting staging to
        # `data` replicates an entire checkpoint when data=1 and context/expert carry
        # the model shards, exhausting HBM before the converter can reshard it.
        remaining_shape = list(shape)
        axis_sharding: list[list[str]] = [[] for _ in shape]
        for axis_name, axis_size in mesh.shape.items():
            if axis_name in {"replica", "replica_dcn"} or axis_size == 1:
                continue
            for i in range(len(shape) - 1, -1, -1):
                if remaining_shape[i] % axis_size == 0:
                    axis_sharding[i].append(axis_name)
                    remaining_shape[i] //= axis_size
                    break

        spec = PartitionSpec(*(tuple(axes) if len(axes) > 1 else axes[0] if axes else None for axes in axis_sharding))
        return NamedSharding(mesh, spec)


def estimated_free_device_memory(device=None) -> Optional[float]:
    """
    Returns free memory in GiB. If the device doesn't support memory stats, returns None. If no device is provided,
    sums across all devices.
    Args:
        device: if None, sums all devices

    Returns:

    """
    if device is not None:
        devices = [device]
    else:
        devices = jax.devices()

    total = 0.0
    for device in devices:
        stats = device.memory_stats()
        if stats is None:
            return None
        else:
            limit = stats.get("bytes_limit", None)
            if limit is None:
                return None

            in_use = stats.get("bytes_in_use", 0)

            total += (limit - in_use) // (1024.0**3)

    return total


def tree_broadcast_to(prefix: PyTree[L], t: T, *, is_leaf: Optional[Callable[[Any], bool]] = None) -> T:
    """
    Broadcasts a prefix tree to match the structure of a full tree. This is useful when you need to
    tree_map over t and prefix (using t as the leaves) but prefix is a tree prefix of t.
    """
    return jax.tree.map(
        # note the swap
        lambda pref, xtree: jax.tree.map(lambda x: pref, xtree, is_leaf=is_leaf),
        prefix,
        t,
        is_leaf=is_leaf,
    )
