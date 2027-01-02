# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from haliax.partitioning import ResourceAxis
from jax._src.mesh import get_concrete_mesh
from jax.sharding import AxisType

from levanter.utils import multihost
from levanter.utils.multihost import barrier_sync
from levanter.testing.devices import use_test_devices
from levanter.utils.named_sharding import sharded_tree_size
from levanter.utils.jax_utils import (
    axis_resource_is_explicit,
    best_effort_sharding,
    move_tree_to_memory_kind,
    tree_broadcast_to,
)
from levanter.utils.mesh import create_mesh_from_axis_specs


def _assert_can_put_with_sharding(array, sharding):
    try:
        jax.device_put(array, sharding)
    except ValueError:
        # assert False, f"Could not put array with shape {array.shape} with sharding {sharding}"
        raise AssertionError(f"Could not put array with shape {array.shape} with sharding {sharding}")


def test_best_effort_sharding_with_explicit_empty_mesh():
    array = np.arange(8).reshape(2, 4)
    mesh = get_concrete_mesh()
    assert mesh.empty
    sharding = best_effort_sharding(array.shape, mesh=mesh)
    np.testing.assert_array_equal(jax.device_put(array, sharding), array)


def test_best_effort_sharding():
    if len(jax.devices()) % 8 != 0:
        pytest.skip("Not enough devices")
    # 1D array, 8 devices
    array = np.arange(8)
    sharding = best_effort_sharding(array.shape)
    _assert_can_put_with_sharding(array, sharding)

    array = array.reshape(2, 4)
    sharding = best_effort_sharding(array.shape)
    _assert_can_put_with_sharding(array, sharding)

    array = array.reshape(4, 2)
    sharding = best_effort_sharding(array.shape)
    _assert_can_put_with_sharding(array, sharding)

    array = array.reshape(8, 1)
    sharding = best_effort_sharding(array.shape)
    _assert_can_put_with_sharding(array, sharding)

    array = array.reshape(1, 8)
    sharding = best_effort_sharding(array.shape)
    _assert_can_put_with_sharding(array, sharding)

    array = array.reshape(2, 2, 2)
    sharding = best_effort_sharding(array.shape)
    _assert_can_put_with_sharding(array, sharding)

    devices = jax.devices()[:6]

    array = array.reshape(2, 2, 2)
    sharding = best_effort_sharding(array.shape, devices=devices)
    _assert_can_put_with_sharding(array, sharding)


def test_sharded_tree_size_named_array_with_abstract_mesh():
    mesh = jax.sharding.AbstractMesh((2, 2), ("data", "model"))

    Batch = hax.Axis("batch", 8)
    Hidden = hax.Axis("hidden", 16)
    named_array = hax.ones((Batch, Hidden), dtype=jnp.float32)

    mapping = {"batch": ResourceAxis.DATA, "hidden": ResourceAxis.MODEL}

    per_device_bytes = sharded_tree_size(named_array, mesh=mesh, mapping=mapping)

    assert per_device_bytes == named_array.array.nbytes // 4


def test_sharded_tree_size_shape_dtype_struct_with_named_sharding():
    mesh = jax.sharding.AbstractMesh((4,), ("data",))
    spec = jax.sharding.PartitionSpec("data", None)
    sharding = jax.sharding.NamedSharding(mesh, spec)

    struct = jax.ShapeDtypeStruct((8, 4), jnp.float32, sharding=sharding)

    per_device_bytes = sharded_tree_size(struct, mesh=mesh)

    assert per_device_bytes == (8 * 4 * jnp.dtype(jnp.float32).itemsize) // 4


def test_sharded_tree_size_shape_dtype_struct_without_sharding():
    mesh = jax.sharding.AbstractMesh((4,), ("data",))
    struct = jax.ShapeDtypeStruct((8, 4), jnp.float32)

    per_device_bytes = sharded_tree_size(struct, mesh=mesh)

    assert per_device_bytes == (8 * 4 * jnp.dtype(jnp.float32).itemsize)


def test_sharded_tree_size_tuple_axis_partition_spec():
    mesh = jax.sharding.AbstractMesh((2, 2), ("data", "model"))
    spec = jax.sharding.PartitionSpec(("data", "model"), None)
    sharding = jax.sharding.NamedSharding(mesh, spec)

    struct = jax.ShapeDtypeStruct((8, 4), jnp.float32, sharding=sharding)

    per_device_bytes = sharded_tree_size(struct, mesh=mesh)

    assert per_device_bytes == (8 * 4 * jnp.dtype(jnp.float32).itemsize) // 4


@pytest.mark.tpu
@pytest.mark.parametrize("fsdp_size", [1, 2, 4, 8])
def test_best_effort_sharding_with_mesh(fsdp_size):
    if fsdp_size > len(jax.devices()):
        pytest.skip("Not enough devices")
    elif len(jax.devices()) % fsdp_size != 0:
        pytest.skip("Number of devices is not a multiple of fsdp_size")

    mesh = create_mesh_from_axis_specs(
        ici_axes={"replica": len(jax.devices()) // fsdp_size, "data": fsdp_size, "model": 1},
        dcn_axes={},
    )

    array = np.arange(8)
    sharding = best_effort_sharding(array.shape, mesh=mesh)
    _assert_can_put_with_sharding(array, sharding)

    array = array.reshape(2, 4)
    sharding = best_effort_sharding(array.shape, mesh=mesh)
    _assert_can_put_with_sharding(array, sharding)

    array = array.reshape(4, 2)
    sharding = best_effort_sharding(array.shape, mesh=mesh)
    _assert_can_put_with_sharding(array, sharding)

    array = array.reshape(8, 1)
    sharding = best_effort_sharding(array.shape, mesh=mesh)
    _assert_can_put_with_sharding(array, sharding)

    array = array.reshape(1, 8)
    sharding = best_effort_sharding(array.shape, mesh=mesh)
    _assert_can_put_with_sharding(array, sharding)

    array = array.reshape(2, 2, 2)
    sharding = best_effort_sharding(array.shape, mesh=mesh)
    _assert_can_put_with_sharding(array, sharding)


@pytest.mark.multidevice
def test_best_effort_sharding_uses_context_and_expert_for_checkpoint_staging():
    with use_test_devices(4) as devices:
        mesh = create_mesh_from_axis_specs(
            ici_axes={"data": 1, "context": 2, "expert": 2, "model": 1},
            dcn_axes={},
            devices=devices,
            axis_types=(AxisType.Explicit,) * 4,
        )
        shape = (8, 16, 32)
        sharding = best_effort_sharding(shape, mesh=mesh)
        staged = jax.device_put(np.arange(np.prod(shape)).reshape(shape), sharding)
        assert len(staged.addressable_shards) == 4
        assert all(shard.data.size == np.prod(shape) // 4 for shard in staged.addressable_shards)
        assert {"context", "expert"} == set().union(
            *(entry if isinstance(entry, tuple) else (entry,) for entry in sharding.spec if entry is not None)
        )


def test_tree_broadcast_to_simple():

    # Test with simple nested dicts
    prefix = {"a": 1, "b": 2}
    target = {"a": {"x": 10, "y": 20}, "b": {"z": 30}}
    result = tree_broadcast_to(prefix, target)

    assert result == {"a": {"x": 1, "y": 1}, "b": {"z": 2}}

    # Test with lists
    prefix = [1, 2]
    target = [[10, 20], [30, 40]]
    result = tree_broadcast_to(prefix, target)

    assert result == [[1, 1], [2, 2]]

    # Test with tuples
    prefix = (1, 2)
    target = ((10, 20), (30, 40))
    result = tree_broadcast_to(prefix, target)

    assert result == ((1, 1), (2, 2))


def test_tree_broadcast_to_mixed_types():

    # Test with mixed types
    prefix = {"a": 1, "b": 2}
    target = {"a": [10, 20], "b": {"x": 30, "y": 40}}
    result = tree_broadcast_to(prefix, target)

    assert result == {"a": [1, 1], "b": {"x": 2, "y": 2}}


def test_tree_broadcast_to_with_equinox():
    class SimpleModule(eqx.Module):
        weight: jnp.ndarray
        bias: jnp.ndarray

        def __init__(self, key):
            self.weight = jnp.ones((2, 2))
            self.bias = jnp.ones(2)

    # Create a module and a target tree
    key = jax.random.PRNGKey(0)
    module = SimpleModule(key)
    target = {"module": module, "other": {"x": 1, "y": 2}}

    # Test broadcasting a scalar
    prefix = 42
    result = tree_broadcast_to(prefix, target)

    assert result["module"].weight == 42
    assert result["module"].bias == 42
    assert result["other"]["x"] == 42
    assert result["other"]["y"] == 42

    # Test broadcasting a dict
    prefix = {"module": 1, "other": 2}
    result = tree_broadcast_to(prefix, target)

    assert result["module"].weight == 1
    assert result["module"].bias == 1
    assert result["other"]["x"] == 2
    assert result["other"]["y"] == 2


def test_tree_broadcast_to_edge_cases():

    # Test with empty trees
    prefix = None
    target = {"a": {}, "b": {}}
    result = tree_broadcast_to(prefix, target, is_leaf=lambda x: x is None)
    assert result == {"a": {}, "b": {}}

    # Test with None values
    prefix = {"a": None, "b": 2}
    target = {"a": {"x": 10}, "b": {"y": 20}}
    result = tree_broadcast_to(prefix, target, is_leaf=lambda x: x is None)
    assert result == {"a": {"x": None}, "b": {"y": 2}}

    # Test with is_leaf function
    def is_leaf(x):
        return isinstance(x, list)

    prefix = [1, 2]
    target = {"a": [10, 20], "b": [30, 40]}
    result = tree_broadcast_to(prefix, target, is_leaf=is_leaf)
    assert result == {"a": [1, 2], "b": [1, 2]}


def test_axis_resource_is_explicit():
    mesh = jax.sharding.AbstractMesh(
        (2, 2),
        ("data", "model"),
        axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto),
    )

    assert axis_resource_is_explicit(mesh, "data")
    assert not axis_resource_is_explicit(mesh, "model")
    assert not axis_resource_is_explicit(mesh, ("data", "model"))
    assert not axis_resource_is_explicit(mesh, None)
    assert not axis_resource_is_explicit(mesh, "unknown")


@pytest.mark.tpu
def test_move_tree_to_memory_kind():
    x = jnp.arange(4)
    tree = {"a": x, "b": 3}

    moved = move_tree_to_memory_kind(tree, memory_kind="pinned_host")
    assert moved["a"].sharding.memory_kind == "pinned_host"
    assert moved["b"] == 3

    moved_again = move_tree_to_memory_kind(moved, memory_kind="pinned_host")
    assert moved_again["a"] is moved["a"]


@pytest.mark.tpu
def test_move_tree_to_memory_kind_is_noop_inside_jit():
    @jax.jit
    def move_inside_jit(x):
        return move_tree_to_memory_kind(x, memory_kind="pinned_host")

    x = jnp.arange(4)
    y = move_inside_jit(x)
    np.testing.assert_array_equal(np.asarray(y), np.asarray(x))
    assert y.sharding.memory_kind == x.sharding.memory_kind


class _RecordingClient:
    def __init__(self):
        self.calls = []

    def wait_at_barrier(self, barrier_id, timeout_in_ms):
        self.calls.append((barrier_id, timeout_in_ms))


@pytest.fixture
def multiprocess_client(monkeypatch):
    client = _RecordingClient()
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    monkeypatch.setattr(multihost.jax_distributed.global_state, "client", client, raising=False)
    return client


def test_barrier_sync_does_not_reuse_a_barrier_id(multiprocess_client):
    """Barriers are one-shot, so repeated calls must not collide on an id."""
    barrier_sync(timeout=1.0)
    barrier_sync(timeout=1.0)

    first, second = (barrier_id for barrier_id, _ in multiprocess_client.calls)
    assert first != second


def test_multihost_allgather_can_use_a_pipeline_stage_without_world_rank_zero(monkeypatch):
    context = threading.local()
    condition = threading.Condition()
    values = {}
    arrived = {}

    class Coordinator:
        def key_value_set(self, key, value):
            with condition:
                values[key] = value
                condition.notify_all()

        def wait_at_barrier(self, barrier_id, timeout_in_ms, process_ids):
            assert process_ids == (1, 2)
            with condition:
                arrived.setdefault(barrier_id, set()).add(context.rank)
                condition.notify_all()
                assert condition.wait_for(lambda: arrived[barrier_id] == {1, 2}, timeout=timeout_in_ms / 1000)

        def blocking_key_value_get(self, key, timeout_in_ms):
            with condition:
                assert condition.wait_for(lambda: key in values, timeout=timeout_in_ms / 1000)
                return values[key]

    monkeypatch.setattr(jax, "process_count", lambda: 3)
    monkeypatch.setattr(jax, "process_index", lambda: context.rank)
    monkeypatch.setattr(multihost.jax_distributed.global_state, "client", Coordinator(), raising=False)
    monkeypatch.setattr(multihost, "_group_sync_counters", defaultdict(int))

    def gather(rank):
        context.rank = rank
        return multihost.multihost_allgather_sync({"rank": rank}, process_ids=(1, 2))

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(gather, (1, 2)))

    assert results == [[{"rank": 1}, {"rank": 2}]] * 2
