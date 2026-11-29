# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint scenarios that need more devices or processes than the test runtime has.

The XLA device count is fixed for the life of a process, so the scenarios spawn fresh
interpreters for eight-device sharding and for two-process saves and restores. A spawned child
imports the module its target came from, so the scenarios live on the installed package where
any interpreter can import them regardless of its working directory.
"""

import contextlib
import multiprocessing
import os
import pathlib
import socket
import threading
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import tensorstore as ts
from jax.experimental import multihost_utils
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from levanter import tensorstore_serialization
from levanter.tensorstore_serialization import (
    ReplicaRestoreMode,
    TensorStoreReadConfig,
    TensorStoreWriteConfig,
    _replica_staging_sharding,
    _shard_write_region,
    plan_array_write,
    tree_deserialize_leaves_tensorstore,
    tree_serialize_leaves_tensorstore,
)
from levanter.utils.jax_utils import barrier_sync

EIGHT_DEVICE_COUNT = 8
DISTRIBUTED_PROCESS_COUNT = 2
DISTRIBUTED_ARRAY_SIZE = 4096
_CHUNK_READ_METRIC = "/tensorstore/cache/chunk_cache/reads"
_LOOPBACK_ADDRESS = "127.0.0.1"
# Remove inherited proxy settings so children can reach the loopback coordinator.
_PROXY_ENV_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
_PINNED_HOST_MEMORY_KIND = "pinned_host"
_SHARED_ARRAY_NAMES = ("a", "b", "c")
_MANIFEST_LOCK = f"manifest.ocdbt{tensorstore_serialization._LOCK_FILE_SUFFIX}"
# A 4-byte commit that ignores the lock finishes within this. The commit future does not
# report when TensorStore's own retry has reached the lock file, so this is the deadline
# for which the commit must still be pending. A hang past it fails the test.
_LOCK_CONTENTION_DEADLINE_SECONDS = 2.0
_COMMIT_DEADLINE_SECONDS = 30.0
# Process 0 writes this host leaf and its half of the shared array, so it spills past the budget.
# The other process writes only its half, which fits, so the two processes take different paths.
_UNEVEN_SHARED = 8
_UNEVEN_HOST = 16
_UNEVEN_BUDGET = 32
# Small enough that every array is worth splitting, so these exercise the split path.
SPLIT_CONFIG = TensorStoreWriteConfig(min_replica_slice_bytes=1, max_chunk_bytes=4096)


def _cpu_device_environment(device_count: int) -> dict[str, str]:
    return {"XLA_FLAGS": f"--xla_force_host_platform_device_count={device_count}", "JAX_PLATFORMS": "cpu"}


def run_on_eight_devices(scenario):
    """Run ``scenario`` in a spawned interpreter, re-raising whatever it raises."""
    with mock.patch.dict(os.environ, _cpu_device_environment(EIGHT_DEVICE_COUNT)):
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            return pool.submit(scenario).result()


def _tensorstore_chunk_reads() -> int:
    metrics = ts.experimental_collect_matching_metrics(_CHUNK_READ_METRIC, include_zero_metrics=True)
    return sum(
        value["value"] for metric in metrics if metric["name"] == _CHUNK_READ_METRIC for value in metric["values"]
    )


@dataclass(frozen=True)
class _DistributedRestoreResult:
    arrays: dict[str, np.ndarray]
    memory_kinds: frozenset[str]
    tensorstore_chunk_reads: int


@contextlib.contextmanager
def _distributed_process(process_id: int, coordinator: str):
    for name in _PROXY_ENV_VARS:
        os.environ.pop(name, None)
    jax.distributed.initialize(
        coordinator_address=coordinator,
        num_processes=DISTRIBUTED_PROCESS_COUNT,
        process_id=process_id,
        local_device_ids=[process_id],
    )
    try:
        yield
    finally:
        jax.distributed.shutdown()


def _run_on_distributed_processes(scenario, *args) -> list:
    """Run ``scenario(process_id, coordinator, *args)`` in one spawned one-CPU-device process per rank."""
    with socket.socket() as listener:
        listener.bind((_LOOPBACK_ADDRESS, 0))
        port = listener.getsockname()[1]
    coordinator = f"{_LOOPBACK_ADDRESS}:{port}"

    with mock.patch.dict(os.environ, _cpu_device_environment(DISTRIBUTED_PROCESS_COUNT)):
        with ProcessPoolExecutor(
            max_workers=DISTRIBUTED_PROCESS_COUNT, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = [
                pool.submit(scenario, process_id, coordinator, *args)
                for process_id in range(DISTRIBUTED_PROCESS_COUNT)
            ]
            return [future.result() for future in futures]


def _distributed_restore(process_id: int, coordinator: str, checkpoint_path: str) -> _DistributedRestoreResult:
    with _distributed_process(process_id, coordinator):
        mesh = Mesh(np.array(jax.devices()), ("replica",))
        sharding = NamedSharding(mesh, P())
        pinned = sharding.with_memory_kind(_PINNED_HOST_MEMORY_KIND)

        with jax.set_mesh(mesh):
            before = _tensorstore_chunk_reads()
            restored = tree_deserialize_leaves_tensorstore(
                checkpoint_path,
                {
                    name: jax.ShapeDtypeStruct((DISTRIBUTED_ARRAY_SIZE,), jnp.float32, sharding=pinned)
                    for name in ("a", "c")
                },
            )
            after = _tensorstore_chunk_reads()
            on_device = {name: jax.device_put(array, sharding) for name, array in restored.items()}
            return _DistributedRestoreResult(
                arrays={name: np.asarray(array) for name, array in on_device.items()},
                memory_kinds=frozenset(array.sharding.memory_kind for array in restored.values()),
                tensorstore_chunk_reads=after - before,
            )


def replica_aware_restore_across_processes() -> None:
    with TemporaryDirectory() as tmpdir:
        expected = {
            "a": np.arange(DISTRIBUTED_ARRAY_SIZE, dtype=np.float32),
            "c": np.arange(DISTRIBUTED_ARRAY_SIZE, dtype=np.float32) + 1,
        }
        tree_serialize_leaves_tensorstore(tmpdir, expected)
        results = _run_on_distributed_processes(_distributed_restore, tmpdir)

    for result in results:
        for name in expected:
            np.testing.assert_array_equal(result.arrays[name], expected[name])
        assert result.memory_kinds == {_PINNED_HOST_MEMORY_KIND}
    assert sum(result.tensorstore_chunk_reads for result in results) == len(expected)


def _save_halves(checkpoint_path: str, split: NamedSharding, values: np.ndarray) -> None:
    # Each process holds, and so must write, half of every array.
    source = {
        name: jax.make_array_from_callback(values.shape, split, lambda index, o=offset: values[index] + o)
        for offset, name in enumerate(_SHARED_ARRAY_NAMES)
    }
    tree_serialize_leaves_tensorstore(checkpoint_path, source)


def _resave_after_interrupted_save(process_id: int, coordinator: str, checkpoint_path: str) -> np.ndarray:
    with _distributed_process(process_id, coordinator):
        mesh = Mesh(np.array(jax.devices()), ("replica",))
        split = NamedSharding(mesh, P("replica"))
        values = np.arange(DISTRIBUTED_ARRAY_SIZE, dtype=np.float32)
        with jax.set_mesh(mesh):
            _save_halves(checkpoint_path, split, -values)
            # A save killed mid-commit leaves its lock file behind; a resumed run that reaches the
            # same step saves to the same directory again.
            if process_id == 0:
                pathlib.Path(checkpoint_path, _MANIFEST_LOCK).touch()
            barrier_sync()
            _save_halves(checkpoint_path, split, values)
            restored = tree_deserialize_leaves_tensorstore(
                checkpoint_path,
                {
                    name: jax.ShapeDtypeStruct(values.shape, values.dtype, sharding=split)
                    for name in _SHARED_ARRAY_NAMES
                },
            )
            return np.stack(
                [
                    np.asarray(multihost_utils.process_allgather(restored[name], tiled=True))
                    for name in _SHARED_ARRAY_NAMES
                ]
            )


def resave_after_interrupted_save_across_processes() -> list[np.ndarray]:
    """Save to a local directory twice from two processes, with a lock file abandoned in between."""
    with TemporaryDirectory() as tmpdir:
        return _run_on_distributed_processes(_resave_after_interrupted_save, f"{tmpdir}/step-10")


def _fitting_multi_process_save(process_id: int, coordinator: str, checkpoint_path: str) -> np.ndarray:
    with _distributed_process(process_id, coordinator):
        mesh = Mesh(np.array(jax.devices()), ("replica",))
        split = NamedSharding(mesh, P("replica"))
        values = np.arange(DISTRIBUTED_ARRAY_SIZE, dtype=np.float32)
        with jax.set_mesh(mesh):
            _save_halves(checkpoint_path, split, values)
            restored = tree_deserialize_leaves_tensorstore(
                checkpoint_path,
                {
                    name: jax.ShapeDtypeStruct(values.shape, values.dtype, sharding=split)
                    for name in _SHARED_ARRAY_NAMES
                },
            )
            return np.stack(
                [
                    np.asarray(multihost_utils.process_allgather(restored[name], tiled=True))
                    for name in _SHARED_ARRAY_NAMES
                ]
            )


def fitting_multi_process_save_manifest_versions() -> tuple[int, list[np.ndarray]]:
    """Save three arrays fitting the staging budget across two processes and return OCDBT generation count."""
    with TemporaryDirectory() as tmpdir:
        checkpoint_path = f"{tmpdir}/step-10"
        restored = _run_on_distributed_processes(_fitting_multi_process_save, checkpoint_path)
        base = ts.KvStore.open({"driver": "file", "path": checkpoint_path}).result()
        manifest = ts.ocdbt.dump(base).result()
        return manifest["versions"][-1]["generation_number"], restored


def _save_and_restore_a_bare_array(process_id: int, coordinator: str, checkpoint_path: str) -> np.ndarray:
    with _distributed_process(process_id, coordinator):
        mesh = Mesh(np.array(jax.devices()), ("replica",))
        split = NamedSharding(mesh, P("replica"))
        values = np.arange(DISTRIBUTED_ARRAY_SIZE, dtype=np.float32)
        with jax.set_mesh(mesh):
            source = jax.make_array_from_callback(values.shape, split, lambda index: values[index])
            tree_serialize_leaves_tensorstore(checkpoint_path, source)
            restored = tree_deserialize_leaves_tensorstore(
                checkpoint_path, jax.ShapeDtypeStruct(values.shape, values.dtype, sharding=split)
            )
            return np.asarray(multihost_utils.process_allgather(restored, tiled=True))


def bare_array_roundtrip_across_processes() -> list[np.ndarray]:
    """Save a PyTree that is a single array to a local directory from two processes, then restore it."""
    with TemporaryDirectory() as tmpdir:
        return _run_on_distributed_processes(_save_and_restore_a_bare_array, f"{tmpdir}/step-10")


def _commit_waits_for_held_lock(process_id: int, coordinator: str, checkpoint_path: str) -> bool | None:
    with _distributed_process(process_id, coordinator):
        config = TensorStoreWriteConfig()
        # The context a multi-process save to this path commits under. Every process builds it,
        # since asking for the process count brings up the backend, which waits for all of them.
        context = tensorstore_serialization._tensorstore_write_context(
            config, tensorstore_serialization._file_io_locking(config, checkpoint_path)
        )
        if process_id != 0:
            return None
        spec = {
            "driver": "zarr3",
            "kvstore": {"driver": "ocdbt", "base": f"file://{checkpoint_path}"},
            "metadata": {"shape": [1], "data_type": "float32"},
            "create": True,
        }
        store = ts.open(spec, context=context).result()
        store.write(np.zeros(1, np.float32)).result()

        # Another node's commit holds the manifest lock, which this node cannot see as an OS lock.
        lock = pathlib.Path(checkpoint_path, _MANIFEST_LOCK)
        lock.touch()
        started = threading.Event()
        finished = threading.Event()

        def commit():
            started.set()
            store.write(np.ones(1, np.float32)).result()
            finished.set()

        writer = threading.Thread(target=commit)
        writer.start()
        if not started.wait(timeout=_COMMIT_DEADLINE_SECONDS):
            writer.join(timeout=1)
            return False
        # Still pending when this returns: the commit did not finish while the lock file existed.
        # A commit that ignores the lock and is slower than the deadline can still look pending.
        blocked = not finished.wait(timeout=_LOCK_CONTENTION_DEADLINE_SECONDS)
        if not blocked or not lock.exists():
            writer.join()
            return False
        lock.unlink()
        committed = finished.wait(timeout=_COMMIT_DEADLINE_SECONDS)
        writer.join()
        return committed


def _save_uneven_staged_bytes(
    process_id: int, coordinator: str, checkpoint_path: str
) -> tuple[np.ndarray, np.ndarray]:
    with _distributed_process(process_id, coordinator):
        mesh = Mesh(np.array(jax.devices()), ("replica",))
        split = NamedSharding(mesh, P("replica"))
        values = np.arange(_UNEVEN_SHARED, dtype=np.float32)
        host = np.arange(_UNEVEN_HOST, dtype=np.float32)
        source = {
            "shared": jax.make_array_from_callback(values.shape, split, lambda index: values[index]),
            "host": host,
        }
        with jax.set_mesh(mesh):
            tree_serialize_leaves_tensorstore(
                checkpoint_path,
                source,
                write_config=TensorStoreWriteConfig(max_staged_host_bytes=_UNEVEN_BUDGET),
            )
            restored = tree_deserialize_leaves_tensorstore(
                checkpoint_path,
                {
                    "shared": jax.ShapeDtypeStruct(values.shape, values.dtype, sharding=split),
                    "host": jax.ShapeDtypeStruct(host.shape, host.dtype, sharding=NamedSharding(mesh, P())),
                },
            )
            shared = np.asarray(multihost_utils.process_allgather(restored["shared"], tiled=True))
            return shared, np.asarray(restored["host"])


def uneven_staged_bytes_save_across_processes() -> list[tuple[np.ndarray, np.ndarray]]:
    """Save from two processes whose staged bytes fall on opposite sides of the budget.

    Process 0 writes a host leaf the other process skips, so the two take different commit
    paths. Both must reach the metadata barrier, or the save hangs.
    """
    with TemporaryDirectory() as tmpdir:
        return _run_on_distributed_processes(_save_uneven_staged_bytes, f"{tmpdir}/step")


def commit_waits_for_held_lock_across_processes() -> bool:
    """Whether a multi-process save's commit to a local path waits for another writer's lock file."""
    with TemporaryDirectory() as tmpdir:
        results = _run_on_distributed_processes(_commit_waits_for_held_lock, tmpdir)
    return results[0]


def _mesh(shape: tuple[int, int] = (2, 4)) -> Mesh:
    assert jax.device_count() == EIGHT_DEVICE_COUNT, jax.device_count()
    return Mesh(np.array(jax.devices()).reshape(*shape), ("replica", "expert"))


def _writers_and_coverage(arr, plan) -> tuple[int, np.ndarray]:
    """How many devices write ``arr``, and how many times each of its elements is written."""
    times_written = np.zeros(arr.shape, dtype=int)
    writers = 0
    for shard in arr.addressable_shards:
        region = _shard_write_region(shard, plan)
        if region is None:
            continue
        writers += 1
        times_written[region.index] += 1
    return writers, times_written


def disjoint_slices_cover_the_array():
    mesh = _mesh()
    # spec -> how many of the 8 devices should write part of the array
    cases = {
        "replicated": (P(None, None), 8),
        "sharded_over_expert": (P("expert", None), 8),
        "fully_sharded": (P(("replica", "expert"), None), 8),
    }
    for name, (spec, expected_writers) in cases.items():
        arr = jax.device_put(jnp.arange(64 * 16, dtype=jnp.float32).reshape(64, 16), NamedSharding(mesh, spec))

        writers, times_written = _writers_and_coverage(arr, plan_array_write(name, arr, SPLIT_CONFIG))

        assert writers == expected_writers, (name, writers)
        assert (times_written == 1).all(), (name, "every byte written exactly once")


def replicated_arrays_survive_a_roundtrip():
    mesh = _mesh()
    with jax.set_mesh(mesh):
        source = {
            "replicated": jax.device_put(
                jax.random.normal(jax.random.PRNGKey(0), (64, 16)), NamedSharding(mesh, P(None, None))
            ),
            "sharded": jax.device_put(
                jax.random.normal(jax.random.PRNGKey(1), (64, 16)), NamedSharding(mesh, P("expert", None))
            ),
            "scalar": jnp.array(7),
        }

        with TemporaryDirectory() as tmpdir:
            tree_serialize_leaves_tensorstore(tmpdir, source, write_config=SPLIT_CONFIG)
            restored = tree_deserialize_leaves_tensorstore(tmpdir, {k: jnp.zeros_like(v) for k, v in source.items()})

        for key, value in source.items():
            assert jnp.array_equal(restored[key], value), key


def replica_aware_restore_reads_each_shard_once():
    mesh = _mesh()
    sharding = NamedSharding(mesh, P("expert", None))
    # -0.0, a NaN payload, a subnormal, and 1.0 catch arithmetic restore reductions.
    bit_patterns = np.array([0x80000000, 0x7FC00001, 0x00000001, 0x3F800000], dtype=np.uint32)
    source_bits = np.tile(bit_patterns, 64 * 16 // len(bit_patterns)).reshape(64, 16)
    source = jax.device_put(source_bits.view(np.float32), sharding)
    pinned = sharding.with_memory_kind(_PINNED_HOST_MEMORY_KIND)
    staging = _replica_staging_sharding(pinned, source.shape)
    assert staging is not None
    assert staging.memory_kind == sharding.memory_kind

    with jax.set_mesh(mesh), TemporaryDirectory() as tmpdir:
        tree_serialize_leaves_tensorstore(tmpdir, {"expert": source}, write_config=SPLIT_CONFIG)
        before = _tensorstore_chunk_reads()
        restored = tree_deserialize_leaves_tensorstore(
            tmpdir,
            {"expert": jax.ShapeDtypeStruct(source.shape, source.dtype, sharding=pinned)},
        )["expert"]
        after = _tensorstore_chunk_reads()
        control_before = _tensorstore_chunk_reads()
        tree_deserialize_leaves_tensorstore(
            tmpdir,
            {"expert": jax.ShapeDtypeStruct(source.shape, source.dtype, sharding=pinned)},
            read_config=TensorStoreReadConfig(replica_mode=ReplicaRestoreMode.EVERY_REPLICA),
        )
        control_after = _tensorstore_chunk_reads()

    assert after - before == 8
    assert control_after - control_before == 16
    assert restored.sharding.memory_kind == _PINNED_HOST_MEMORY_KIND
    on_device = jax.device_put(restored, sharding)
    np.testing.assert_array_equal(np.asarray(on_device).view(np.uint32), source_bits)


def a_checkpoint_loads_on_another_mesh():
    write_mesh = _mesh()
    read_mesh = _mesh(shape=(1, 8))
    with TemporaryDirectory() as tmpdir:
        with jax.set_mesh(write_mesh):
            written = jax.device_put(
                jax.random.normal(jax.random.PRNGKey(0), (64, 16)), NamedSharding(write_mesh, P(None, None))
            )
            tree_serialize_leaves_tensorstore(tmpdir, {"embed": written}, write_config=SPLIT_CONFIG)
            expected = np.asarray(written)

        with jax.set_mesh(read_mesh):
            target = {"embed": jax.device_put(jnp.zeros((64, 16)), NamedSharding(read_mesh, P("expert", None)))}

            restored = tree_deserialize_leaves_tensorstore(tmpdir, target)

            assert np.array_equal(np.asarray(restored["embed"]), expected)
            assert restored["embed"].sharding.spec == P("expert", None)


def small_arrays_are_not_split():
    mesh = _mesh()
    arr = jax.device_put(jnp.arange(64 * 16, dtype=jnp.float32).reshape(64, 16), NamedSharding(mesh, P(None, None)))

    # 4 KiB array, 8 replicas: a 1 MiB floor means splitting is not worth it.
    plan = plan_array_write("w", arr, TensorStoreWriteConfig(min_replica_slice_bytes=1024**2))
    assert plan.split_axis is None, plan
    assert plan.write_replicas == 1, plan
    assert _writers_and_coverage(arr, plan)[0] == 1

    # max_write_replicas caps the fan-out without disabling the split.
    capped = plan_array_write("w", arr, TensorStoreWriteConfig(min_replica_slice_bytes=1, max_write_replicas=2))
    assert capped.write_replicas == 2, capped
    assert _writers_and_coverage(arr, capped)[0] == 2


def a_replica_count_that_divides_nothing_still_splits():
    mesh = _mesh()
    # Neither 8 nor 7 divides an axis of a (12, 20) shard. 6 divides the first.
    arr = jax.device_put(jnp.arange(12 * 20, dtype=jnp.float32).reshape(12, 20), NamedSharding(mesh, P(None, None)))

    plan = plan_array_write("w", arr, SPLIT_CONFIG)

    assert plan.write_replicas == 6, plan
    assert plan.split_axis == 0, plan
    assert (_writers_and_coverage(arr, plan)[1] == 1).all(), "every byte written exactly once"


def un_splittable_arrays_spread_over_replicas():
    mesh = _mesh()
    # 11 is prime and above the replica count, so no split applies at any width.
    arr = jax.device_put(jnp.arange(11, dtype=jnp.float32), NamedSharding(mesh, P(None)))

    writers = set()
    for path in [f"w{i}" for i in range(20)]:
        plan = plan_array_write(path, arr, SPLIT_CONFIG)
        assert plan.write_replicas == 1, plan
        written = [s.replica_id for s in arr.addressable_shards if _shard_write_region(s, plan) is not None]
        assert len(written) == 1, (path, written)
        writers.add(written[0])

    assert len(writers) > 1, f"20 arrays all landed on replica {writers}"
