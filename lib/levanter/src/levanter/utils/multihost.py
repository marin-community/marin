# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Coordinate JAX processes through the distributed runtime."""

import json
import threading
from collections import defaultdict
from typing import Optional, Sequence, TypeVar

import jax
import jax._src.distributed as jax_distributed
import numpy as np
from jax.experimental import multihost_utils

X = TypeVar("X")

_sync_counter = 0
# Barrier IDs advance separately for each group; other pipeline stages may enter
# a different number of collectives. The process key also supports local simulations.
_group_sync_counters: dict[tuple[int, tuple[int, ...]], int] = defaultdict(int)
_group_sync_mutex = threading.Lock()


def multihost_broadcast_sync(obj: X, is_source: Optional[bool] = None, timeout: float = 200.0) -> X:
    """
    Uses jax's unpublished distributed api to sync a value across hosts using json dump. If is_source is None, then
    process_index 0 is the source.
    """
    global _sync_counter
    key = f"LEVANTER_MULTIHOST_BROADCAST_SYNC{_sync_counter}"
    if is_source is None:
        is_source = jax.process_index() == 0

    if jax.process_count() == 1:
        return obj

    client = jax_distributed.global_state.client

    if client is None:
        # Some TPU runtimes provide collectives without a distributed key-value client.
        serialized = json.dumps(obj).encode("utf-8") if is_source else b""
        length = multihost_utils.broadcast_one_to_all(np.array([len(serialized)], np.int32), is_source=is_source)
        payload = np.frombuffer(serialized, dtype=np.uint8) if is_source else np.zeros(int(length.item()), np.uint8)
        return json.loads(multihost_utils.broadcast_one_to_all(payload, is_source=is_source).tobytes())

    if is_source:
        serialized = json.dumps(obj)
        client.key_value_set(key, serialized)

    client.wait_at_barrier(f"multihost_broadcast_sync{_sync_counter}", timeout_in_ms=int(timeout * 1000.0))

    if not is_source:
        serialized = client.blocking_key_value_get(key, timeout_in_ms=int(timeout * 1000.0))
        obj = json.loads(serialized)

    _sync_counter += 1
    return obj


def multihost_allgather_sync(obj: X, timeout: float = 200.0, *, process_ids: Sequence[int] | None = None) -> list[X]:
    """Exchange a JSON-serializable value among all or selected JAX processes."""
    global _sync_counter
    process_count = jax.process_count()
    participants = tuple(range(process_count)) if process_ids is None else tuple(sorted(set(process_ids)))
    if jax.process_index() not in participants:
        raise ValueError(f"process {jax.process_index()} is not in allgather participants {participants}")
    if len(participants) == 1:
        return [obj]

    client = jax_distributed.global_state.client
    if client is None:
        raise RuntimeError("multihost_allgather_sync requires jax distributed client to be initialized")

    if process_ids is None:
        sequence = _sync_counter
        key = f"LEVANTER_MULTIHOST_ALLGATHER_SYNC{sequence}"
        barrier = f"multihost_allgather_sync{sequence}"
    else:
        counter_key = (jax.process_index(), participants)
        with _group_sync_mutex:
            sequence = _group_sync_counters[counter_key]
            _group_sync_counters[counter_key] += 1
        group = "-".join(map(str, participants))
        key = f"LEVANTER_MULTIHOST_GROUP_ALLGATHER_SYNC/{group}/{sequence}"
        barrier = f"multihost_group_allgather_sync/{group}/{sequence}"
    client.key_value_set(f"{key}/{jax.process_index()}", json.dumps(obj))
    if process_ids is None:
        client.wait_at_barrier(barrier, timeout_in_ms=int(timeout * 1000.0))
    else:
        client.wait_at_barrier(barrier, timeout_in_ms=int(timeout * 1000.0), process_ids=participants)

    gathered = [
        json.loads(client.blocking_key_value_get(f"{key}/{process_index}", timeout_in_ms=int(timeout * 1000.0)))
        for process_index in participants
    ]
    if process_ids is None:
        _sync_counter += 1
    return gathered


def barrier_sync_named(barrier_id: str, timeout: float = 200):
    """Wait for every process at ``barrier_id``, raising once ``timeout`` seconds elapse.

    Barriers are one-shot, so a caller that barriers repeatedly must vary the id. Prefer this over
    a device collective such as ``jax.experimental.multihost_utils.sync_global_devices``, which
    cannot be cancelled and so waits indefinitely when one process is late.
    """
    if jax.process_count() == 1:
        return

    try:
        from jaxlib.xla_extension import DistributedRuntimeClient  # noqa: PLC0415  # guarded: jaxlib version fallback
    except ModuleNotFoundError:  # jaxlib>=0.6.2
        from jax._src.lib import _jax as _jax_lib  # noqa: PLC0415  # guarded: jaxlib version fallback

        DistributedRuntimeClient = _jax_lib.DistributedRuntimeClient

    client: Optional[DistributedRuntimeClient] = jax_distributed.global_state.client

    if client is None:
        raise RuntimeError("barrier_sync_named requires jax distributed client to be initialized")

    client.wait_at_barrier(barrier_id, timeout_in_ms=int(timeout * 1000.0))


def barrier_sync(timeout: float = 200):
    """
    Uses jax's unpublished distributed api to wait for all processes to reach a barrier. This is useful for ensuring
    that all processes have reached a certain point in the code before continuing.

    The barrier id comes from a process-local counter, so every process must reach this call the
    same number of times. Use :func:`barrier_sync_named` where that cannot be guaranteed.
    """
    global _sync_counter
    if jax.process_count() == 1:
        return

    _sync_counter += 1
    barrier_sync_named(f"levanter_barrier_sync_{_sync_counter}", timeout=timeout)
