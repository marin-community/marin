# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run a single-host publication transport check with the native learner environment."""

import os
import socket
import sys
from dataclasses import asdict
from importlib.metadata import version

import jax
import numpy as np
import torch
import torch.distributed as dist
from jax.experimental import multihost_utils
from levanter.grug.sharding import compact_grug_mesh
from skyrl_train.weight_sync.expert_block.groups import (
    Rendezvous,
    RendezvousStore,
    create_groups,
    destroy_groups,
    warm_groups,
)
from skyrl_train.weight_sync.expert_block.nccl_runtime import nccl_runtime
from skyrl_train.weight_sync.expert_block.schedule import Group

from experiments.post_training.mochi_levanter.initialization import configure_hero_runtime, verify_expert_transport
from experiments.post_training.mochi_levanter.sync_benchmark_process import GPUS_PER_HOST, LearnerHost, serve
from experiments.post_training.mochi_levanter.transfer import _torch_device

_TIMEOUT = 180


def check_rank(method: str, payload: dict) -> dict | None:
    """Cross-check JAX and Torch collectives on the same DLPack buffer."""
    if method == "shutdown":
        jax.distributed.shutdown()
        return None
    rank = payload["rank"]
    configure_hero_runtime()
    jax.distributed.initialize(
        coordinator_address=payload["address"],
        num_processes=GPUS_PER_HOST,
        process_id=rank,
        local_device_ids=[0],
        initialization_timeout=_TIMEOUT,
    )
    (gpu,) = jax.local_devices()
    mesh = compact_grug_mesh(expert_axis_size=GPUS_PER_HOST, context_axis_size=1, replica_axis_size=1)
    with jax.set_mesh(mesh):
        verify_expert_transport(mesh)
    device = _torch_device(gpu)
    torch.cuda.set_device(device)
    local = jax.device_put(np.array([rank + 1], dtype=np.int32), gpu)
    expected = int(multihost_utils.process_allgather(local).sum())
    group = Group("mochi", tuple(range(GPUS_PER_HOST)))
    groups = create_groups(rank, (group,), Rendezvous(**payload["rendezvous"]))
    try:
        warm_groups(rank, (group,), groups, device)
        view = torch.from_dlpack(local)
        if view.data_ptr() != local.unsafe_buffer_pointer():
            raise RuntimeError("DLPack copied the JAX buffer")
        result = view.clone()
        dist.all_reduce(result, group=groups[group.name])
        if result.item() != expected or expected != sum(range(1, GPUS_PER_HOST + 1)):
            raise RuntimeError(f"Collective mismatch on rank {rank}: JAX {expected}, NCCL {result.item()}")
        return {
            "rank": rank,
            "device": str(torch.cuda.get_device_properties(device).uuid),
            "nccl": nccl_runtime(expected_version=version("nvidia-nccl-cu13")),
            "torch_build_nccl": torch.cuda.nccl.version(),
            "sum": expected,
        }
    finally:
        destroy_groups(groups)


def main() -> None:
    """Exercise the actual host transport and four isolated learner processes."""
    if torch.cuda.device_count() != GPUS_PER_HOST:
        raise RuntimeError(f"Expected {GPUS_PER_HOST} visible GPUs")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(GPUS_PER_HOST))))
    store = RendezvousStore("mochi-check", address="127.0.0.1", timeout_seconds=_TIMEOUT)
    host = LearnerHost(
        sys.executable, timeout_seconds=_TIMEOUT, runtime_module="experiments.post_training.mochi_levanter.check_nccl"
    )
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            address = f"127.0.0.1:{sock.getsockname()[1]}"
        reports = host.request(
            "initialize", {"first_rank": 0, "address": address, "rendezvous": asdict(store.rendezvous)}
        )
        host.request("shutdown", {})
        if len({row["device"] for row in reports}) != GPUS_PER_HOST:
            raise RuntimeError(f"Repeated GPU in {reports}")
        print("Mochi NCCL validation passed", reports, flush=True)
    finally:
        host.resources.close()
        store.close()


if __name__ == "__main__":
    if "--response-fd" in sys.argv:
        serve(check_rank)
    else:
        main()
