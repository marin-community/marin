# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression for persistent expert-block communicators exhausting EP8 KV memory."""

from datetime import timedelta
import json
import os
from pathlib import Path
import threading

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from skyrl_train.weight_sync.expert_block.groups import Rendezvous, create_groups, destroy_groups, warm_groups
from skyrl_train.weight_sync.expert_block.schedule import Group

GROUP_COUNT = 25
WORLD_SIZE = 4
SYNC_MEMORY_LIMIT = 8 * 1024**3
# A BF16 Grug FC1 expert is (2 * 3072, 3072), or 36 MiB.
TRANSFER_INTS = 9 * 1024**2


def _broadcast_worker(rank: int, rendezvous: Rendezvous, output_dir: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    store = dist.TCPStore(
        rendezvous.address,
        rendezvous.port,
        world_size=None,
        is_master=False,
        timeout=timedelta(seconds=rendezvous.timeout_seconds),
        wait_for_workers=False,
    )
    dist.init_process_group("gloo", store=dist.PrefixStore("default", store), rank=rank, world_size=WORLD_SIZE)
    groups = tuple(Group(f"sync-{index}", tuple(range(WORLD_SIZE))) for index in range(GROUP_COUNT))
    torch.empty(1, device=device)
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    baseline = total - free
    samples = [baseline]
    stop = threading.Event()

    def sample_memory() -> None:
        torch.cuda.set_device(rank)
        while not stop.is_set():
            free, total = torch.cuda.mem_get_info()
            samples.append(total - free)
            stop.wait(0.01)

    monitor = threading.Thread(target=sample_memory)
    monitor.start()
    created = {}
    try:
        created = create_groups(rank, groups, rendezvous)
        warm_groups(rank, groups, created, device)
        expected = torch.arange(TRANSFER_INTS, dtype=torch.int32, device=device)
        payload = torch.empty_like(expected)
        for group in created.values():
            # Read the effective native options after NCCL initialized the group.
            options = group._get_backend(device).options
            assert options.config.min_ctas == options.config.max_ctas == 1
            if rank == 0:
                payload.copy_(expected)
            else:
                payload.fill_(-1)
            dist.broadcast(payload, src=0, group=group)
            assert torch.equal(payload, expected)
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        peak = max(*samples, total - free)
        increment = peak - baseline
        report = {
            "rank": rank,
            "groups": len(created),
            "world_size": WORLD_SIZE,
            "baseline_used_bytes": baseline,
            "peak_used_bytes": peak,
            "peak_increment_bytes": increment,
            "total_bytes": total,
            "native_min_ctas": options.config.min_ctas,
            "native_max_ctas": options.config.max_ctas,
            "broadcasts_byte_exact": True,
            "torch_version": torch.__version__,
        }
        Path(output_dir, f"sync-memory-rank{rank}.json").write_text(json.dumps(report, indent=2) + "\n")
        print("BOUNDED_SYNC_MEMORY_RESULT=" + json.dumps(report), flush=True)
        # The previous default-channel implementation used 29 GiB on GB200.
        assert increment < SYNC_MEMORY_LIMIT, report
    finally:
        stop.set()
        monitor.join()
        destroy_groups(created)
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < WORLD_SIZE, reason="Requires four CUDA GPUs")
@pytest.mark.timeout(180)
def test_persistent_sync_groups_bound_memory_and_preserve_broadcasts(tmp_path: Path) -> None:
    store = dist.TCPStore("127.0.0.1", 0, world_size=None, is_master=True, wait_for_workers=False)
    rendezvous = Rendezvous("127.0.0.1", store.port, "expert-block-options-regression", 120)
    try:
        mp.spawn(_broadcast_worker, args=(rendezvous, str(tmp_path)), nprocs=WORLD_SIZE, join=True)
    finally:
        del store
    reports = [json.loads(path.read_text()) for path in sorted(tmp_path.glob("sync-memory-rank*.json"))]
    assert len(reports) == WORLD_SIZE
    output_dir = os.environ.get("IRIS_OUTPUT_DIR")
    if output_dir:
        Path(output_dir, "bounded-sync-memory.json").write_text(json.dumps(reports, indent=2) + "\n")
