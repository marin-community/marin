"""Exact replica comparison counts byte positions across all group members."""

from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from skyrl_train.weight_sync.expert_block.verify_weights import compare_replicas


REPLICA_COUNT = 3


def _verify(rank, rendezvous):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=REPLICA_COUNT, timeout=timedelta(seconds=30)
    )
    try:
        groups = [dist.new_group([i]) for i in range(REPLICA_COUNT)]
        # Different NaN payloads and signed zeros must survive bytewise comparison.
        raw = torch.tensor([0x7FC0, 0, 0xFFFF, 0xFF80], dtype=torch.int32).to(torch.uint16)
        dense = raw.view(torch.bfloat16).reshape(2, 2).T
        expert = torch.full((11,), rank, dtype=torch.uint8)
        tensors = {"dense": dense, "expert": expert}
        owners = {"dense": dist.group.WORLD, "expert": groups[rank]}
        before = compare_replicas(tensors, owners, rank, 0, chunk_bytes=3)
        assert before.source_bytes == 19
        assert before.compared_bytes == 8
        assert before.mismatched_bytes == 0
        if rank == 1:
            raw[0] = 0x7FC1
        elif rank == 2:
            raw[1] = 0x8000
        saved = raw.clone()
        after = compare_replicas(tensors, owners, rank, 1, chunk_bytes=3)
        assert after.mismatched_bytes == 2
        assert torch.equal(raw, saved)
        assert expert.tolist() == [rank] * 11
    finally:
        dist.destroy_process_group()


def test_reports_union_of_disagreeing_bytes_without_modifying_any_replica(tmp_path):
    mp.spawn(_verify, args=((tmp_path / "rendezvous").as_uri(),), nprocs=REPLICA_COUNT)
