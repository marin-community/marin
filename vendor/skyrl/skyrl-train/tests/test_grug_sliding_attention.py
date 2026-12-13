"""Check the CP4 boundary exchange and its reverse against a full document."""

from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from skyrl_train.models.grug_sliding_attention import _following_queries, sliding_kv_chunks


def _check_rank(rank: int, rendezvous: str):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, world_size=4, rank=rank, timeout=timedelta(seconds=30))
    try:
        torch.manual_seed(101)
        q, k, v = (torch.randn(128, h, 16, dtype=torch.float64, requires_grad=True) for h in (8, 2, 2))
        grad = torch.randn_like(q)
        grad[-3:] = 0  # Right padding has no loss.
        positions = torch.arange(len(q))
        distance = positions[:, None] - positions
        chunks = positions.chunk(8)
        local = torch.cat((chunks[rank], chunks[7 - rank]))
        for history in (1, 7, 16):
            expected = F.scaled_dot_product_attention(
                q.transpose(0, 1),
                k.transpose(0, 1),
                v.transpose(0, 1),
                attn_mask=(distance >= 0) & (distance <= history),
                enable_gqa=True,
            ).transpose(0, 1)
            expected_grads = torch.autograd.grad(expected, (q, k, v), grad)
            lq, lk, lv = (x.detach()[local].requires_grad_() for x in (q, k, v))
            pairs = sliding_kv_chunks(lk, lv, history, dist.group.WORLD)
            outputs = []
            for query, (keys, values) in zip(lq.chunk(2), pairs, strict=True):
                right = torch.arange(len(keys) - len(query), len(keys))[:, None]
                cols = torch.arange(len(keys))
                outputs.append(
                    F.scaled_dot_product_attention(
                        query.transpose(0, 1),
                        keys.transpose(0, 1),
                        values.transpose(0, 1),
                        attn_mask=(cols <= right) & (cols >= right - history),
                        enable_gqa=True,
                    ).transpose(0, 1)
                )
            actual = torch.cat(outputs)
            grads = torch.autograd.grad(actual, (lq, lk, lv), grad[local])
            for result, reference in zip((actual, *grads), (expected, *expected_grads), strict=True):
                torch.testing.assert_close(result, reference[local], atol=1e-12, rtol=1e-12)

            # FA4 computes dK/dV on the key owner. Check the query state that
            # arrives at each owner against the next positions in the document.
            state = (q, expected, grad, torch.randn(len(q), q.shape[1], dtype=torch.float32))
            local_state = [tuple(x[index] for x in state) for index in local.chunk(2)]
            following = _following_queries(*local_state, history, dist.group.WORLD)
            for index, suffix in zip(local.chunk(2), following, strict=True):
                start = int(index[-1]) + 1
                if start == len(q):
                    assert not suffix
                    continue
                for received, reference in zip(suffix, state, strict=True):
                    torch.testing.assert_close(received, reference[start : start + history], atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


def test_cp4_sliding_attention_matches_unsharded_outputs_and_gradients(tmp_path):
    mp.spawn(_check_rank, args=((tmp_path / "store").as_uri(),), nprocs=4)
