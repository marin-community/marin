"""Synthetic Mochi CP4 sliding attention in the SkyRL Megatron environment on four GB200s.

NVTE_FUSED_ATTN=0 NVTE_UNFUSED_ATTN=0 NVTE_FLASH_ATTN=1 CUDA_DEVICE_MAX_CONNECTIONS=1 \
    torchrun --standalone --nproc-per-node=4 skyrl-train/tests/gpu/benchmark_grug_sliding_attention.py
"""

import json
import os
import statistics
import time
from importlib.metadata import version

import torch
import torch.distributed as dist
from transformer_engine.pytorch.attention import DotProductAttention
from transformer_engine.pytorch.attention.dot_product_attention import _attention_backends

from skyrl_train.models.grug_sliding_attention import bounded_sliding_attention

LENGTH = 262144
HISTORY = 2047
WORLD = 4


def compare(result, reference, name, deterministic):
    stats = []
    for got, expected in zip(result, reference, strict=True):
        delta = got.float() - expected.float()
        stats.append(torch.stack((delta.abs().max(), delta.norm() / expected.float().norm(), delta.abs().mean())))
    metrics = torch.stack(stats)
    dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
    if dist.get_rank() == 0:
        print(name, "worst rank max_abs, relative_L2, mean_abs", dict(zip(("out", "dq", "dk", "dv"), metrics.tolist())))
    assert torch.isfinite(metrics).all()
    assert metrics[0, 0] == 0, "Sliding attention changed the BF16 forward output"
    assert (metrics[2:, 0] == 0).all(), "Sliding attention changed dK or dV"
    if deterministic:
        assert metrics[1, 0] == 0, "Sliding attention changed deterministic dQ"


def check_boundary(q, k, v, grad, baseline, bounded):
    """Recompute one GQA group at the first cross-rank boundary in FP32."""

    def sides(x, left):
        # The first two ranks own the chunks on either side of the first boundary.
        x = (x[width - left : width] if dist.get_rank() == 0 else x[:left]).detach().contiguous()
        full = x.new_empty((WORLD, *x.shape))
        dist.all_gather_into_tensor(full, x)
        return torch.cat((full[0], full[1])).float().transpose(0, 1)

    width = LENGTH // (2 * WORLD)
    h = HISTORY

    query = sides(q[:, :4], h).requires_grad_()
    upstream = sides(grad.view_as(q)[:, :4], h)
    keys, values = (sides(x[:, :1], 2 * h)[:, : 3 * h].requires_grad_() for x in (k, v))
    offset = torch.arange(2 * h, device="cuda")[:, None] + h - torch.arange(3 * h, device="cuda")
    scores = query @ keys.transpose(-1, -2) / 128**0.5
    output = scores.masked_fill((offset < 0) | (offset > h), -torch.inf).softmax(-1) @ values
    dk, dv = torch.autograd.grad(output, (keys, values), upstream)
    if dist.get_rank() == 0:
        for name, result in (("baseline", baseline), ("bounded", bounded)):
            for label, actual, expected in (("dK", result[2], dk), ("dV", result[3], dv)):
                target = expected[:, h : 2 * h]
                error = actual[width - h : width, :1].float().transpose(0, 1) - target
                print(name, label, "boundary FP32 relative L2", (error.norm() / target.norm()).item())


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        assert dist.get_world_size() == WORLD
        run(rank)
    finally:
        dist.destroy_process_group()


def run(rank):
    torch.manual_seed(13302 + rank)
    group = dist.group.WORLD
    if rank == 0:
        print(torch.cuda.get_device_name(), torch.__version__, version("transformer-engine"), version("flash-attn-4"))
    q, k, v = (
        torch.randn(LENGTH // WORLD, heads, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for heads in (48, 12, 12)
    )
    grad = torch.randn_like(q).flatten(1)
    cu = torch.tensor([0, LENGTH], dtype=torch.int32, device="cuda")
    te = DotProductAttention(
        num_attention_heads=48,
        kv_channels=128,
        num_gqa_groups=12,
        attention_dropout=0.0,
        qkv_format="thd",
        attn_mask_type="padding_causal",
        window_size=(HISTORY, 0),
        cp_group=group,
        cp_global_ranks=list(range(WORLD)),
        cp_stream=torch.cuda.Stream(),
        cp_comm_type="a2a",
        layer_number=1,
    ).train()

    def baseline():
        return te(
            q,
            k,
            v,
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            cu_seqlens_q_padded=cu,
            cu_seqlens_kv_padded=cu,
            max_seqlen_q=LENGTH,
            max_seqlen_kv=LENGTH,
        ).flatten(1)

    def bounded():
        return bounded_sliding_attention(
            q, k, v, group=group, history=HISTORY, softmax_scale=te.softmax_scale, deterministic=te.deterministic
        )

    def step(fn):
        y = fn()
        return y.detach(), *torch.autograd.grad(y, (q, k, v), grad)

    for fn in (baseline, bounded):
        dist.barrier()
        start = time.perf_counter()
        result = step(fn)
        torch.cuda.synchronize()
        if rank == 0:
            print(
                fn.__name__,
                "cold seconds",
                time.perf_counter() - start,
                "deterministic",
                te.deterministic,
                "TE FA",
                _attention_backends["flash_attention_backend"],
            )
        compare(step(fn), result, fn.__name__ + " repeat", te.deterministic)
        if fn is baseline:
            reference = result
        else:
            compare(result, reference, "bounded vs TE", te.deterministic)
            check_boundary(q, k, v, grad, reference, result)
    del reference, result

    for fn in (baseline, bounded, bounded, baseline):
        for _ in range(3):
            step(fn)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        events = []
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(15):
            a, b, c = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            a.record()
            y = fn()
            b.record()
            torch.autograd.grad(y, (q, k, v), grad)
            c.record()
            del y
            events.append((a, b, c))
        torch.cuda.synchronize()
        wall = (time.perf_counter() - start) * 1000 / len(events)
        times = torch.tensor(
            [[a.elapsed_time(b), b.elapsed_time(c), a.elapsed_time(c)] for a, b, c in events], device="cuda"
        )
        summary = torch.tensor([wall, torch.cuda.max_memory_allocated() / 2**30], device="cuda")
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        dist.all_reduce(summary, op=dist.ReduceOp.MAX)
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        path=fn.__name__,
                        wall_ms=summary[0].item(),
                        peak_gib=summary[1].item(),
                        median_ms=[statistics.median(row) for row in times.T.tolist()],
                        samples=times.tolist(),
                    )
                )
            )


if __name__ == "__main__":
    main()
