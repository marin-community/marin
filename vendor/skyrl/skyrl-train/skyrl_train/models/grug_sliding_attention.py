"""Sliding attention on one mirrored, context-parallel Grug document."""

import torch
import torch.distributed as dist
from torch.distributed._functional_collectives import all_to_all_single


def sliding_kv_chunks(
    key: torch.Tensor, value: torch.Tensor, history: int, group: dist.ProcessGroup
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Prepend the preceding K/V tokens to each of the two local THD chunks."""
    rank, size = group.rank(), group.size()
    if size < 2 or key.shape != value.shape or key.shape[0] % 2 or not 0 < history <= key.shape[0] // 2:
        raise ValueError("Sliding exchange needs two equal chunks, each covering the requested history")
    first_k, second_k = key.chunk(2)
    first_v, second_v = value.chunk(2)

    # Owners in sequence order are 0, 1, ..., N-1, N-1, ..., 1, 0.
    # Pack in destination rank order. Each neighbor sends one tail back,
    # and autograd reverses this collective for the boundary gradients.
    tails = []
    if rank > 0:
        tails.extend((second_k[-history:], second_v[-history:]))
    if rank < size - 1:
        tails.extend((first_k[-history:], first_v[-history:]))
    splits = [2 if abs(peer - rank) == 1 else 0 for peer in range(size)]
    received = all_to_all_single(torch.stack(tails), splits, splits, group)

    # Keep the full window aligned to the original FA4 key tiles. The
    # leftmost row is always masked, so synthesize it locally.
    padding = key.new_zeros((1, *key.shape[1:]))
    if rank == size - 1:
        # Both middle chunks are local.
        prev_k, prev_v = first_k[-history:], first_v[-history:]
    else:
        prev_k, prev_v = received[-2], received[-1]
    if rank > 0:
        first_k = torch.cat((padding, received[0], first_k))
        first_v = torch.cat((padding, received[1], first_v))
    return (first_k, first_v), (torch.cat((padding, prev_k, second_k)), torch.cat((padding, prev_v, second_v)))


def bounded_sliding_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    group: dist.ProcessGroup,
    history: int,
    softmax_scale: float,
    deterministic: bool,
) -> torch.Tensor:
    """Run FA4 on post-RoPE local queries, returning Megatron's flattened THD output."""
    from flash_attn.cute import flash_attn_func  # Optional GB200 dependency.

    chunks = sliding_kv_chunks(key, value, history, group)
    outputs = []
    for q, (k, v) in zip(query.chunk(2), chunks, strict=True):
        # FA4 aligns the causal diagonal at the right edge when K is longer than Q.
        out, _ = flash_attn_func(
            q.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            causal=True,
            window_size=(history, 0),
            softmax_scale=softmax_scale,
            deterministic=deterministic,
        )
        outputs.append(out.squeeze(0))
    return torch.cat(outputs).flatten(1)
