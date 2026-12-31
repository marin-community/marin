"""Sliding attention on one mirrored, context-parallel Grug document."""

import torch
import torch.distributed as dist
from torch.distributed._functional_collectives import all_to_all_single


def _exchange(left: tuple[torch.Tensor, ...], right: tuple[torch.Tensor, ...], group: dist.ProcessGroup):
    # The owners in sequence order are 0, 1, ..., N-1, N-1, ..., 1, 0.
    # Pack the two directions in rank order, omitting both outside edges.
    rank, size = group.rank(), group.size()
    send = (left if rank > 0 else ()) + (right if rank < size - 1 else ())
    width = len(left)
    splits = [width if abs(peer - rank) == 1 else 0 for peer in range(size)]
    received = all_to_all_single(torch.stack(send), splits, splits, group)
    return received[:width].unbind() if rank > 0 else (), received[-width:].unbind() if rank < size - 1 else ()


def sliding_kv_chunks(
    key: torch.Tensor, value: torch.Tensor, history: int, group: dist.ProcessGroup
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Prepend the preceding K/V tokens to each of the two local THD chunks."""
    if group.size() < 2 or key.shape != value.shape or key.shape[0] % 2 or not 0 < history <= key.shape[0] // 2:
        raise ValueError("Sliding exchange needs two equal chunks, each covering the requested history")
    first_k, second_k = key.chunk(2)
    first_v, second_v = value.chunk(2)
    first_tail = (first_k[-history:], first_v[-history:])
    second_tail = (second_k[-history:], second_v[-history:])
    left, right = _exchange(second_tail, first_tail, group)

    # Keep the full window aligned to the original FA4 key tiles. The
    # leftmost row is always masked, so synthesize it locally.
    padding = key.new_zeros((1, *key.shape[1:]))
    if left:
        first_k = torch.cat((padding, left[0], first_k))
        first_v = torch.cat((padding, left[1], first_v))
    prev_k, prev_v = right or first_tail  # Both middle chunks are local.
    return (first_k, first_v), (torch.cat((padding, prev_k, second_k)), torch.cat((padding, prev_v, second_v)))


def _following_queries(first, second, history, group):
    # Each key can affect the first 'history' queries of the next chunk.
    # Q, output and dO are BF16. Send the FP32 log normalizers separately.
    a = tuple(x[:history] for x in first)
    b = tuple(x[:history] for x in second)
    left, right = _exchange(a[:3], b[:3], group)
    left_lse, right_lse = _exchange(a[3:], b[3:], group)
    return (right + right_lse) or b, left + left_lse


class _SlidingAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, group, history, scale, deterministic):
        from flash_attn.cute import flash_attn_func  # Optional GB200 dependency.

        ctx.params = group, history, scale, deterministic
        chunks = sliding_kv_chunks(key, value, history, group)
        saved = []
        outputs = []
        for q, (k, v) in zip(query.chunk(2), chunks, strict=True):
            # FA4 aligns the causal diagonal at the right edge when K is longer than Q.
            out, lse = flash_attn_func(
                q[None],
                k[None],
                v[None],
                causal=True,
                window_size=(history, 0),
                softmax_scale=scale,
                deterministic=deterministic,
                return_lse=True,
            )
            outputs.append(out[0])
            saved.extend((q, k, v, out[0], lse[0].T))
        ctx.save_for_backward(*saved)
        return torch.cat(outputs)

    @staticmethod
    def backward(ctx, grad):
        from flash_attn.cute.interface import _flash_attn_bwd

        group, history, scale, deterministic = ctx.params
        chunks = ctx.saved_tensors[:5], ctx.saved_tensors[5:]
        queries = [(q, out, g, lse) for (q, _, _, out, lse), g in zip(chunks, grad.chunk(2), strict=True)]
        following = _following_queries(*queries, history, group)
        grads = []
        for (_, k, v, _, _), local, suffix in zip(chunks, queries, following, strict=True):
            q, out, dout, lse = local
            length = len(q)
            start = len(k) - length
            if suffix:
                # The saved output and log normalizer already include all keys.
                # dK/dV for an owned key only need its own scores against these
                # extra queries. Dummy K/V rows keep the diagonal aligned. We
                # discard their gradients and the extra queries' dQ.
                q, out, dout, lse = (
                    torch.cat((x, y, x.new_zeros((1, *x.shape[1:])))) for x, y in zip(local, suffix, strict=True)
                )
                pad = k.new_zeros((history + 1, *k.shape[1:]))
                k, v = torch.cat((k, pad)), torch.cat((v, pad))
            dq, dk, dv = _flash_attn_bwd(
                q[None],
                k[None],
                v[None],
                out[None],
                dout[None],
                lse.T.contiguous()[None],
                softmax_scale=scale,
                causal=True,
                window_size_left=history,
                window_size_right=0,
                deterministic=deterministic,
            )
            grads.append((dq[0, :length], dk[0, start : start + length], dv[0, start : start + length]))
        dq, dk, dv = (torch.cat(parts) for parts in zip(*grads, strict=True))
        return dq, dk, dv, None, None, None, None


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
    return _SlidingAttention.apply(query, key, value, group, history, softmax_scale, deterministic).flatten(1)
