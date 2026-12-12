"""Causal ShortConv with document boundaries and Megatron's zigzag CP layout."""

from functools import cache

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as distributed_nn
import torch.nn.functional as F


def _four_taps(joined: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # Cast before slicing so backward accumulates overlapping input gradients in FP32.
    tokens = joined.float()
    taps = weight.float()
    # Match conv1d's oldest-first addition order. Routing amplifies small rounding changes.
    total = tokens[:-3] * taps[3]
    total = total + tokens[1:-2] * taps[2]
    total = total + tokens[2:-1] * taps[1]
    return (total + tokens[3:] * taps[0]).to(joined.dtype)


@cache
def _compiled_four_taps():
    return torch.compile(_four_taps, dynamic=True, fullgraph=True)


def _convolve(joined: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # Accumulate taps in FP32 and round once at the output.
    inputs = joined.permute(1, 2, 0).float()
    kernel = weight.flip(0).T.unsqueeze(1).float()
    return F.conv1d(inputs, kernel, groups=joined.shape[-1]).permute(2, 0, 1).to(joined.dtype)


def causal_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    sequence_lengths: tuple[int, ...] | None = None,
    cp_group: dist.ProcessGroup | None = None,
    *,
    fused: bool = False,
) -> torch.Tensor:
    """Convolve ``[sequence, batch, channel]`` without crossing document boundaries.

    Args:
        x: CP-local sequence, before any TP sequence sharding.
        weight: ``[tap, channel]`` weights, current-token tap first.
        sequence_lengths: Global padded lengths of packed documents. None means
            each batch column is one independent document.
        cp_group: Context group. Each document uses the two-chunk zigzag layout.
        fused: Use shifted sums for four taps, compiled on CUDA.

    Only the last kernel-width-minus-one tokens of each chunk are exchanged.
    The differentiable gather returns halo gradients to their source rank.
    """
    cp_size = 1 if cp_group is None else dist.get_world_size(cp_group)
    cp_rank = 0 if cp_group is None else dist.get_rank(cp_group)
    lengths = sequence_lengths or (x.shape[0] * cp_size,)
    if sum(lengths) != x.shape[0] * cp_size:
        raise ValueError("ShortConv document lengths do not cover the local sequence")
    if weight.ndim != 2 or weight.shape[1] != x.shape[-1]:
        raise ValueError("ShortConv weight must have shape [tap, channel]")
    halo = weight.shape[0] - 1
    if halo == 0:
        return (x.float() * weight[0].float()).to(x.dtype)
    convolve = _convolve
    if fused and halo == 3:
        convolve = _compiled_four_taps() if x.is_cuda else _four_taps
    results = []
    offset = 0
    for length in lengths:
        if length <= 0 or length % cp_size or (cp_size > 1 and length % (2 * cp_size)):
            raise ValueError("Packed ShortConv lengths must be positive and divisible by twice CP size")
        local = x[offset : offset + length // cp_size]
        offset += length // cp_size
        if cp_size == 1:
            history = x.new_zeros((halo, *x.shape[1:]))
            results.append(convolve(torch.cat((history, local)), weight))
            continue
        first, second = local.chunk(2, dim=0)
        chunk_size = first.shape[0]
        tails = torch.stack((first[-halo:], second[-halo:])).contiguous()
        gathered = distributed_nn.all_gather(tails, group=cp_group)
        chunks = [gathered[r][0] for r in range(cp_size)] + [gathered[r][1] for r in reversed(range(cp_size))]
        for chunk, index in ((first, cp_rank), (second, 2 * cp_size - cp_rank - 1)):
            count = (halo + chunk_size - 1) // chunk_size
            preceding = chunks[max(0, index - count) : index]
            history = torch.cat([x.new_zeros((halo, *x.shape[1:])), *preceding], dim=0)[-halo:]
            results.append(convolve(torch.cat((history, chunk)), weight))
    return torch.cat(results, dim=0)
