from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from skyrl_train.models.grug_shortconv import causal_short_conv


def _reference(x, weight, lengths):
    outputs = []
    for doc in x.split(lengths):
        # Each document returns its own BF16 weight gradient before the contributions are summed.
        kernel = weight.flip(0).T.unsqueeze(1).float()
        inputs = doc.permute(1, 2, 0).float()
        result = F.conv1d(inputs, kernel, padding=len(weight) - 1, groups=x.shape[-1])
        outputs.append(result[..., : len(doc)].permute(2, 0, 1))
    return torch.cat(outputs).to(x.dtype)


@pytest.mark.parametrize("width,lengths", [(1, (24,)), (3, (7, 1, 12, 4)), (4, (7, 1, 12, 4))])
def test_shortconv_packed_values_and_gradients_match_depthwise_convolution(width, lengths):
    generator = torch.Generator().manual_seed(17)
    shape = (sum(lengths), 2, 16)
    # Products and per-document sums are exact in FP32. Casting each tap's gradient to BF16 would lose bits.
    x = torch.randint(-128, 128, shape, generator=generator, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randint(-128, 128, (width, 16), generator=generator, dtype=x.dtype, requires_grad=True)
    grad = torch.randint(-128, 128, shape, generator=generator, dtype=x.dtype)
    expected = _reference(x, weight, lengths)
    actual = causal_short_conv(x, weight, lengths, fused=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (x, weight), grad),
        torch.autograd.grad(expected, (x, weight), grad),
        rtol=0,
        atol=0,
    )


def test_shortconv_sums_oldest_first_and_isolates_nonfinite_padding():
    # At 2**26, adding one rounds away in FP32. Newest-first summation gives zero.
    x = torch.tensor([2**26, 1, -(2**26), 1, torch.nan, torch.inf, 2, 3], dtype=torch.bfloat16).view(-1, 1, 1)
    weight = torch.ones(4, 1, dtype=x.dtype)
    output = causal_short_conv(x, weight, (6, 2), fused=True)
    assert output[3].item() == 1
    assert output[6:].flatten().tolist() == [2, 5]


def _check_zigzag(rank: int, rendezvous: str):
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        # The first document has one token per chunk, so its last token needs all three earlier chunks.
        lengths = (4, 16)
        indices = ([0, 3, 4, 5, 6, 7, 16, 17, 18, 19], [1, 2, 8, 9, 10, 11, 12, 13, 14, 15])[rank]
        x = torch.arange(1, 21, dtype=torch.float32).view(-1, 1, 1).requires_grad_()
        weight = torch.tensor([[1.0], [2.0], [3.0], [4.0]], requires_grad=True)
        grad = x.detach().flip(0)
        expected = _reference(x, weight, lengths)
        dx, dw = torch.autograd.grad(expected, (x, weight), grad)

        local = x[indices]
        output = causal_short_conv(local, weight, lengths, dist.group.WORLD, fused=True)
        local_dx, local_dw = torch.autograd.grad(output, (local, weight), grad[indices])
        dist.all_reduce(local_dw)
        torch.testing.assert_close(output, expected[indices], rtol=0, atol=0)
        torch.testing.assert_close(local_dx, dx[indices], rtol=0, atol=0)
        torch.testing.assert_close(local_dw, dw, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_shortconv_zigzag_halos_return_gradients_to_the_source_rank(tmp_path: Path):
    mp.spawn(_check_zigzag, args=(str(tmp_path / "rendezvous"),), nprocs=2)
