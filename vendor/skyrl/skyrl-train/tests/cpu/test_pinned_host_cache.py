"""The pinned host cache is released at training boundaries, not retained at peak.

PyTorch's caching host allocator keeps freed pinned blocks for reuse and never
returns them to the OS on its own. CPU-offloaded checkpointed activations
(``save_on_cpu(pin_memory=True)``) and per-offload weight staging cycle large,
size-varying buffers through it, so a policy worker's reserved-minus-active
pinned gap grows to the transient peak and carries the cgroup RSS with it
(the .742 host-memory kill: 105.69 GiB reserved vs 39.04 GiB active). The
Megatron paths release the cache at training boundaries; these tests pin that
contract on a simulated allocator, the real allocator when CUDA is available,
and the offload call sites.
"""

import pytest
import torch

from tests.cpu.util import stub_megatron_modules

WRAPPER_UTILS = "skyrl_train.distributed.megatron.megatron_utils"


def _megatron_utils():
    stub_megatron_modules()
    # Megatron is optional in CPU CI; load the utils after installing its stubs.
    from skyrl_train.distributed.megatron import megatron_utils

    return megatron_utils


def _round_up_power_of_two(nbytes: int) -> int:
    if nbytes <= 1:
        return 1
    return 1 << (nbytes - 1).bit_length()


class _FakeCachingHostAllocator:
    """Model the CUDA caching host allocator's reserved/active accounting.

    ``allocate`` hands a block to a caller (active grows, reserved grows by the
    power-of-two rounded block size). Freeing it moves the block to the free
    list (active drops, reserved holds). Only ``empty_cache`` returns free-list
    blocks to the driver — that is the call the training boundaries make.
    """

    def __init__(self):
        self.reserved = 0
        self.active = 0

    def allocate(self, nbytes: int) -> int:
        block = _round_up_power_of_two(nbytes)
        self.reserved += block
        self.active += block
        return block

    def free(self, block: int) -> None:
        self.active -= block

    def empty_cache(self) -> None:
        self.reserved = self.active


def _install_fake_allocator(monkeypatch) -> _FakeCachingHostAllocator:
    """Route the release helper onto a simulated caching host allocator."""
    allocator = _FakeCachingHostAllocator()

    def fake_stats():
        return {
            "allocated_bytes.current": allocator.reserved,
            "active_bytes.current": allocator.active,
        }

    monkeypatch.setattr(torch.cuda, "host_memory_stats", fake_stats)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch._C, "_host_emptyCache", allocator.empty_cache, raising=False)
    return allocator


def test_release_pinned_host_cache_returns_only_the_cached_gap(monkeypatch):
    allocator = _install_fake_allocator(monkeypatch)

    retired_block = allocator.allocate(10 * 2**30)
    allocator.allocate(2 * 2**30)
    allocator.free(retired_block)

    # Blocks are power-of-two rounded: the freed 10 GiB request occupies a
    # 16 GiB cached block.
    assert allocator.reserved - allocator.active == 16 * 2**30

    reserved, cached = _megatron_utils().release_pinned_host_cache()

    assert (reserved, cached) == (allocator.reserved, allocator.reserved - allocator.active)
    assert cached == 0
    assert allocator.reserved == allocator.active


def test_release_pinned_host_cache_noops_without_a_pinned_allocator(monkeypatch):
    # CPU-only torch builds: the CUDA host allocator (and its empty-cache
    # binding) does not exist, so the release is a no-op rather than an error.
    monkeypatch.delattr(torch._C, "_host_emptyCache", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _megatron_utils().release_pinned_host_cache() is None
    assert _megatron_utils().pinned_host_allocator_stats() is None


def test_pinned_gap_stays_bounded_across_steps(monkeypatch):
    """Per-step cache releases keep the reserved-minus-active gap at zero.

    Each simulated update stages a differently-sized burst of transient pinned
    buffers (checkpointed activations vary with the micro-batch shapes), frees
    them when backward retires, and then hits the training-boundary release.
    Without the release the allocator retains every freed block, so reserved
    ratchets up to the running peak; with it, reserved tracks active.
    """
    allocator = _install_fake_allocator(monkeypatch)
    step_bursts_gib = (17.3, 41.0, 39.2, 55.6, 43.1, 47.9, 38.4, 51.2)

    ratcheted_peak = 0
    for burst_gib in step_bursts_gib:
        blocks = [allocator.allocate(int(burst_gib * 2**30 / 4)) for _ in range(4)]
        for block in blocks:
            allocator.free(block)
        ratcheted_peak = max(ratcheted_peak, allocator.reserved - allocator.active)

        reserved, cached = _megatron_utils().release_pinned_host_cache()

        assert cached == 0
        assert reserved == allocator.active

    # Contrast: the same schedule without the boundary release would leave the
    # allocator owning the peak transient usage forever.
    assert ratcheted_peak > 0
    assert allocator.reserved == allocator.active


class _FakeParamBuffer:
    """Mimic a Megatron DDP param buffer with a CPU mirror slot."""

    def __init__(self, param_data: torch.Tensor):
        self.param_data = param_data
        self.param_data_size = 0


def test_offload_megatron_model_releases_pinned_host_cache(monkeypatch):
    """The model offload path releases the cache after staging weights to host."""
    stub_megatron_modules()
    from megatron.core.distributed import DistributedDataParallel as DDP

    class FakeOffloadChunk(DDP):
        pass

    released = []
    monkeypatch.setattr(_megatron_utils(), "release_pinned_host_cache", lambda: released.append(True) or (0, 0))
    # pin_memory=True allocations require a CUDA build; stage on plain host
    # memory for the CPU fixture.
    real_empty_like = torch.empty_like
    monkeypatch.setattr(
        torch,
        "empty_like",
        lambda tensor, **kwargs: real_empty_like(tensor, **{k: v for k, v in kwargs.items() if k != "pin_memory"}),
    )

    chunk = FakeOffloadChunk()
    chunk.buffers = [_FakeParamBuffer(torch.zeros(8, dtype=torch.bfloat16))]
    chunk.expert_parallel_buffers = []

    _megatron_utils().offload_megatron_model_to_cpu([chunk])

    assert released == [True]
    assert chunk.buffers[0].param_data.storage().size() == 0
    assert chunk.buffers[0].param_data_size == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the CUDA pinned host allocator")
def test_pinned_gap_bounded_on_the_real_allocator():
    """Freed pinned blocks are retained by the allocator and released by the helper."""
    import gc

    torch.cuda.init()
    for gib in (0.5, 1.0, 0.75, 1.25):
        tensor = torch.empty(int(gib * 2**30), dtype=torch.uint8, pin_memory=True)
        del tensor
    gc.collect()
    torch.cuda.synchronize()

    stats = torch.cuda.host_memory_stats()
    gap_before = stats["allocated_bytes.current"] - stats["active_bytes.current"]
    assert gap_before > 2**30

    _megatron_utils().release_pinned_host_cache()

    stats = torch.cuda.host_memory_stats()
    gap_after = stats["allocated_bytes.current"] - stats["active_bytes.current"]
    assert gap_after < 2**20
