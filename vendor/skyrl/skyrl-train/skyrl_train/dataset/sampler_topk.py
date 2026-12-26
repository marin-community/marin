"""Sampler top-K tokens carried by training batches.

This module imports no other SkyRL code, so Ray workers can load a batch without the objective package.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SamplerTopK:
    """The sampler's most likely tokens at each response position, invalid outside the loss mask."""

    token_ids: torch.Tensor
    """``[batch, response, K]`` IDs, ``INVALID_TOPK_INDEX`` where absent."""

    logprobs: torch.Tensor
    """``[batch, response, K]`` sampler log probabilities, NaN where absent."""

    def __post_init__(self) -> None:
        if self.token_ids.ndim != 3 or self.token_ids.shape != self.logprobs.shape:
            raise ValueError("sampler top-K IDs and log probabilities must share a [batch, response, K] shape")

    def to(self, device: torch.device) -> "SamplerTopK":
        return SamplerTopK(self.token_ids.to(device), self.logprobs.to(device))

    def pin_memory(self) -> "SamplerTopK":
        return SamplerTopK(self.token_ids.pin_memory(), self.logprobs.pin_memory())
