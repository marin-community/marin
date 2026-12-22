"""Token statistics with a recomputed, token-chunked vocabulary projection."""

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from skyrl_train.objective.score_centering import head_logit_gaps
from skyrl_train.stable_softmax import token_entropy, token_logprobs

Projection = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _statistics(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    logprobs = token_logprobs(logits.unsqueeze(0), targets.unsqueeze(0), 0, logits.shape[-1], None)
    entropy = token_entropy(logits.unsqueeze(0), None)
    return logprobs.squeeze(0), entropy.squeeze(0)


class _ProjectedSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        project: Projection,
        chunk_size: int,
        temperature: float,
        entropy_gradient: bool,
        fused_weight_gradient: bool,
        head_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(hidden, weight, targets, *(() if head_ids is None else (head_ids,)))
        ctx.project = project
        ctx.chunk_size = chunk_size
        ctx.temperature = temperature
        ctx.entropy_gradient = entropy_gradient
        ctx.fused_weight_gradient = fused_weight_gradient
        width = 2 if head_ids is None else 2 + head_ids.shape[-1]
        output = torch.empty((hidden.shape[0], width), device=hidden.device, dtype=torch.float32)
        for start in range(0, hidden.shape[0], chunk_size):
            stop = start + chunk_size
            logits = project(hidden[start:stop], weight)
            logits.div_(temperature)
            logprobs, entropy = _statistics(logits, targets[start:stop])
            output[start:stop, 0] = logprobs
            output[start:stop, 1] = entropy
            if head_ids is not None:
                output[start:stop, 2:] = head_logit_gaps(logits, head_ids[start:stop], targets[start:stop])
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        hidden, weight, targets, *head_ids = ctx.saved_tensors
        hidden_gradient = torch.empty_like(hidden)
        # Megatron/TE's fused projection accumulates directly into the existing fp32 main_grad.
        # For ordinary torch layers, accumulate chunk wgrads in fp32 before casting once.
        weight_gradient = None if ctx.fused_weight_gradient else torch.zeros_like(weight, dtype=torch.float32)
        dummy_gradient = None
        for start in range(0, hidden.shape[0], ctx.chunk_size):
            stop = start + ctx.chunk_size
            with torch.enable_grad():
                chunk = hidden[start:stop].detach().requires_grad_()
                logits = ctx.project(chunk, weight)
                logits.div_(ctx.temperature)
                lp = token_logprobs(logits.unsqueeze(0), targets[start:stop].unsqueeze(0), 0, weight.shape[0], None)
                outputs = (lp.squeeze(0),)
                gradients = (grad_output[start:stop, 0],)
                if ctx.entropy_gradient:
                    outputs += (token_entropy(logits.unsqueeze(0), None).squeeze(0),)
                    gradients += (grad_output[start:stop, 1],)
                if head_ids:
                    outputs += (head_logit_gaps(logits, head_ids[0][start:stop], targets[start:stop]),)
                    gradients += (grad_output[start:stop, 2:],)
                dh, dw = torch.autograd.grad(outputs, (chunk, weight), gradients)
            hidden_gradient[start:stop] = dh
            if ctx.fused_weight_gradient:
                # Return TE's dummy gradient once, so Megatron's DDP hook runs once after all
                # chunks. TE sets grad_added_to_main_grad and preserves native accumulation.
                dummy_gradient = dw
            else:
                assert weight_gradient is not None
                weight_gradient.add_(dw)
        dw = dummy_gradient if ctx.fused_weight_gradient else weight_gradient.to(weight.dtype)
        return hidden_gradient, dw, None, None, None, None, None, None, None


def projected_token_statistics(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int,
    temperature: float = 1.0,
    entropy_gradient: bool = True,
    project: Projection = F.linear,
    fused_weight_gradient: bool = False,
    head_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return per-token statistics without a full token-by-vocabulary tensor.

    The result is [tokens, 2] logprobs/entropy. With ``head_ids`` of shape [tokens, K] it is [tokens, 2 + K], where
    the added columns hold each listed token's logit minus the target's logit.

    ``project`` must be token-local and return model-dtype logits; with ``fused_weight_gradient``
    it accumulates weight gradients into fp32 main-grad buffers instead of returning them.
    Tensor- or sequence-parallel projections require a separate adapter; this primitive does not
    insert collectives.
    """
    if hidden.ndim != 2 or targets.shape != hidden.shape[:1]:
        raise ValueError("Projection requires [tokens, hidden] states and one target per token")
    if chunk_size <= 0 or temperature <= 0:
        raise ValueError("Projection chunk size and temperature must be positive")
    return _ProjectedSoftmax.apply(
        hidden, weight, targets, project, chunk_size, temperature, entropy_gradient, fused_weight_gradient, head_ids
    )
