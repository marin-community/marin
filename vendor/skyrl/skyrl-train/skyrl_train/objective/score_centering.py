"""Score centering from the sampler's top-K tokens (Marek & Ryabinin, https://arxiv.org/abs/2609.20807).

A policy-gradient token contributes ``A * grad log p_y``. Its expectation under the sampler ``q`` is zero only when
the trainer ``p`` equals ``q``; otherwise every update carries the drift ``A * sum_v q_v grad log p_v``. Centering
subtracts that drift. This is unrelated to subtracting a group's mean reward, which changes ``A``.

With truncated importance weights ``w_v = min(p_v / q_v, cap)`` the drift is ``sum_v q_v w_v grad log p_v``. The sampler
stores only its top-K head ``H``. Outside it the sampler is approximated as ``q_v = rho * p_v`` with
``rho = (1 - sum_H q) / (1 - sum_H p)``. Because ``sum_v p_v grad log p_v = 0``, the tail reduces to head terms:

    drift = sum_{v in H} (q_v w_v - alpha p_v) grad log p_v,    alpha = rho * min(1 / rho, cap)

and ``alpha = rho`` without importance weights.
"""

from dataclasses import dataclass
from typing import Any

import torch

from skyrl_train.distillation import INVALID_TOPK_INDEX

# Below this mass a tail is float32 rounding error, and rho would amplify it.
MINIMUM_TAIL_MASS = 1e-6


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


@dataclass(frozen=True)
class ScoreCenteringBatch:
    sampler: SamplerTopK
    logit_gaps: torch.Tensor
    """Differentiable ``z_v - z_y`` for each head token ``v`` and sampled token ``y``."""

    ratio_cap: float | None
    """Truncation of the per-token importance weight, or None when the policy row carries no weight."""


def predictor_head_ids(sampler: SamplerTopK, attention_mask: torch.Tensor) -> torch.Tensor:
    """Place each response token's head at the position that predicts it, as ``[batch, sequence, K]`` IDs."""
    width = sampler.token_ids.shape[1]
    window = slice(attention_mask.shape[1] - width - 1, attention_mask.shape[1] - 1)
    scored = (sampler.token_ids != INVALID_TOPK_INDEX).any(-1)
    if window.start < 0 or torch.any(scored & (attention_mask[:, window] == 0)):
        raise ValueError("score centering requires a prompt token before every response")
    head = sampler.token_ids.new_full((*attention_mask.shape, sampler.token_ids.shape[-1]), INVALID_TOPK_INDEX)
    head[:, window] = sampler.token_ids
    return head


class _SelectLogits(torch.autograd.Function):
    """Read selected logits, adding their gradient into the buffer produced by later uses of the full logits.

    Plain indexing would allocate a second vocabulary-sized gradient. Later uses must consume the returned logits,
    and their backward must return a tensor it does not keep, as ``stable_softmax`` does.
    """

    @staticmethod
    def forward(
        ctx: Any, logits: torch.Tensor, rows: torch.Tensor, positions: torch.Tensor, token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(rows, positions, token_ids)
        return logits.view_as(logits), logits[rows[:, None], positions[:, None], token_ids].float()

    @staticmethod
    def backward(ctx: Any, logits_gradient: torch.Tensor, selected_gradient: torch.Tensor) -> tuple:
        rows, positions, token_ids = ctx.saved_tensors
        logits_gradient.index_put_(
            (rows[:, None], positions[:, None], token_ids),
            selected_gradient.to(logits_gradient.dtype),
            accumulate=True,
        )
        return logits_gradient, None, None, None


def head_logit_gaps(logits: torch.Tensor, head_ids: torch.Tensor, sampled_ids: torch.Tensor) -> torch.Tensor:
    """Return ``z_v - z_y`` for ``[tokens, vocabulary]`` logits, zero where the head is absent."""
    selected = logits.gather(-1, torch.cat((head_ids, sampled_ids.unsqueeze(-1)), dim=-1).long().clamp(min=0)).float()
    return _gaps(selected, head_ids, sampled_ids)


def select_logit_gaps(
    logits: torch.Tensor, head_ids: torch.Tensor, sampled_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``[batch, sequence, vocabulary]`` logits for later use, and ``z_v - z_y`` as ``[batch, sequence, K]``.

    Unlike ``head_logit_gaps``, this allocates no second vocabulary-sized gradient.
    """
    rows, positions = (head_ids != INVALID_TOPK_INDEX).any(-1).nonzero(as_tuple=True)
    head, sampled = head_ids[rows, positions], sampled_ids[rows, positions]
    logits, selected = _SelectLogits.apply(
        logits, rows, positions, torch.cat((head, sampled.unsqueeze(-1)), dim=-1).long().clamp(min=0)
    )
    padded = selected.new_zeros(head_ids.shape)
    return logits, padded.index_put((rows, positions), _gaps(selected, head, sampled))


def _gaps(selected: torch.Tensor, head_ids: torch.Tensor, sampled_ids: torch.Tensor) -> torch.Tensor:
    nonzero = (head_ids != INVALID_TOPK_INDEX) & (head_ids != sampled_ids.unsqueeze(-1))
    return torch.where(nonzero, selected[..., :-1] - selected[..., -1:], 0)


def score_centering_loss(
    log_probs: torch.Tensor, advantages: torch.Tensor, batch: ScoreCenteringBatch
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return per-token loss values whose gradient adds back ``A * drift``.

    Importance weights are already inside the drift, so callers must not apply them again.
    """
    present = batch.sampler.token_ids != INVALID_TOPK_INDEX
    head_log_probs = torch.where(present, log_probs.float().unsqueeze(-1) + batch.logit_gaps, 0)
    with torch.no_grad():
        sampler_log_probs = torch.where(present, batch.sampler.logprobs, 0).float()
        q = sampler_log_probs.exp() * present
        p = head_log_probs.exp() * present
        q_tail = (1 - q.sum(-1, keepdim=True)).clamp(min=MINIMUM_TAIL_MASS)
        p_tail = (1 - p.sum(-1, keepdim=True)).clamp(min=MINIMUM_TAIL_MASS)
        if batch.ratio_cap is None:
            weighted_q, alpha = q, q_tail / p_tail
        else:
            # q * min(p / q, cap), without dividing by a small q.
            weighted_q = torch.minimum(p, batch.ratio_cap * q)
            alpha = torch.minimum(p_tail, batch.ratio_cap * q_tail) / p_tail
        coefficients = weighted_q - alpha * p
        scored = present.any(-1)
        count = scored.sum().clamp(min=1)
        metrics = {
            "score_centering/sampler_tail_mass": ((q_tail.squeeze(-1) * scored).sum() / count).item(),
            "score_centering/coefficient_l1": (coefficients.abs().sum() / count).item(),
        }
    return advantages * (coefficients * head_log_probs).sum(-1), metrics
