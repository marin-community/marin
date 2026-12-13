"""Score centering for the PPO objective with truncated behavior importance weights.

The current trainer policy is ``p``, the stored policy before training the
batch is ``o``, and the policy that sampled each token is ``q``.
For a sampled token, PPO contributes ``A * min(o/q, cap) * (p/o) * score(p)``
while its directional clip is inactive, and zero while it is active. The
correction subtracts the expectation of this same score coefficient under q.
All probabilities and clipping decisions in the correction are detached.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from skyrl_train.tensor_math import LOG_PROB_DELTA_CLIP
from skyrl_train.distillation import INVALID_TOPK_INDEX

PROBABILITY_MASS_TOLERANCE = 1e-4


class ScoreCenteringTerms(NamedTuple):
    """Advantage-scaled additive loss and detached, unscaled candidate coefficients."""

    loss: torch.Tensor
    candidate_coefficients: torch.Tensor


def ppo_tis_score_centering_correction(
    current_topk_logprobs: torch.Tensor,
    old_topk_logprobs: torch.Tensor,
    behavior_topk_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    tis_cap: float,
    eps_clip_low: float,
    eps_clip_high: float,
) -> ScoreCenteringTerms:
    """Return the advantage-scaled loss and detached, unscaled candidate coefficients.

    On loss-eligible positions, the loss derivative with respect to candidate logprobs
    is ``advantages[..., None] * candidate_coefficients``. Coefficients already
    integrate TIS and PPO clipping. The caller owns policy weights and reduction.

    The candidates carry exact full-vocabulary logprobs for the same top-k token
    IDs under all three policies. Outside those IDs, q and o are modeled as
    rescaled copies of p, each preserving its measured tail mass. This keeps
    their ratios and PPO clip decision constant over the modeled tail.
    """
    shape = current_topk_logprobs.shape
    if (
        len(shape) != 3
        or shape[-1] == 0
        or old_topk_logprobs.shape != shape
        or behavior_topk_logprobs.shape != shape
        or advantages.shape != shape[:2]
        or loss_mask.shape != shape[:2]
    ):
        raise ValueError("score centering requires aligned [batch, response, top-k] logprobs and advantages")
    if tis_cap <= 0 or not 0 <= eps_clip_low < 1 or eps_clip_high < 0:
        raise ValueError("invalid score-centering TIS or PPO clipping parameter")

    # Invalid sentinel rows are allowed only where the policy loss is masked.
    # Replace them before any exp or multiply so NaN * 0 cannot poison a batch.
    valid = loss_mask.to(torch.bool).unsqueeze(-1)
    compute_dtype = torch.float64 if current_topk_logprobs.dtype == torch.float64 else torch.float32
    masked_logprob = -math.log(shape[-1] + 1)
    current = current_topk_logprobs.to(compute_dtype).masked_fill(~valid, masked_logprob)

    def include_tail(scores: torch.Tensor) -> torch.Tensor:
        # The last column is the omitted mass. Use a finite log for a numerically empty tail.
        remaining = 1 - scores.exp().sum(dim=-1, keepdim=True)
        torch._assert_async(
            torch.isfinite(scores).all() & (remaining >= -PROBABILITY_MASS_TOLERANCE).all(),
            "candidate scores must be finite full-vocabulary log probabilities",
        )
        return torch.cat((scores, remaining.clamp_min(torch.finfo(compute_dtype).tiny).log()), -1)

    with torch.no_grad():
        p = include_tail(current)
        o = include_tail(old_topk_logprobs.to(compute_dtype).masked_fill(~valid, masked_logprob))
        q = include_tail(behavior_topk_logprobs.to(compute_dtype).masked_fill(~valid, masked_logprob))
        delta = p - o
        ratio = delta.clamp(-LOG_PROB_DELTA_CLIP, LOG_PROB_DELTA_CLIP).exp()
        active = torch.where(advantages[..., None] >= 0, ratio <= 1 + eps_clip_high, ratio >= 1 - eps_clip_low)
        active &= delta.abs() <= LOG_PROB_DELTA_CLIP
        # q * min(o/q, cap) * p/o = p * min(1, cap * q/o). The multiplier
        # is constant across the modeled tail. Subtract it from every entry
        # using sum_v p_v * grad(log p_v) = 0, leaving only K terms.
        multiplier = (math.log(tis_cap) + q - o).clamp_max(0).exp() * active
        coefficients = current.exp() * (multiplier[..., :-1] - multiplier[..., -1:])
        scale = advantages.detach().masked_fill(~loss_mask.bool(), 0)
    return ScoreCenteringTerms(scale * (coefficients * current).sum(dim=-1), coefficients)


def collate_score_centering(
    index_rows: list[np.ndarray],
    behavior_rows: list[np.ndarray],
    response_token_ids: list[list[int]],
    loss_masks: list[list[int]],
    top_k: int,
    *,
    sampled_logprobs: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Pad full response candidates, mask loss holes and validate behavior probabilities.

    Rows share response order and shape [response, top_k]. Returned learner
    fields ``score_topk_indices`` and ``score_behavior_logprobs`` have shape
    [batch, response, top_k] and invalid-ID/NaN padding. Sampled scores must agree where the
    chosen token is among the candidates. Callers own evidence provenance.
    """
    size = len(response_token_ids)
    if top_k <= 0 or any(len(rows) != size for rows in (index_rows, behavior_rows, loss_masks)):
        raise ValueError("behavior top-k channels must align with response rows")
    if sampled_logprobs.shape != (size, max(map(len, response_token_ids))):
        raise ValueError("sampled behavior logprobs must align with response rows")

    # Keep temporary copies (especially the sort) to one response. A single
    # padded [1024, 16384, 128] field already occupies 8 GiB at four bytes.
    for row, (ids, scores, response, mask) in enumerate(
        zip(index_rows, behavior_rows, response_token_ids, loss_masks, strict=True)
    ):
        if ids.shape != (len(response), top_k) or scores.shape != ids.shape:
            raise ValueError("behavior top-k width must match the configured capture width")
        values = np.asarray(mask)
        if values.shape != (len(response),) or not np.isin(values, (0, 1)).all():
            raise ValueError("behavior loss masks must align with response tokens")
        active = values.astype(bool)
        ids = ids[active]
        scores = scores[active].astype(np.float32, copy=False)
        ordered = np.sort(ids, axis=-1)
        if (ids < 0).any() or (ordered[:, 1:] == ordered[:, :-1]).any():
            raise ValueError("trainable behavior top-k token IDs must be nonnegative and unique")
        if not np.isfinite(scores).all() or (scores > 0).any():
            raise ValueError("trainable behavior top-k logprobs must be finite and nonpositive")
        if (np.exp(scores).sum(axis=-1) > 1 + PROBABILITY_MASS_TOLERANCE).any():
            raise ValueError("behavior top-k probabilities must be normalized over the full vocabulary")
        matched, columns = np.nonzero(ids == np.asarray(response)[active, None])
        sampled = sampled_logprobs[row, : len(response)].float().numpy()[active]
        if not np.allclose(scores[matched, columns], sampled[matched], rtol=0, atol=1e-4):
            raise ValueError("behavior top-k and sampled-token logprobs disagree for the same token IDs")

    index_dtype = (
        torch.int32 if all(np.can_cast(row.dtype, np.int32, casting="safe") for row in index_rows) else torch.long
    )
    indices = pad_sequence(
        [torch.as_tensor(row, dtype=index_dtype) for row in index_rows],
        batch_first=True,
        padding_value=INVALID_TOPK_INDEX,
    )
    behavior = pad_sequence(
        [torch.as_tensor(row, dtype=torch.float32) for row in behavior_rows], batch_first=True, padding_value=torch.nan
    )
    selected = pad_sequence([torch.tensor(row, dtype=torch.bool) for row in loss_masks], batch_first=True)
    indices.masked_fill_(~selected.unsqueeze(-1), INVALID_TOPK_INDEX)
    behavior.masked_fill_(~selected.unsqueeze(-1), torch.nan)
    return {"score_topk_indices": indices, "score_behavior_logprobs": behavior}
