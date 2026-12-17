from dataclasses import dataclass
import math

import torch

from skyrl_train.config.objective_spec import (
    CorrectionAction,
    OffPolicyCorrection,
    SequenceAggregate,
    SequenceRule,
)
from skyrl_train.metric_names import (
    CORRECTION_WEIGHT_MEAN_METRIC,
    CORRECTION_TRUNCATED_FRACTION_METRIC,
    CORRECTION_MASKED_FRACTION_METRIC,
)
from skyrl_train.tensor_math import LOG_PROB_DELTA_CLIP
from skyrl_train.metric_reduction import LocalReduction, MetricReduction


@dataclass(frozen=True)
class CorrectionResult:
    """Numerator weights, metrics, and which valid tokens each rule truncated or masked."""

    weights: torch.Tensor
    metrics: dict[str, float]
    truncated: torch.Tensor
    masked: torch.Tensor


@torch.no_grad()
def compute_correction(
    old_log_probs: torch.Tensor,
    rollout_log_probs: torch.Tensor,
    loss_mask: torch.Tensor,
    correction: OffPolicyCorrection,
    *,
    reduction: MetricReduction = LocalReduction(),
) -> CorrectionResult:
    """Return detached policy numerator weights and token-weighted correction statistics."""
    assert old_log_probs.shape == rollout_log_probs.shape == loss_mask.shape
    valid = loss_mask > 0
    old = torch.where(valid, old_log_probs, 0).float()
    rollout = torch.where(valid, rollout_log_probs, 0).float()
    log_ratio = old - rollout
    weights = torch.ones_like(log_ratio)
    masked = torch.zeros_like(valid)
    truncated = torch.zeros_like(valid)
    for rule in correction.rules:
        delta = log_ratio
        if isinstance(rule, SequenceRule) and rule.aggregate is not SequenceAggregate.EXTREME_TOKEN:
            delta = log_ratio.sum(dim=-1, keepdim=True)
            if rule.aggregate is SequenceAggregate.GEOMETRIC:
                delta = delta / valid.sum(dim=-1, keepdim=True).clamp(min=1)
            else:
                delta = delta.clamp(-LOG_PROB_DELTA_CLIP, LOG_PROB_DELTA_CLIP)
        if rule.action is CorrectionAction.TRUNCATE:
            log_high = math.log(rule.high)
            weights *= delta.clamp(max=log_high).exp()
            truncated |= delta > log_high
        else:
            keep = torch.ones_like(delta, dtype=torch.bool)
            if rule.low is not None:
                keep &= delta >= math.log(rule.low)
            if rule.high is not None:
                keep &= delta <= math.log(rule.high)
            if isinstance(rule, SequenceRule) and rule.aggregate is SequenceAggregate.EXTREME_TOKEN:
                keep = (keep | ~valid).all(dim=-1, keepdim=True)
            weights *= keep
            masked |= ~keep
    weights = torch.where(valid, weights, 0)
    count = reduction.sum(valid).clamp(min=1)
    weight_total = reduction.sum(weights)
    truncated_total = reduction.sum(truncated & valid)
    masked_total = reduction.sum(masked & valid)
    metrics = (
        {
            CORRECTION_WEIGHT_MEAN_METRIC: (weight_total / count).item(),
            CORRECTION_TRUNCATED_FRACTION_METRIC: (truncated_total / count).item(),
            CORRECTION_MASKED_FRACTION_METRIC: (masked_total / count).item(),
        }
        if correction.rules
        else {}
    )
    return CorrectionResult(weights, metrics, truncated & valid, masked & valid)
