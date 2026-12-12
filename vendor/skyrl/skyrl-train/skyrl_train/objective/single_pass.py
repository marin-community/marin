"""Detached pre-update scores for one routed PPO mini-batch."""

import torch
from omegaconf import DictConfig

from marinskyrl.runtime_options import SINGLE_PASS_PPO_CORRECTION
from skyrl_train.config.objective_spec import off_policy_correction
from skyrl_train.objective.correction import compute_correction


class SinglePassScores:
    """Collect scores in the order Megatron consumes the microbatches on the last stage."""

    def __init__(self, algorithm: DictConfig):
        self.correction = off_policy_correction(algorithm)
        if self.correction.name != SINGLE_PASS_PPO_CORRECTION:
            raise ValueError("single_pass_ppo supports token TIS only")
        self.scores: list[torch.Tensor] = []
        self.weights: list[torch.Tensor] = []

    def add(
        self, log_probs: torch.Tensor, rollout: torch.Tensor, loss_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return detached old-policy log probabilities and token TIS weights on the input device."""
        # The optimizer runs only after the last backward. All these policy scores
        # use the same weights. Only the current-policy side carries gradient.
        old = log_probs.detach()
        # Keep the driver's FP32 CPU exponential. A device exponential can round
        # differently before a BF16 backward, even with identical policy scores.
        score = old.cpu()
        weights = compute_correction(score, rollout.cpu(), loss_mask.cpu(), self.correction).weights
        self.scores.append(score)
        self.weights.append(weights)
        return old, weights.to(log_probs.device)

    def collect(self) -> dict[str, torch.Tensor]:
        return {
            "action_log_probs": torch.cat(self.scores),
            "correction_weights": torch.cat(self.weights),
        }
