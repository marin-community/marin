# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SkyRL diagnostics for the native single-update PPO learner."""

import numpy as np
import torch
from omegaconf import DictConfig
from skyrl_train.batch_metrics import forward_metrics
from skyrl_train.config.objective_spec import off_policy_correction
from skyrl_train.metric_names import CORRECTION_WEIGHT_MEAN_METRIC
from skyrl_train.objective.correction import compute_correction
from skyrl_train.objective.losses import PolicyLossInputs, ppo_policy_loss
from skyrl_train.run_diagnostics import TokenDecisions
from skyrl_train.training_batch import TrainingInputBatch
from skyrl_train.utils.importance_ratio_diagnostics import LogRatioMonitor

_DRIFT_CELLS = 1 << 20


def policy_metrics(
    data: TrainingInputBatch,
    actions: np.ndarray,
    *,
    algorithm: DictConfig,
    training_metrics_enabled: bool,
    rollout_logprobs_enabled: bool,
) -> tuple[dict[str, float], TokenDecisions]:
    """Compare learner and rollout scores in SkyRL's original padded response coordinates.

    Also return the correction and clipping decision of each loss token, in admission order.
    """
    observed = data.select(["loss_mask", "response_mask", "rollout_logprobs"])
    mask = observed["loss_mask"]
    valid = mask > 0
    if actions.shape != (int(valid.sum()),) or not np.isfinite(actions).all():
        raise ValueError("Expected one finite learner log probability per admitted action")
    scores = torch.from_numpy(actions)
    current = torch.zeros_like(mask, dtype=torch.float32).masked_scatter_(valid, scores)
    old = data.get("action_log_probs")
    # Without separate old scores, single-update PPO uses the detached current
    # scores. Rollout mismatch always uses the independent sampling policy.
    observed["action_log_probs"] = current if old is None else old
    metrics = forward_metrics(
        observed,
        staleness=data["rollout_staleness"],
        algorithm=algorithm,
        training_metrics_enabled=training_metrics_enabled,
        rollout_logprobs_enabled=rollout_logprobs_enabled,
    )
    if actions.size == 1:
        metrics.pop("policy/rollout_train_prob_diff_std", None)
    # validate_learner restricts this path to token TIS and regular PPO.
    # Both reductions can discard padding and tool tokens before doing any work.
    behavior = observed["rollout_logprobs"][valid]
    inputs = PolicyLossInputs(
        log_probs=scores,
        old_log_probs=scores if old is None else old[valid],
        rollout_log_probs=behavior,
        advantages=data["advantages"][valid],
        loss_mask=mask[valid],
    )
    clipped = ppo_policy_loss(inputs, algorithm)
    metrics.update({f"policy/{key}": value for key, value in clipped.metrics.items()})
    weights = data.get("correction_weights")
    correction = compute_correction(inputs.old_log_probs, behavior, inputs.loss_mask, off_policy_correction(algorithm))
    if weights is None:
        metrics.update(correction.metrics)
    else:
        metrics[CORRECTION_WEIGHT_MEAN_METRIC] = weights[valid].float().mean().item()
    assert clipped.clipped is not None
    decisions = TokenDecisions(
        correction.truncated.numpy(),
        correction.masked.numpy(),
        (clipped.clipped & (inputs.advantages < 0)).numpy(),
        (clipped.clipped & (inputs.advantages > 0)).numpy(),
    )

    monitor = LogRatioMonitor(current.device)
    # Bound temporary FP64 tensors to four full-context responses at a time.
    chunk_size = max(1, _DRIFT_CELLS // mask.shape[-1])
    for start in range(0, len(current), chunk_size):
        rows = slice(start, start + chunk_size)
        monitor.add(
            current[rows], observed["action_log_probs"][rows], mask[rows], response_mask=observed["response_mask"][rows]
        )
    metrics.update({f"policy/{key}": value for key, value in monitor.metrics().items()})
    metrics["policy/single_forward"] = float(old is None)
    return metrics, decisions
