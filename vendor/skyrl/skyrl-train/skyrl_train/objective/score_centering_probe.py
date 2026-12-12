"""Estimate how score centering would change ordinary PPO before an update.

The behavior policy sampled the rollout. The student is the learner scored
before its update, so its current and PPO snapshot probabilities coincide.
"""

import math

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from skyrl_train.objective.score_centering import (
    collate_score_centering,
    ppo_tis_score_centering_correction,
)
from skyrl_train.trajectory_runners.types import TrajectoryBatch
from skyrl_train.utils.importance_ratio_diagnostics import POSITION_WINDOW


LONG_RESPONSE_TOKENS = 2048


def collate_score_probe(
    trajectory_batch: TrajectoryBatch,
    response_token_ids: list[list[int]],
    top_k: int,
    *,
    sampled_logprobs: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Keep the sampled response offsets whose loss mask is still active.

    S is the largest number kept in any of B rows. Offsets [B,S] count from
    response token zero, including masked tokens. Candidate IDs and behavior
    log probabilities [B,S,K] use -1 IDs for padding. The student scores
    these same IDs at the queries immediately preceding those offsets.
    """
    positions = trajectory_batch["score_probe_positions"]
    index_rows = trajectory_batch["score_probe_indices"]
    score_rows = trajectory_batch["score_probe_logprobs"]
    if any(len(rows) != len(response_token_ids) for rows in (positions, index_rows, score_rows)):
        raise ValueError("score probe channels must align with response rows")
    source_steps = trajectory_batch.get("rollout_policy_steps")
    source_rows = []
    position_rows, token_rows, compact_indices, compact_scores = [], [], [], []
    for row, response in enumerate(response_token_ids):
        selected = np.asarray(positions[row] if positions[row] is not None else [], dtype=np.int64)
        if np.any(selected < 0) or np.any(selected >= len(response)) or len(np.unique(selected)) != len(selected):
            raise ValueError("score probe positions must be unique response positions")
        if len(selected) and (index_rows[row] is None or score_rows[row] is None):
            raise ValueError("score probe positions require aligned behavior candidate scores")
        keep = np.asarray(trajectory_batch["loss_masks"][row], dtype=np.bool_)[selected]
        selected = selected[keep]
        steps = source_steps[row] if source_steps is not None else None
        source_rows.append(
            torch.full((len(selected),), -1, dtype=torch.int32)
            if steps is None
            else torch.tensor(np.asarray(steps)[selected], dtype=torch.int32)
        )
        position_rows.append(torch.from_numpy(selected))
        token_rows.append(np.asarray(response, dtype=np.int64)[selected].tolist())
        compact_indices.append(index_rows[row][keep] if len(selected) else np.empty((0, top_k), dtype=np.int32))
        compact_scores.append(score_rows[row][keep] if len(selected) else np.empty((0, top_k), dtype=np.float32))
    if not any(len(row) for row in position_rows):
        return {}
    padded_positions = pad_sequence(position_rows, batch_first=True)
    tensors = collate_score_centering(
        compact_indices,
        compact_scores,
        token_rows,
        [[1] * len(row) for row in token_rows],
        top_k,
        sampled_logprobs=sampled_logprobs.gather(1, padded_positions).float(),
    )
    tensors["score_probe_positions"] = padded_positions
    tensors["score_probe_source_steps"] = pad_sequence(source_rows, batch_first=True, padding_value=-1)
    return tensors


@torch.no_grad()
def hypothetical_score_probe(
    student_candidates: torch.Tensor,  # [B, S, K] log probabilities
    behavior_candidates: torch.Tensor,  # [B, S, K] log probabilities
    student_sampled: torch.Tensor,  # [B, S] log probabilities of emitted tokens
    behavior_sampled: torch.Tensor,  # [B, S] log probabilities of emitted tokens
    advantages: torch.Tensor,  # [B, S]
    valid: torch.Tensor,  # [B, S] excludes padding and masked tokens
    source_steps: torch.Tensor,  # [B, S] behavior policy versions, -1 if unknown
    *,
    response_positions: torch.Tensor,  # [B, S] zero-based offsets
    response_lengths: torch.Tensor,  # [B]
    training_step: int,
    loss_tokens: int,
    tis_cap: float,
    eps_clip_low: float,
    eps_clip_high: float,
) -> dict[str, float]:
    """Estimate the extra per-token loss and logit gradient at the student snapshot.

    PPO clipping is inactive for either advantage sign at this snapshot, so
    scale one unit-advantage correction by the finalized advantages.
    Fresh student/behavior disagreement measures engine mismatch. Stale sources
    also contain weight drift. The logit-gradient L1 metrics describe the
    hypothetical correction, including the modeled tail. They do not measure
    parameter gradients or learning benefit.
    """
    terms = ppo_tis_score_centering_correction(
        student_candidates,
        student_candidates,
        behavior_candidates,
        torch.ones_like(advantages),
        valid,
        tis_cap=tis_cap,
        eps_clip_low=eps_clip_low,
        eps_clip_high=eps_clip_high,
    )
    unit_correction = terms.loss
    residual = terms.candidate_coefficients[valid]
    count = int(valid.sum())
    # Historical metric keys use old and current for the same pre-update student.
    metrics = {
        "observed": float(count > 0),
        "sampled_tokens": float(count),
        "sampled_responses": float(valid.any(-1).sum()),
        "loss_tokens": float(loss_tokens),
        "coverage": count / loss_tokens if loss_tokens else 0.0,
        "training_step": float(training_step),
        "current_equals_old": 1.0,
    }
    if not count:
        return {f"score_centering_probe/{name}": value for name, value in metrics.items()}
    unit_advantage = unit_correction[valid]
    student_mass = student_candidates[valid].float().exp().sum(-1)
    behavior_mass = behavior_candidates[valid].float().exp().sum(-1)
    delta = (student_sampled - behavior_sampled)[valid]
    values = advantages[valid] * unit_advantage
    ordinary = -advantages[valid] * delta.clamp(max=math.log(tis_cap)).exp()
    p = student_candidates[valid].to(unit_advantage.dtype).exp()
    total = residual.sum(-1)
    unit_logit_l1 = (residual - p * total[:, None]).abs().sum(-1)
    unit_logit_l1 += (1 - p.sum(-1)).clamp_min(0) * total.abs()
    logit_l1 = advantages[valid].abs() * unit_logit_l1
    ordinary_logit_l1 = 2 * ordinary.abs() * (1 - student_sampled[valid].exp())
    metrics.update(
        {
            "hypothetical_loss_mean": float(values.mean()),
            "hypothetical_loss_abs_mean": float(values.abs().mean()),
            "unit_advantage_loss_mean": float(unit_advantage.mean()),
            "unit_advantage_loss_abs_mean": float(unit_advantage.abs().mean()),
            "ordinary_loss_abs_mean": float(ordinary.abs().mean()),
            "unit_advantage_logit_correction_l1_mean": float(unit_logit_l1.mean()),
            "logit_correction_l1_mean": float(logit_l1.mean()),
            "ordinary_logit_gradient_l1_mean": float(ordinary_logit_l1.mean()),
            "current_omitted_mass_mean": float((1 - student_mass).clamp_min(0).mean()),
            "behavior_omitted_mass_mean": float((1 - behavior_mass).clamp_min(0).mean()),
            "old_behavior_log_ratio_mean": float(delta.mean()),
            "old_behavior_log_ratio_abs_mean": float(delta.abs().mean()),
            "sampled_tis_clipped_fraction": float((delta > math.log(tis_cap)).float().mean()),
            "zero_advantage_fraction": float((advantages[valid] == 0).float().mean()),
            "zero_tail_fraction": float(((1 - student_mass <= 0) | (1 - behavior_mass <= 0)).float().mean()),
        }
    )
    if ordinary_logit_l1.sum() > 0:
        metrics["logit_correction_l1_ratio"] = float(logit_l1.sum() / ordinary_logit_l1.sum())
    metrics.update(
        _coverage_by_position_and_source(
            valid, response_positions, response_lengths, training_step, source_steps, delta, values
        )
    )
    return {f"score_centering_probe/{name}": value for name, value in metrics.items()}


def _coverage_by_position_and_source(
    valid: torch.Tensor,  # [B, S]
    response_positions: torch.Tensor,  # [B, S]
    response_lengths: torch.Tensor,  # [B]
    training_step: int,
    source_steps: torch.Tensor,  # [B, S]
    delta: torch.Tensor,  # [valid tokens] student minus behavior log probabilities
    values: torch.Tensor,  # [valid tokens] hypothetical loss corrections
) -> dict[str, float]:
    """Describe which response offsets and behavior policy versions contributed."""
    metrics = {}
    age = training_step - source_steps[valid]
    known = source_steps[valid] >= 0
    lengths = response_lengths.unsqueeze(-1).expand_as(valid)[valid]
    positions = response_positions[valid]
    long_response = lengths >= LONG_RESPONSE_TOKENS
    metrics.update(
        sampled_response_length_mean=float(response_lengths[valid.any(-1)].float().mean()),
        sampled_response_length_max=float(lengths.max()),
        first256_tokens=float((positions < POSITION_WINDOW).sum()),
        last256_tokens=float((positions >= lengths - POSITION_WINDOW).sum()),
        long_response_tokens=float(long_response.sum()),
        long_responses=float((valid.any(-1) & (response_lengths >= LONG_RESPONSE_TOKENS)).sum()),
    )
    if torch.any(age[known] < 0):
        raise ValueError("score probe source version is ahead of the learner snapshot")
    for name, selected in (("fresh", known & (age == 0)), ("stale", known & (age > 0)), ("unknown", ~known)):
        metrics[f"{name}_source_tokens"] = float(selected.sum())
        if selected.any():
            metrics[f"{name}_old_behavior_log_ratio_abs_mean"] = float(delta[selected].abs().mean())
            metrics[f"{name}_hypothetical_loss_abs_mean"] = float(values[selected].abs().mean())
        selected_long = selected & long_response
        metrics[f"long_response/{name}_tokens"] = float(selected_long.sum())
        if selected_long.any():
            metrics[f"long_response/{name}_old_behavior_log_ratio_abs_mean"] = float(delta[selected_long].abs().mean())
    if known.any():
        metrics["source_age_mean"] = float(age[known].float().mean())
        metrics["source_age_max"] = float(age[known].max())
        metrics["source_policy_step_min"] = float(source_steps[valid][known].min())
        metrics["source_policy_step_max"] = float(source_steps[valid][known].max())
    return metrics
