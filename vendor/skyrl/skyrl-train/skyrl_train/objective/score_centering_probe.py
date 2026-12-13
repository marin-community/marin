"""Estimate the score-centering logit gradient before an ordinary PPO update.

The behavior policy sampled the rollout. The student is the learner scored
before its update, so its current and PPO snapshot probabilities coincide.
"""

import math

import numpy as np
import torch
from omegaconf import DictConfig
from torch.nn.utils.rnn import pad_sequence

from skyrl_train.config.objective_spec import score_centering_tis_cap
from skyrl_train.objective.score_centering import (
    collate_score_centering,
    ppo_tis_score_centering_correction,
)
from skyrl_train.trajectory_runners.types import TrajectoryBatch
from skyrl_train.training_batch import TrainingInputBatch
from skyrl_train.utils.importance_ratio_diagnostics import POSITION_WINDOW


LONG_RESPONSE_TOKENS = 2048
PROBE_OBSERVED = "score_centering_probe/observed"
PROBE_SAMPLED_TOKENS = "score_centering_probe/sampled_tokens"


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
    if "score_probe_positions" not in trajectory_batch:
        return {}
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
        if len(selected):
            ids, scores = index_rows[row], score_rows[row]
            if ids is None or scores is None or ids.ndim != 2 or scores.shape != ids.shape or len(ids) != len(selected):
                raise ValueError("score probe positions require aligned behavior candidate scores")
            # A queued response can predate a change in K. Its sampled PPO
            # data remains valid, but we cannot combine different probe widths.
            if ids.shape[1] != top_k:
                selected = selected[:0]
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


def consume_score_probe(
    training_input: TrainingInputBatch, algorithm: DictConfig, training_step: int
) -> dict[str, float]:
    """Remove probe tensors before optimization and measure on the final PPO loss mask."""
    positions = training_input.pop("score_probe_positions")
    valid = (training_input.pop("score_topk_indices") >= 0).all(-1)
    valid &= training_input["loss_mask"].gather(1, positions).bool()
    return hypothetical_score_probe(
        training_input.pop("score_old_logprobs"),
        training_input.pop("score_behavior_logprobs"),
        training_input["action_log_probs"].gather(1, positions),
        training_input["rollout_logprobs"].gather(1, positions),
        training_input["advantages"].gather(1, positions),
        valid,
        training_input.pop("score_probe_source_steps"),
        response_positions=positions,
        response_lengths=training_input["response_mask"].sum(-1),
        training_step=training_step,
        loss_tokens=int(training_input["loss_mask"].bool().sum()),
        tis_cap=score_centering_tis_cap(algorithm),
        eps_clip_low=algorithm.eps_clip_low,
        eps_clip_high=algorithm.eps_clip_high,
    )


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
    """Estimate the correction to each token's logit gradient at the student snapshot.

    PPO clipping is inactive for either advantage sign at this snapshot, so
    scale one unit-advantage correction by the finalized advantages.
    Fresh student/behavior disagreement measures engine mismatch. Stale sources
    also contain weight drift. The logit-gradient L1 metrics describe the
    hypothetical correction, including the modeled tail. They do not measure
    parameter gradients or learning benefit.
    """
    future = source_steps > training_step
    future_tokens = int((valid & future).sum())
    valid = valid & ~future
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
    residual = terms.candidate_coefficients[valid]
    count = int(valid.sum())
    coverage = {
        PROBE_OBSERVED: float(count > 0),
        "score_centering_probe/future_source_tokens": float(future_tokens),
        PROBE_SAMPLED_TOKENS: float(count),
        "score_centering_probe/sampled_responses": float(valid.any(-1).sum()),
        "score_centering_probe/loss_tokens": float(loss_tokens),
        "score_centering_probe/coverage": count / loss_tokens if loss_tokens else 0.0,
    }
    if not count:
        return coverage
    p = student_candidates[valid].to(residual.dtype).exp()
    student_mass = p.sum(-1)
    behavior_mass = behavior_candidates[valid].float().exp().sum(-1)
    delta = (student_sampled - behavior_sampled)[valid]
    ordinary = -advantages[valid] * delta.clamp(max=math.log(tis_cap)).exp()
    total = residual.sum(-1)
    unit_logit_l1 = (residual - p * total[:, None]).abs().sum(-1)
    unit_logit_l1 += (1 - student_mass).clamp_min(0) * total.abs()
    logit_l1 = advantages[valid].abs() * unit_logit_l1
    ordinary_logit_l1 = 2 * ordinary.abs() * (1 - student_sampled[valid].exp())
    metrics = {
        "unit_advantage_logit_correction_l1_mean": float(unit_logit_l1.mean()),
        "logit_correction_l1_mean": float(logit_l1.mean()),
        "ordinary_logit_gradient_l1_mean": float(ordinary_logit_l1.mean()),
        "student_omitted_mass_mean": float((1 - student_mass).clamp_min(0).mean()),
        "behavior_omitted_mass_mean": float((1 - behavior_mass).clamp_min(0).mean()),
        "student_behavior_log_ratio_mean": float(delta.mean()),
        "student_behavior_log_ratio_abs_mean": float(delta.abs().mean()),
        "sampled_tis_clipped_fraction": float((delta > math.log(tis_cap)).float().mean()),
        "zero_advantage_fraction": float((advantages[valid] == 0).float().mean()),
        "zero_tail_fraction": float(((1 - student_mass <= 0) | (1 - behavior_mass <= 0)).float().mean()),
    }
    if ordinary_logit_l1.sum() > 0:
        metrics["logit_correction_l1_ratio"] = float(logit_l1.sum() / ordinary_logit_l1.sum())
    metrics.update(
        _coverage_by_position_and_source(
            valid, response_positions, response_lengths, training_step, source_steps, delta
        )
    )
    return coverage | {f"score_centering_probe/{name}": value for name, value in metrics.items()}


def _coverage_by_position_and_source(
    valid: torch.Tensor,  # [B, S]
    response_positions: torch.Tensor,  # [B, S]
    response_lengths: torch.Tensor,  # [B]
    training_step: int,
    source_steps: torch.Tensor,  # [B, S]
    delta: torch.Tensor,  # [valid tokens] student minus behavior log probabilities
) -> dict[str, float]:
    """Describe which response offsets and behavior policy versions contributed."""
    age = training_step - source_steps[valid]
    known = source_steps[valid] >= 0
    lengths = response_lengths.unsqueeze(-1).expand_as(valid)[valid]
    positions = response_positions[valid]
    long_response = lengths >= LONG_RESPONSE_TOKENS
    metrics = {
        "sampled_response_length_mean": float(response_lengths[valid.any(-1)].float().mean()),
        "sampled_response_length_max": float(lengths.max()),
        f"first{POSITION_WINDOW}_tokens": float((positions < POSITION_WINDOW).sum()),
        f"last{POSITION_WINDOW}_tokens": float((positions >= lengths - POSITION_WINDOW).sum()),
        "long_response_tokens": float(long_response.sum()),
        "long_responses": float((valid.any(-1) & (response_lengths >= LONG_RESPONSE_TOKENS)).sum()),
    }
    for name, selected in (("fresh", known & (age == 0)), ("stale", known & (age > 0)), ("unknown", ~known)):
        metrics[f"{name}_source_tokens"] = float(selected.sum())
        if selected.any():
            metrics[f"{name}_student_behavior_log_ratio_abs_mean"] = float(delta[selected].abs().mean())
    if known.any():
        metrics["source_age_mean"] = float(age[known].float().mean())
        metrics["source_age_max"] = float(age[known].max())
    return metrics
