import re
from collections import defaultdict
from collections.abc import Sequence
from math import fsum
from typing import Dict, List

import numpy as np
import torch
from omegaconf import DictConfig
from torch import Tensor

from skyrl_train.config.objective_spec import off_policy_correction
from skyrl_train.objective.correction import compute_correction
from skyrl_train.rollouts.buffer import RowFacts
from skyrl_train.telemetry import record_rollout_staleness
from skyrl_train.training_batch import TrainingInputBatch
from skyrl_train.trajectory_runners.trajectory_processing import (
    rollout_length_metrics,
    rollout_counter_metrics,
    verifier_score_summary,
)
from skyrl_train.trajectory_runners.trajectory_reward_shaping import (
    aggregate_reward_shaping_components,
    reward_shaping_metrics,
    shaping_groups,
)
from skyrl_train.trajectory_runners.types import BatchFields
from skyrl_train.utils.advantage_estimators import GRPO_FLAT_REWARD_STD_TOLERANCE
from skyrl_train.utils.importance_ratio_diagnostics import mismatch_ratio_metrics
from skyrl_train.metric_reduction import MetricReduction, LocalReduction


def rollout_metrics(facts: Sequence[RowFacts]) -> dict[str, float]:
    """Aggregate admitted rollout counters and row values without reading payloads."""
    token_rewards = any(group.fields.token_rewards for group in facts)
    lengths = [int(length) for group in facts for length in group.response_len]
    successes = [
        passed if has_verdict or not (token_rewards and scalar is not None and length == 0) else False
        for group in facts
        for passed, has_verdict, scalar, length in zip(
            group.rollout_passes, group.verifier_present, group.scalar_values, group.response_len, strict=True
        )
    ]
    has_environment = any(group.env_metrics is not None for group in facts)
    env_metrics = (
        [value for group in facts for value in (group.env_metrics or ({},) * len(group.response_len))]
        if has_environment
        else None
    )
    env_classes = (
        [value for group in facts for value in (group.env_classes or ("",) * len(group.response_len))]
        if has_environment
        else None
    )
    metrics = rollout_length_metrics(lengths, successes, env_metrics, env_classes)
    metrics.update(rollout_counter_metrics([group.group_metrics for group in facts]))
    metrics.update(_facts_shaping_metrics(facts))
    return metrics


def _facts_shaping_metrics(facts: Sequence[RowFacts]) -> dict[str, float]:
    fields = BatchFields.from_groups([group.fields for group in facts])
    if "reward_shaping_components" not in fields.first_group_list_fields or any(group.loop_credit for group in facts):
        return {}
    components = [values for group in facts for values in group.shaping_components]
    totals = [
        0.0 if fields.token_rewards and scalar is not None and length == 0 else total
        for group in facts
        for scalar, length, total in zip(
            group.scalar_values, group.response_len, group.rewards.optimization, strict=True
        )
    ]
    outcomes = [value for group in facts for value in group.rewards.outcome]
    lengths = [value for group in facts for value in group.shaping_response_tokens]
    stops = (
        [value for group in facts for value in group.stop_reasons]
        if "stop_reasons" in fields.first_group_list_fields
        else [None] * len(lengths)
    )
    last = (
        [value for group in facts for value in group.is_last_step]
        if "is_last_step" in fields.first_group_list_fields
        else None
    )
    incidence = [value for group in facts for value in group.loop_incidence]
    family_hits = [value for group in facts for value in group.loop_family_hits]
    groups = shaping_groups(last, len(lengths))
    violations = [value for group in facts for value in group.reasoning_span_violations]
    token_penalties = [value for group in facts for value in group.reasoning_span_token_penalties]
    return reward_shaping_metrics(
        trajectory_components=[aggregate_reward_shaping_components(components, rows) for rows in groups],
        shaped_totals=[totals[rows[-1]] for rows in groups],
        trajectory_outcomes=[outcomes[rows[-1]] for rows in groups],
        trajectory_lengths=[sum(lengths[row] for row in rows) for rows in groups],
        trajectory_stops=[stops[rows[-1]] for rows in groups],
        loop_incidence=[any(incidence[row] for row in rows) for rows in groups],
        trajectory_loop_advantages=[0] * len(groups),
        trajectory_loop_token_counts=[0] * len(groups),
        charged_loop_advantages=[],
        reasoning_span_token_penalties=[sum(token_penalties[row] for row in rows) for rows in groups],
        reasoning_span_incidence=[any(violations[row] for row in rows) for rows in groups],
        loop_family_incidence=[family_hits[rows[-1]] for rows in groups],
    )


MAX_DOMAIN_REWARD_METRICS = 32


def _domain_metric_source_key(source: str | None) -> str:
    """Encode one source as a distinct, tracker-safe metric path segment.

    Lowercase ASCII names stay readable. ``_missing`` denotes absent metadata;
    other names use fixed-width UTF-8 byte escapes under ``_source_``.
    """
    if source is None:
        return "_missing"
    if re.fullmatch(r"[a-z_][a-z0-9_]*", source) and source != "_missing" and not source.startswith("_source_"):
        return source
    encoded = "".join(
        chr(byte) if byte in b"abcdefghijklmnopqrstuvwxyz0123456789" else f"_{byte:02x}"
        for byte in source.encode("utf-8")
    )
    return f"_source_{encoded}"


def _domain_reward_metrics(data_sources: List[str | None], rewards: List[float]) -> Dict[str, float]:
    """Return bounded per-source means with distinct, stable metric names."""
    if len(data_sources) != len(rewards):
        raise ValueError(
            f"Expected one data source per reward, got {len(data_sources)} sources and {len(rewards)} rewards"
        )

    rewards_by_source: Dict[str, List[float]] = defaultdict(list)
    for source, reward in zip(data_sources, rewards, strict=True):
        rewards_by_source[_domain_metric_source_key(source)].append(reward)

    sources = sorted(rewards_by_source)
    metrics = {
        f"reward/domain/{source}/avg_raw_reward": float(np.mean(rewards_by_source[source]))
        for source in sources[:MAX_DOMAIN_REWARD_METRICS]
    }
    if len(sources) > MAX_DOMAIN_REWARD_METRICS:
        overflow = [reward for source in sources[MAX_DOMAIN_REWARD_METRICS:] for reward in rewards_by_source[source]]
        metrics["reward/domain_overflow/avg_raw_reward"] = float(np.mean(overflow))
    return metrics


def reward_metrics(
    facts: Sequence[RowFacts], uids: Sequence[str], *, n_samples_per_prompt: int, step_wise: bool = False
) -> dict[str, float]:
    """Report graded reward, pass, verifier, and domain values from row facts."""
    token_rewards = any(group.fields.token_rewards for group in facts)
    has_unshaped = any("unshaped_rewards" in group.fields.present for group in facts)
    raw_totals, average_totals, sign_totals, passes, graded = [], [], [], [], []
    scores, agents, sources = [], [], []
    for group in facts:
        for row, length in enumerate(group.response_len):
            empty_promoted = token_rewards and group.scalar_values[row] is not None and length == 0
            raw_totals.append(0 if empty_promoted else group.metric_totals[row])
            average_totals.append(0 if empty_promoted else group.compensated_metric_totals[row])
            sign_totals.append(0.0 if empty_promoted else group.reward_sign_totals[row])
            passed = group.passes[row]
            if empty_promoted and not has_unshaped and group.verifier_task_pass[row] is None:
                passed = False
            passes.append(passed)
            # Final turns determine group rewards, but every turn contributes rollout tokens.
            graded.append(group.graded[row] and (not step_wise or group.is_last_step[row]))
            scores.append(group.verifier_scores[row] if group.verifier_scores is not None else None)
            agents.append(group.verifier_agents[row] if group.verifier_agents is not None else None)
            sources.append(group.data_sources[row] if group.data_sources is not None else None)
    indices = [index for index, included in enumerate(graded) if included]
    if not indices:
        return {}
    grouped_passes, grouped_rewards, by_agent = defaultdict(list), defaultdict(list), defaultdict(list)
    for index in indices:
        grouped_passes[uids[index]].append(passes[index])
        grouped_rewards[uids[index]].append(sign_totals[index])
        if scores[index] is not None and isinstance(agents[index], str):
            by_agent[_domain_metric_source_key(agents[index])].append(scores[index])
    informative = {uid for uid, values in grouped_rewards.items() if max(values) > min(values)}
    # These are rollout loss masks, before trajectory selection or learner-side masking.
    loss_tokens = [int(count) for group in facts for count in group.loss_tokens]
    informative_tokens = sum(count for uid, count in zip(uids, loss_tokens, strict=True) if uid in informative)
    metrics = {
        f"reward/avg_pass_at_{n_samples_per_prompt}": sum(any(values) for values in grouped_passes.values())
        / len(grouped_passes),
        "reward/avg_raw_reward": fsum(average_totals[index] for index in indices) / len(indices),
        "reward/informative_group_fraction": len(informative) / len(grouped_rewards),
        "reward/informative_tokens": informative_tokens,
    }
    if total_tokens := sum(loss_tokens):
        metrics["reward/informative_token_fraction"] = informative_tokens / total_tokens
    if any(group.verifier_scores is not None for group in facts):
        coverage, average = verifier_score_summary([scores[index] for index in indices])
        metrics["reward/verifier_score_coverage"] = coverage
        if average is not None:
            metrics["reward/avg_verifier_score"] = average
        metrics.update(
            {
                f"reward/agent/{agent}/avg_verifier_score": float(np.mean(by_agent[agent]))
                for agent in sorted(by_agent)[:MAX_DOMAIN_REWARD_METRICS]
            }
        )
    if any(group.data_sources is not None for group in facts):
        metrics.update(
            _domain_reward_metrics(
                [sources[index] for index in indices], [float(raw_totals[index]) for index in indices]
            )
        )
    return metrics


def _zero_std_group_fraction(uids: Sequence[str], rewards: torch.Tensor) -> float:
    group_rewards: dict[str, list[torch.Tensor]] = {}
    for uid, reward in zip(uids, rewards, strict=True):
        group_rewards.setdefault(uid, []).append(reward)
    if not group_rewards:
        return 0.0
    flat_groups = sum(
        len(group) > 1 and torch.std(torch.stack(group)).item() <= GRPO_FLAT_REWARD_STD_TOLERANCE
        for group in group_rewards.values()
    )
    return flat_groups / len(group_rewards)


def install_correction(
    batch: TrainingInputBatch, algorithm: DictConfig, *, reduction: MetricReduction = LocalReduction()
) -> dict[str, float]:
    """Install configured policy correction weights and return their diagnostics."""
    correction = off_policy_correction(algorithm)
    if not correction.rules:
        return {}
    rollout_logprobs = batch.get("rollout_logprobs")
    if rollout_logprobs is None:
        raise ValueError("off_policy_correction requires rollout_logprobs")
    result = compute_correction(
        batch["action_log_probs"], rollout_logprobs, batch["loss_mask"], correction, reduction=reduction
    )
    batch["correction_weights"] = result.weights
    return result.metrics


def forward_metrics(
    batch: TrainingInputBatch,
    *,
    staleness: Tensor,
    algorithm: DictConfig,
    reduction: MetricReduction = LocalReduction(),
    training_metrics_enabled: bool,
    rollout_logprobs_enabled: bool,
) -> dict[str, float]:
    """Report mismatch and rollout-score diagnostics after a policy forward."""
    metrics = {}
    if batch.get("rollout_logprobs") is None:
        return metrics
    if training_metrics_enabled:
        metrics.update(
            mismatch_ratio_metrics(
                batch["action_log_probs"],
                batch["rollout_logprobs"],
                batch["loss_mask"],
                staleness,
                response_mask=batch["response_mask"],
                eps_clip_low=algorithm.eps_clip_low,
                eps_clip_high=algorithm.eps_clip_high,
                reduction=reduction,
            )
        )
    if rollout_logprobs_enabled:
        valid = batch["loss_mask"] > 0
        differences = (batch["rollout_logprobs"][valid] - batch["action_log_probs"][valid]).exp().abs()
        metrics["policy/rollout_train_prob_diff_mean"] = reduction.mean(differences)
        if reduction.exact_order_statistics:
            metrics["policy/rollout_train_prob_diff_std"] = differences.std().item()
    return metrics


def advantage_metrics(
    batch: TrainingInputBatch,
    *,
    step_wise: bool,
    reduction: MetricReduction = LocalReduction(),
    group_scores: tuple[Sequence[str], Tensor] | None = None,
) -> dict[str, float]:
    """Report reward and advantage diagnostics for finalized training credit."""
    rows = batch.batch_size - batch.metadata.get("pad_size", 0)
    uids = batch.metadata["uids"][:rows]
    rewards = batch["rewards"][:rows].sum(-1)
    if step_wise:
        final_steps = batch["is_last_step"][:rows].bool()
        uids = [uid for uid, is_final in zip(uids, final_steps.tolist(), strict=True) if is_final]
        rewards = rewards[final_steps]
    group_uids, group_rewards = (uids, rewards) if group_scores is None else group_scores
    metrics = {"reward/zero_std_group_fraction": _zero_std_group_fraction(group_uids, group_rewards)}
    advantages = torch.masked_select(batch["advantages"][:rows], batch["response_mask"][:rows].bool())
    average_reward = reduction.mean(rewards)
    average_advantage = reduction.mean(advantages)
    average_absolute = reduction.mean(advantages.abs())
    batch.metadata.setdefault("metrics", {}).update(
        avg_final_rewards=average_reward,
        avg_response_length=batch.metadata["avg_response_length"],
        avg_advantages=average_advantage,
        avg_advantages_abs=average_absolute,
    )
    metrics.update(
        {
            "loss/avg_final_rewards": average_reward,
            "loss/avg_raw_advantages": average_advantage,
            "loss/avg_raw_advantages_abs": average_absolute,
        }
    )
    return metrics


def final_advantage_metrics(
    batch: TrainingInputBatch, *, reduction: MetricReduction = LocalReduction()
) -> dict[str, float]:
    """Count actions with nonzero credit after normalization, loop penalties, and teacher credit."""
    trained = batch["loss_mask"] > 0
    counts = torch.stack((trained.count_nonzero(), (trained & (batch["advantages"] != 0)).count_nonzero()))
    total, nonzero = reduction.combine(counts, "sum").tolist()
    metrics = {"rollout/nonzero_advantage_tokens": nonzero}
    if total:
        metrics["rollout/nonzero_advantage_token_fraction"] = nonzero / total
    return metrics


def token_staleness_metrics(
    batch: TrainingInputBatch, facts: Sequence[RowFacts], *, reduction: MetricReduction = LocalReduction()
) -> dict[str, float]:
    """Report loss-bearing token staleness and compact policy-stamp coverage."""
    trained = batch["loss_mask"] > 0
    count = reduction.sum(trained).item()
    if not count:
        return {}
    charged = batch["rollout_staleness"].masked_fill(~trained, 0)
    spanning = [value for group in facts for value in group.spanning_policy_steps]
    return {
        "async/staleness_tokens_mean": reduction.sum(charged).item() / count,
        "async/staleness_tokens_max": reduction.combine(charged.max(), "max").item(),
        "async/staleness_tokens_ratio": reduction.sum(charged != 0).item() / count,
        "async/staleness_tokens_stamped": sum(sum(group.stamped_loss_tokens) for group in facts) / count,
        "async/staleness_tokens_spanning": torch.tensor(spanning).float().mean().item() if spanning else 0.0,
    }


def consumed_stop_metrics(stop_reasons: Sequence[str | None] | None, sequence_count: int) -> dict[str, float]:
    """Count length stops on admitted sequences; the fraction needs every stop reason."""
    reasons = [None] * sequence_count if stop_reasons is None else stop_reasons
    known = sum(reason is not None and reason != "" for reason in reasons)
    length_stops = sum(reason == "length" for reason in reasons)
    metrics = {
        "sequences": float(sequence_count),
        "length_stop_count": float(length_stops),
        "known_stop_count": float(known),
        "unknown_stop_count": float(sequence_count - known),
    }
    if sequence_count:
        metrics["stop_reason_coverage"] = known / sequence_count
        if known == sequence_count:
            metrics["length_stop_fraction"] = length_stops / sequence_count
    return {f"consumed/{name}": value for name, value in metrics.items()}


def rollout_staleness_metrics(
    stalenesses: Sequence[int], *, global_step: int, max_staleness_steps: int
) -> dict[str, float]:
    """Validate admitted policy ages and report their distribution once per group."""
    record_rollout_staleness(stalenesses, global_step)
    assert max(stalenesses) <= max_staleness_steps, (
        f"batch assembly returned staleness {max(stalenesses)} above max {max_staleness_steps}"
    )
    return {
        "async/staleness_mean": sum(stalenesses) / len(stalenesses),
        "async/staleness_max": max(stalenesses),
        "async/staleness_min": min(stalenesses),
        "async/staleness_ratio": sum(value > 0 for value in stalenesses) / len(stalenesses),
    }
