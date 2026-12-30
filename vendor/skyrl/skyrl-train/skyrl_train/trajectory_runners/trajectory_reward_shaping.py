from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import re
from typing import Any

import numpy as np
from rolloutengine.models import LENGTH_STOP_REASON

from skyrl_train.config.reasoning_span_penalty import ReasoningSpanPenaltyConfig, ReasoningSpanPenaltyTarget
from skyrl_train.config.closure_compiler import ClosureCompilerConfig
from verifyit.closure_compiler import CLOSURE_VIOLATIONS_KEY, FailureClass, StructuralViolation
from skyrl_train.config.reward_shaping import (
    LoopCreditConfig,
    OverlongPenaltyConfig,
    parse_trajectory_reward_shaping_config,
)
from skyrl_train.error_treatment import ErrorTreatment
from skyrl_train.trajectory_runners.loop_detection import (
    TailLoop,
    action_identities,
    detect_tail_loop,
    has_periodic_cycle,
    has_periodic_run,
    near_duplicate_chain,
    ngram_degeneration_ratio,
)
from skyrl_train.trajectory_runners.types import (
    ERROR_IDENTITIES_KEY,
    REWARD_SHAPING_COMPONENT_NAMES,
    TrajectoryBatch,
    RewardShapingComponents,
    RewardShapingLoopSpan,
)


SHAPING_METRIC_PREFIX = "generate/reward_shaping"
REWARD_SHAPING_ROW_KEYS = (
    "reward_shaping_components",
    "reward_shaping_loop_spans",
    "reward_shaping_loop_family_hits",
    "loop_advantages",
    "reward_shaping_versions",
    "verifier_tests",
    "verification_results",
    "evidence_messages",
    "exception_types",
    ERROR_IDENTITIES_KEY,
    "error_treatments",
    "server_errors",
)


@dataclass(frozen=True)
class NormalizedReward:
    values: tuple[float, ...]
    scalar: bool

    @classmethod
    def from_output(cls, reward: float | Sequence[float]) -> "NormalizedReward":
        if isinstance(reward, Sequence) and not isinstance(reward, (str, bytes)):
            return cls(tuple(float(value) for value in reward), scalar=False)
        return cls((float(reward),), scalar=True)

    @property
    def outcome(self) -> float:
        return self.values[-1] if self.values else 0.0

    @property
    def total(self) -> float:
        return sum(self.values)

    def to_output(self) -> float | list[float]:
        return self.values[0] if self.scalar else list(self.values)

    def with_penalty(self, loss_mask: Sequence[int], penalty: float) -> float | list[float]:
        if self.scalar:
            return self.values[0] + penalty
        shaped = list(self.values)
        if penalty == 0:
            return shaped
        active_positions = [position for position, active in enumerate(loss_mask) if active]
        if not active_positions:
            raise ValueError("cannot apply a trajectory penalty without a trainable response token")
        shaped[active_positions[-1]] += penalty
        return shaped


def tail_loop(
    response_ids: Sequence[int],
    loss_mask: Sequence[int],
    config: LoopCreditConfig,
) -> TailLoop | None:
    """Find a repeating trainable suffix and return its original token coordinates."""
    return detect_tail_loop(
        response_ids,
        loss_mask,
        max_period_tokens=config.max_period_tokens,
        tail_tokens=config.tail_tokens,
        minimum_occurrences=config.minimum_occurrences,
    )


def _tail_loop_span(
    response_ids: Sequence[int], loss_mask: Sequence[int], config: LoopCreditConfig
) -> RewardShapingLoopSpan | None:
    hit = tail_loop(response_ids, loss_mask, config)
    if hit is None:
        return None
    return {"start": hit.start + hit.period * (config.minimum_occurrences - 1), "end": hit.end}


def _build_loop_credit(
    response_ids: Sequence[Sequence[int]],
    loss_masks: Sequence[Sequence[int]],
    groups: Sequence[Sequence[int]],
    excluded: Sequence[bool],
    config: LoopCreditConfig,
) -> tuple[list[list[RewardShapingLoopSpan]], list[list[float]]]:
    final_indices = {group[-1] for group in groups}
    detected_spans = [
        _tail_loop_span(response, loss_mask, config) if index in final_indices else None
        for index, (response, loss_mask) in enumerate(zip(response_ids, loss_masks))
    ]
    spans = [[span] if span is not None else [] for span in detected_spans]
    advantages = [[0.0] * len(response) for response in response_ids]
    for group in groups:
        final_index = group[-1]
        span = detected_spans[final_index]
        charged_positions = set() if span is None else set(range(span["start"], span["end"]))
        if excluded[final_index] or not charged_positions or config.advantage_penalty_per_token == 0:
            continue
        realized_penalty = min(
            config.advantage_penalty_per_token,
            config.max_advantage_penalty / len(charged_positions),
        )
        for position in charged_positions:
            advantages[final_index][position] = -realized_penalty
    return spans, advantages


def _metric_key(value: str | None) -> str:
    normalized = "missing" if value is None else str(value).strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", normalized).strip("_") or "missing"


def _empty_components() -> RewardShapingComponents:
    return {
        "passthrough": 0.0,
        "non_termination": 0.0,
        "overlong": 0.0,
        "successful_length": 0.0,
        "reasoning_span": 0.0,
        "loop": 0.0,
    }


def _loop_family_hit(
    response_ids: Sequence[int],
    loss_mask: Sequence[int],
    identities: Sequence[str] | None,
    config: LoopCreditConfig,
) -> bool:
    """Check action repetition and tokens from the final trainable segment."""
    if identities is not None:
        if near_duplicate_chain(
            identities,
            window=config.family.near_dup_window,
            chain=config.family.near_dup_chain,
            threshold=config.family.near_dup_jaccard,
        ):
            return True
        if has_periodic_cycle(identities, threshold=config.family.near_dup_jaccard):
            return True
    if has_periodic_run(response_ids, loss_mask, config.family):
        return True
    ratio = ngram_degeneration_ratio(
        response_ids, loss_mask, n=config.family.ngram, min_tokens=config.family.ngram_min_tokens
    )
    return ratio is not None and ratio < config.family.ngram_ratio_threshold


def _loop_family_hits(
    response_ids: Sequence[Sequence[int]],
    loss_masks: Sequence[Sequence[int]],
    groups: Sequence[Sequence[int]],
    excluded: Sequence[bool],
    identities: Sequence[Sequence[str] | None],
    config: LoopCreditConfig,
) -> list[bool]:
    """Detect the family on each eligible final row, regardless of outcome or penalty magnitude."""
    hits = [False] * len(response_ids)
    for group in groups:
        index = group[-1]
        if excluded[index]:
            continue
        hits[index] = _loop_family_hit(response_ids[index], loss_masks[index], identities[index], config)
    return hits


def aggregate_reward_shaping_components(
    components: Sequence[RewardShapingComponents], indices: Sequence[int]
) -> RewardShapingComponents:
    return {name: sum(components[index].get(name, 0.0) for index in indices) for name in REWARD_SHAPING_COMPONENT_NAMES}


def _soft_overlong_penalty(response_length: int, config: OverlongPenaltyConfig) -> float:
    if config.l_cache == 0:
        return 0.0
    penalty_start = config.l_max - config.l_cache
    if response_length <= penalty_start:
        return 0.0
    penalty_fraction = min((response_length - penalty_start) / config.l_cache, 1.0)
    return -penalty_fraction * config.penalty_scale


def shaping_groups(is_last_step: Sequence[bool] | None, batch_size: int) -> list[list[int]]:
    if is_last_step is None:
        return [[index] for index in range(batch_size)]
    if len(is_last_step) != batch_size:
        raise ValueError("is_last_step must have one entry per generated row")

    groups: list[list[int]] = []
    current: list[int] = []
    for index, last in enumerate(is_last_step):
        current.append(index)
        if last:
            groups.append(current)
            current = []
    if current:
        raise ValueError("step-wise trajectory batch must mark the final row of every trajectory")
    return groups


def _reasoning_span_evidence(
    output: TrajectoryBatch, batch_size: int
) -> tuple[list[int], list[list[int]], list[float]]:
    violations = output.get("reasoning_span_violations") or [0] * batch_size
    violation_tokens = output.get("reasoning_span_violation_tokens") or [[] for _ in range(batch_size)]
    token_penalties = output.get("reasoning_span_token_penalties") or [0.0] * batch_size
    if not (len(violations) == len(violation_tokens) == len(token_penalties) == batch_size):
        raise ValueError("reasoning span evidence must have one entry per generated row")
    return violations, violation_tokens, token_penalties


def refresh_trajectory_reward_shaping_metrics(output: TrajectoryBatch) -> None:
    """Recompute shaping metrics after concatenation, filtering, or replacement."""
    components = output.get("reward_shaping_components")
    if components is None:
        return

    batch_size = len(output["response_ids"])
    if len(components) != batch_size:
        raise ValueError("reward shaping components must have one entry per generated row")
    outcomes = output.get("unshaped_rewards")
    spans = output.get("reward_shaping_loop_spans")
    loop_advantages = output.get("loop_advantages")
    violations, violation_tokens, token_penalties = _reasoning_span_evidence(output, batch_size)
    if (
        outcomes is None
        or spans is None
        or loop_advantages is None
        or len(outcomes) != batch_size
        or len(spans) != batch_size
        or len(loop_advantages) != batch_size
    ):
        raise ValueError("shaped outputs must retain outcomes, loop spans, and loop advantages for every generated row")
    # Exclude marker penalties from loop credit metrics.
    loop_advantages = [list(row) for row in loop_advantages]
    for index, penalty in enumerate(token_penalties):
        for position in violation_tokens[index] if penalty else ():
            loop_advantages[index][position] -= penalty / len(violation_tokens[index])

    for index, row in enumerate(output.get("closure_advantages") or ()):
        for position, value in enumerate(row):
            loop_advantages[index][position] -= value

    stop_reasons = output.get("stop_reasons")
    if stop_reasons is None:
        stop_reasons = [None] * batch_size
    groups = shaping_groups(output.get("is_last_step"), batch_size)
    response_lengths = [sum(bool(value) for value in loss_mask) for loss_mask in output["loss_masks"]]
    trajectory_components = [aggregate_reward_shaping_components(components, group) for group in groups]
    shaped_totals = [NormalizedReward.from_output(output["rewards"][group[-1]]).total for group in groups]
    trajectory_lengths = [sum(response_lengths[index] for index in group) for group in groups]
    trajectory_stops = [stop_reasons[group[-1]] for group in groups]
    trajectory_outcomes = [float(outcomes[group[-1]]) for group in groups]
    trajectory_loop_advantages = [sum(sum(loop_advantages[index]) for index in group) for group in groups]
    trajectory_loop_token_counts = [
        sum(sum(value < 0 for value in loop_advantages[index]) for index in group) for group in groups
    ]
    charged_loop_advantages = [
        value for sample_advantages in loop_advantages for value in sample_advantages if value < 0
    ]
    loop_incidence = [any(spans[index] for index in group) for group in groups]
    family_hits = output.get("reward_shaping_loop_family_hits")
    if family_hits is not None and len(family_hits) != batch_size:
        raise ValueError("loop family hits must have one entry per generated row")
    loop_family_incidence = (
        [bool(family_hits[group[-1]]) for group in groups] if family_hits is not None else None
    )
    refreshed_metrics = reward_shaping_metrics(
        trajectory_components=trajectory_components,
        shaped_totals=shaped_totals,
        trajectory_lengths=trajectory_lengths,
        trajectory_stops=trajectory_stops,
        trajectory_outcomes=trajectory_outcomes,
        trajectory_loop_advantages=trajectory_loop_advantages,
        trajectory_loop_token_counts=trajectory_loop_token_counts,
        charged_loop_advantages=charged_loop_advantages,
        loop_incidence=loop_incidence,
        loop_family_incidence=loop_family_incidence,
        reasoning_span_token_penalties=[sum(token_penalties[index] for index in group) for group in groups],
        reasoning_span_incidence=[any(violations[index] for index in group) for group in groups],
    )
    closure_errors = output.get(CLOSURE_VIOLATIONS_KEY)
    closure_advantages = output.get("closure_advantages")
    if closure_errors is not None:
        for failure_class in FailureClass:
            refreshed_metrics[
                f"{SHAPING_METRIC_PREFIX}/closure_compiler/class_{failure_class.value}"
            ] = sum(
                error.reporting_class == failure_class
                for row in closure_errors
                for error in row
            )
    if closure_advantages is not None:
        refreshed_metrics[f"{SHAPING_METRIC_PREFIX}/closure_compiler/penalty_mean"] = (
            -sum(map(sum, closure_advantages)) / max(1, len(groups))
        )
    metrics = output.get("rollout_metrics") or {}
    stop_reason_prefix = f"{SHAPING_METRIC_PREFIX}/stop_reason/"
    for key in [key for key in metrics if key in refreshed_metrics or key.startswith(stop_reason_prefix)]:
        del metrics[key]
    metrics.update(refreshed_metrics)
    output["rollout_metrics"] = metrics


def reward_shaping_metrics(
    *,
    trajectory_components: Sequence[RewardShapingComponents],
    shaped_totals: Sequence[float],
    trajectory_lengths: Sequence[float],
    trajectory_stops: Sequence[str | None],
    trajectory_outcomes: Sequence[float],
    trajectory_loop_advantages: Sequence[float],
    trajectory_loop_token_counts: Sequence[float],
    charged_loop_advantages: Sequence[float],
    loop_incidence: Sequence[bool],
    reasoning_span_token_penalties: Sequence[float],
    reasoning_span_incidence: Sequence[bool],
    loop_family_incidence: Sequence[bool] | None = None,
) -> dict[str, float]:
    """Aggregate trajectory-level shaping scalars and charged token values.

    ``loop_family_incidence`` carries final-row detector hits separately from
    the penalties. Pass ``None`` when the batch has no detector evidence. The
    ``*_pass_fp`` rates are tripwires for the outcome gate: they stay zero in
    the shaping path (which raises on the same condition) but this aggregation
    also replays components built elsewhere, where no raise protects the gate.
    """
    penalties = [sum(values.values()) for values in trajectory_components]
    reasoning_span_penalties = [
        values.get("reasoning_span", 0.0) + penalty
        for values, penalty in zip(trajectory_components, reasoning_span_token_penalties)
    ]
    correct_loop_incidence = [
        incidence for incidence, outcome in zip(loop_incidence, trajectory_outcomes) if outcome > 0
    ]
    refreshed_metrics = {
        f"{SHAPING_METRIC_PREFIX}/outcome_reward_mean": float(np.mean(trajectory_outcomes)),
        f"{SHAPING_METRIC_PREFIX}/optimization_reward_before_mean": float(
            np.mean([shaped - penalty for shaped, penalty in zip(shaped_totals, penalties)])
        ),
        f"{SHAPING_METRIC_PREFIX}/shaped_reward_mean": float(np.mean(shaped_totals)),
        f"{SHAPING_METRIC_PREFIX}/penalty_mean": float(np.mean(penalties)),
        f"{SHAPING_METRIC_PREFIX}/passthrough_penalty_mean": float(
            np.mean([values.get("passthrough", 0.0) for values in trajectory_components])
        ),
        f"{SHAPING_METRIC_PREFIX}/non_termination_penalty_mean": float(
            np.mean([values["non_termination"] for values in trajectory_components])
        ),
        f"{SHAPING_METRIC_PREFIX}/loop_penalty_mean": float(
            np.mean([values["loop"] for values in trajectory_components])
        ),
        f"{SHAPING_METRIC_PREFIX}/loop_penalty_incidence": float(
            np.mean([values["loop"] < 0 for values in trajectory_components])
        ),
        f"{SHAPING_METRIC_PREFIX}/non_termination_pass_fp": float(
            np.mean(
                [
                    values["non_termination"] < 0 and outcome > 0
                    for values, outcome in zip(trajectory_components, trajectory_outcomes)
                ]
            )
        ),
        f"{SHAPING_METRIC_PREFIX}/loop_penalty_pass_fp": float(
            np.mean(
                [
                    values["loop"] < 0 and outcome > 0
                    for values, outcome in zip(trajectory_components, trajectory_outcomes)
                ]
            )
        ),
        **(
            {
                f"{SHAPING_METRIC_PREFIX}/loop_family_incidence": float(np.mean(loop_family_incidence)),
                f"{SHAPING_METRIC_PREFIX}/loop_family_incidence_failed": float(
                    np.mean(
                        [
                            family and outcome <= 0
                            for family, outcome in zip(loop_family_incidence, trajectory_outcomes)
                        ]
                    )
                ),
            }
            if loop_family_incidence is not None
            else {}
        ),
        f"{SHAPING_METRIC_PREFIX}/successful_length_penalty_mean": float(
            np.mean([values["successful_length"] for values in trajectory_components])
        ),
        f"{SHAPING_METRIC_PREFIX}/overlong_penalty_mean": float(
            np.mean([values["overlong"] for values in trajectory_components])
        ),
        f"{SHAPING_METRIC_PREFIX}/reasoning_span_penalty_mean": float(np.mean(reasoning_span_penalties)),
        f"{SHAPING_METRIC_PREFIX}/loop_incidence": float(np.mean(loop_incidence)),
        f"{SHAPING_METRIC_PREFIX}/loop_incidence_correct": float(
            np.mean(correct_loop_incidence) if correct_loop_incidence else 0.0
        ),
        f"{SHAPING_METRIC_PREFIX}/loop_advantage_mean": float(np.mean(trajectory_loop_advantages)),
        f"{SHAPING_METRIC_PREFIX}/loop_advantage_per_token_mean": float(
            np.mean(charged_loop_advantages) if charged_loop_advantages else 0.0
        ),
        f"{SHAPING_METRIC_PREFIX}/loop_charged_tokens_mean": float(np.mean(trajectory_loop_token_counts)),
        f"{SHAPING_METRIC_PREFIX}/non_termination_incidence": float(
            np.mean([values["non_termination"] < 0 for values in trajectory_components])
        ),
        f"{SHAPING_METRIC_PREFIX}/passthrough_incidence": float(
            np.mean([values.get("passthrough", 0.0) < 0 for values in trajectory_components])
        ),
        f"{SHAPING_METRIC_PREFIX}/successful_length_incidence": float(
            np.mean([values["successful_length"] < 0 for values in trajectory_components])
        ),
        f"{SHAPING_METRIC_PREFIX}/overlong_incidence": float(
            np.mean([values["overlong"] < 0 for values in trajectory_components])
        ),
        f"{SHAPING_METRIC_PREFIX}/reasoning_span_incidence": float(np.mean(reasoning_span_incidence)),
        f"{SHAPING_METRIC_PREFIX}/response_tokens_mean": float(np.mean(trajectory_lengths)),
        f"{SHAPING_METRIC_PREFIX}/response_tokens_max": float(max(trajectory_lengths, default=0)),
    }
    for stop_reason in trajectory_stops:
        key = f"{SHAPING_METRIC_PREFIX}/stop_reason/{_metric_key(stop_reason)}"
        refreshed_metrics[key] = refreshed_metrics.get(key, 0.0) + 1.0
    return refreshed_metrics


def _charge_reasoning_spans(
    group: Sequence[int],
    violations: Sequence[int],
    violation_tokens: Sequence[Sequence[int]],
    loop_advantages: list[list[float]],
    token_penalties: list[float],
    config: ReasoningSpanPenaltyConfig,
) -> float:
    """Charge a trajectory's malformed reasoning spans to their marker tokens, or return the reward penalty."""
    count = sum(violations[index] for index in group)
    located = [(index, position) for index in group for position in violation_tokens[index]]
    if not count or not config.penalty:
        return 0.0
    if config.target == ReasoningSpanPenaltyTarget.MARKER and len(located) == count:
        for index, position in located:
            loop_advantages[index][position] -= config.penalty
            token_penalties[index] -= config.penalty
        return 0.0
    return -config.penalty


def shape_trajectory_rewards(
    output: TrajectoryBatch, raw_config: Mapping[str, Any] | None
) -> None:
    """Build runner-independent reward penalties and token-local loop credit.

    Raw task outcomes are copied to ``unshaped_rewards`` before any shared
    shaping. Pass-through, non-termination, DAPO soft-overlong, and successful-length
    penalties remain additive to the optimization reward. Loop detection
    instead emits ``loop_advantages``; the trainer adds that channel after
    advantage normalization. A malformed reasoning span is charged to the
    reward or to its marker token in ``loop_advantages``. The outcome-gated
    ``non_termination`` and ``loop.penalty`` components charge only failed
    trajectories, cap jointly at the larger magnitude, and raise if a passing
    row is ever charged. Neither path alters pass-rate or verifier-accuracy
    metrics that consume the raw channel. The optional length-stop acceptance rule
    caps the training outcome and reward after shaping. The rollout archive retains
    the original grader verdict.
    """
    length_stopped_turns = output.pop("length_stopped_turns", None)
    config = parse_trajectory_reward_shaping_config(raw_config)
    if not config.enabled:
        return

    response_ids = output["response_ids"]
    loss_masks = output["loss_masks"]
    rewards = output["rewards"]
    batch_size = len(response_ids)
    if not (len(loss_masks) == len(rewards) == batch_size):
        raise ValueError("response IDs, loss masks, and rewards must have the same batch size")

    stop_reasons = output.get("stop_reasons")
    if stop_reasons is None:
        stop_reasons = [None] * batch_size
    if len(stop_reasons) != batch_size:
        raise ValueError("stop reasons must have one entry per trajectory")

    error_treatments = output.get("error_treatments")
    if error_treatments is None:
        error_treatments = [None] * batch_size
    if len(error_treatments) != batch_size:
        raise ValueError("error treatments must have one entry per trajectory")

    normalized_rewards = [NormalizedReward.from_output(reward) for reward in rewards]
    existing_outcomes = output.get("unshaped_rewards")
    if existing_outcomes is not None and len(existing_outcomes) != batch_size:
        raise ValueError("unshaped rewards must have one entry per trajectory")
    outcomes = (
        [float(value) for value in existing_outcomes]
        if existing_outcomes is not None
        else [reward.outcome for reward in normalized_rewards]
    )
    output["unshaped_rewards"] = outcomes

    excluded = output.get("exclude_from_baseline")
    if excluded is None:
        excluded = [False] * batch_size
    if len(excluded) != batch_size:
        raise ValueError("exclude_from_baseline must have one entry per trajectory")

    reasoning_violations, violation_tokens, _ = _reasoning_span_evidence(output, batch_size)
    closure_violations = output.get(CLOSURE_VIOLATIONS_KEY) or [[] for _ in response_ids]
    if len(closure_violations) != batch_size:
        raise ValueError("closure violations must have one entry per row")
    closure_advantages = [[0.0] * len(ids) for ids in response_ids]

    evidence_messages = output.get("evidence_messages")
    if evidence_messages is not None and len(evidence_messages) != batch_size:
        raise ValueError("evidence_messages must have one entry per generated row")
    if config.loop.penalty > 0 and (
        evidence_messages is None or any(messages is None for messages in evidence_messages)
    ):
        raise ValueError(
            "loop.penalty requires evidence_messages with one message list per generated row; "
            "the shaping path derives each row's acting assistant turns from them"
        )
    identities = (
        [None] * batch_size
        if evidence_messages is None
        else [None if messages is None else action_identities(messages) for messages in evidence_messages]
    )

    token_penalties = [0.0] * batch_size
    components = [_empty_components() for _ in range(batch_size)]
    shaped_rewards = [reward.to_output() for reward in normalized_rewards]
    response_lengths = [sum(bool(value) for value in loss_mask) for loss_mask in loss_masks]
    accepted_stops = set(config.non_termination.accepted_stop_reasons)
    groups = shaping_groups(output.get("is_last_step"), batch_size)
    all_loop_spans, loop_advantages = _build_loop_credit(
        response_ids,
        loss_masks,
        groups,
        excluded,
        config.loop,
    )

    # Record hits for eligible final rows regardless of outcome or penalty magnitude.
    loop_family_hits = _loop_family_hits(
        response_ids, loss_masks, groups, excluded, identities, config.loop
    )

    for group in groups:
        final_index = group[-1]
        trajectory_length = sum(response_lengths[index] for index in group)
        final_components = components[final_index]

        if not excluded[final_index]:
            normalized_treatment = (
                None if error_treatments[final_index] is None else str(error_treatments[final_index]).strip().lower()
            )
            if normalized_treatment == ErrorTreatment.PASSTHROUGH.value:
                final_components["passthrough"] = -config.passthrough.penalty
            final_components["overlong"] = _soft_overlong_penalty(trajectory_length, config.overlong)
            normalized_stop = (
                None if stop_reasons[final_index] is None else str(stop_reasons[final_index]).strip().lower()
            )
            # Non-termination and loop charges never touch passing trajectories: a
            # timeout- or stall-stopped episode can still pass final-state grading.
            if normalized_stop not in accepted_stops and outcomes[final_index] <= 0:
                final_components["non_termination"] = -config.non_termination.penalty
            if config.loop.penalty > 0 and outcomes[final_index] <= 0 and loop_family_hits[final_index]:
                final_components["loop"] = -config.loop.penalty
            # The overrun signals cap jointly: a timeout that also fired the loop
            # family charges once, at the larger configured magnitude.
            cap = max(config.non_termination.penalty, config.loop.penalty)
            charged = -(final_components["non_termination"] + final_components["loop"])
            if charged > cap:
                final_components["loop"] = -(cap + final_components["non_termination"])
            if outcomes[final_index] > 0:
                charged_tokens = max(0, trajectory_length - config.successful_length.free_tokens)
                final_components["successful_length"] = -min(
                    config.successful_length.max_penalty,
                    charged_tokens * config.successful_length.penalty_per_token,
                )
            final_components["reasoning_span"] = _charge_reasoning_spans(
                group, reasoning_violations, violation_tokens, loop_advantages, token_penalties, config.reasoning_span
            )
            if config.closure_compiler.enabled and _failed_outcome(
                output, final_index, outcomes[final_index]
            ):
                _charge_closure_violations(
                    group,
                    closure_violations,
                    loss_masks,
                    loop_advantages,
                    closure_advantages,
                    config.closure_compiler,
                )

        penalty = sum(sum(components[index].values()) for index in group)
        shaped_rewards[final_index] = normalized_rewards[final_index].with_penalty(loss_masks[final_index], penalty)

    for group in groups:
        final_index = group[-1]
        if outcomes[final_index] > 0 and not excluded[final_index]:
            charged = [
                name
                for name in ("non_termination", "loop")
                if components[final_index][name] < 0
            ]
            if charged:
                raise ValueError(f"reward shaping charged a passing trajectory: {', '.join(charged)}")

        if config.cap_length_stopped_rewards and any(
            stop_reasons[index] == LENGTH_STOP_REASON
            or (length_stopped_turns is not None and length_stopped_turns[index])
            for index in group
        ):
            for index in group:
                reward = NormalizedReward.from_output(shaped_rewards[index])
                shaped_rewards[index] = replace(reward, values=tuple(min(value, 0.0) for value in reward.values)).to_output()
                outcomes[index] = min(outcomes[index], 0.0)
                if (credits := output.get("token_level_shaping")) is not None:
                    credits[index] = [min(value, 0.0) for value in credits[index]]
                if (results := output.get("verification_results")) is not None:
                    result = results[index]
                    if result is not None and result.score is not None:
                        results[index] = replace(result, score=min(result.score, result.score_min), passed=False)

    output["rewards"] = shaped_rewards
    output["reward_shaping_components"] = components
    output["reward_shaping_loop_spans"] = all_loop_spans
    output["reward_shaping_loop_family_hits"] = loop_family_hits
    output["loop_advantages"] = loop_advantages
    output["reasoning_span_violations"] = list(reasoning_violations)
    output["reasoning_span_violation_tokens"] = [list(tokens) for tokens in violation_tokens]
    output["reasoning_span_token_penalties"] = token_penalties
    if config.closure_compiler.enabled:
        output["closure_advantages"] = closure_advantages
    output["reward_shaping_versions"] = [config.schema_version] * batch_size
    refresh_trajectory_reward_shaping_metrics(output)


def _failed_outcome(output: TrajectoryBatch, index: int, outcome: float) -> bool:
    available = output.get("unshaped_reward_available")
    if available is not None and not available[index]:
        return False
    results = output.get("verification_results")
    if results is not None and results[index] is not None:
        result = results[index]
        if result.score is None:
            return False
        if result.passed is not None:
            return not result.passed
    return outcome <= 0


def _charge_closure_violations(
    group: Sequence[int],
    violations: Sequence[Sequence[StructuralViolation]],
    loss_masks: Sequence[Sequence[int]],
    loop_advantages: list[list[float]],
    compiler_advantages: list[list[float]],
    config: ClosureCompilerConfig,
) -> None:
    located = [(index, error) for index in group for error in violations[index]]
    total = sum(config.weight(error) for _, error in located)
    scale = min(1.0, config.max_penalty / total) if total else 0.0
    for index, error in located:
        position = error.token_index
        if (
            position is None
            or not 0 <= position < len(loss_masks[index])
            or not loss_masks[index][position]
        ):
            raise ValueError(
                "closure compiler violation must point to a sampled, unmasked token"
            )
        penalty = config.weight(error) * scale
        loop_advantages[index][position] -= penalty
        compiler_advantages[index][position] -= penalty
