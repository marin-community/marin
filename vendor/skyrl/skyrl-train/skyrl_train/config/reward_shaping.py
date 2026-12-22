"""Configuration for trajectory reward shaping."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
import math
from typing import Any

from skyrl_train.config.reasoning_span_penalty import ReasoningSpanPenaltyConfig
from skyrl_train.config.closure_compiler import ClosureCompilerConfig


SHAPING_SCHEMA_VERSION = 3
DEFAULT_ACCEPTED_STOP_REASONS = ("complete", "end_turn", "eos", "stop")


@dataclass(frozen=True)
class LoopFamilyConfig:
    """Loop-detector family settings; defaults mirror the ``loop.family`` section of ``ppo_base_config.yaml``."""

    periodic_max_period_tokens: int = 512
    """Longest period the family's non-anchored periodic-run rule considers."""
    periodic_tail_tokens: int = 4096
    """Token window the family's non-anchored periodic-run rule scans."""
    periodic_minimum_occurrences: int = 4
    """Repeats the family's non-anchored periodic-run rule requires."""
    ngram: int = 8
    ngram_ratio_threshold: float = 0.5
    ngram_min_tokens: int = 64
    near_dup_jaccard: float = 0.8
    near_dup_window: int = 8
    near_dup_chain: int = 3


@dataclass(frozen=True)
class LoopCreditConfig:
    """Loop-detection settings; defaults mirror the ``loop`` section of ``ppo_base_config.yaml``."""

    max_period_tokens: int = 64
    tail_tokens: int = 256
    minimum_occurrences: int = 4
    advantage_penalty_per_token: float = 0.0
    max_advantage_penalty: float = 0.2
    penalty: float = 0.0
    """Trajectory-level charge when the loop-detector family fires on a failed final row."""
    family: LoopFamilyConfig = LoopFamilyConfig()


@dataclass(frozen=True)
class NonTerminationPenaltyConfig:
    penalty: float = 0.0
    accepted_stop_reasons: tuple[str, ...] = DEFAULT_ACCEPTED_STOP_REASONS


@dataclass(frozen=True)
class PassthroughPenaltyConfig:
    penalty: float = 0.0


@dataclass(frozen=True)
class SuccessfulLengthPenaltyConfig:
    free_tokens: int = 0
    penalty_per_token: float = 0.0
    max_penalty: float = 0.2


@dataclass(frozen=True)
class LengthPenaltyConfig:
    """Linear price per generated token, and a reward ramp for passing trajectories over a token budget."""

    penalty_per_token: float = 0.0
    """Reward subtracted per generated token from every scored trajectory, whether it passed or failed."""

    penalty_per_token_by_family: Mapping[str, float] = field(default_factory=dict)
    """Task families whose price replaces ``penalty_per_token``."""

    budget_tokens: int | None = None
    """Tokens a passing trajectory may spend before its reward ramps down; None disables the ramp."""

    budget_tokens_by_family: Mapping[str, int] = field(default_factory=dict)
    """Task families whose budget replaces ``budget_tokens``."""

    limit_tokens: int = 0
    """Trajectory length at which the ramp reaches zero reward."""

    @property
    def uses_families(self) -> bool:
        return bool(self.penalty_per_token_by_family or self.budget_tokens_by_family)

    def charge(self, tokens: int, *, reward: float, passed: bool, family: str | None) -> float:
        """Return the non-positive reward adjustment for one trajectory."""
        if self.uses_families and family is None:
            raise ValueError("length_penalty family overrides require a task family on every trajectory")
        price = self.penalty_per_token_by_family.get(family, self.penalty_per_token)
        budget = self.budget_tokens_by_family.get(family, self.budget_tokens)
        adjustment = -price * tokens
        if passed and budget is not None and tokens > budget:
            adjustment -= max(0.0, reward) * min(1.0, (tokens - budget) / (self.limit_tokens - budget))
        return adjustment


@dataclass(frozen=True)
class OverlongPenaltyConfig:
    """DAPO soft-overlong parameters, named to match the paper's formula."""

    l_max: int = 0
    """Maximum generated trajectory length."""

    l_cache: int = 0
    """Penalty-window width below ``l_max``; zero disables the component."""

    penalty_scale: float = 1.0
    """Maximum penalty magnitude, scaled to the optimization reward range."""


@dataclass(frozen=True)
class TrajectoryRewardShapingConfig:
    schema_version: int = SHAPING_SCHEMA_VERSION
    enabled: bool = False
    loop: LoopCreditConfig = LoopCreditConfig()
    passthrough: PassthroughPenaltyConfig = PassthroughPenaltyConfig()
    non_termination: NonTerminationPenaltyConfig = NonTerminationPenaltyConfig()
    overlong: OverlongPenaltyConfig = OverlongPenaltyConfig()
    successful_length: SuccessfulLengthPenaltyConfig = SuccessfulLengthPenaltyConfig()
    length_penalty: LengthPenaltyConfig = LengthPenaltyConfig()
    reasoning_span: ReasoningSpanPenaltyConfig = ReasoningSpanPenaltyConfig()
    closure_compiler: ClosureCompilerConfig = ClosureCompilerConfig()


def _section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = config.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"generator.trajectory_reward_shaping.{name} must be a mapping")
    return value


def _parse_length_penalty(section: Mapping[str, Any]) -> LengthPenaltyConfig:
    unknown = set(section).difference(entry.name for entry in fields(LengthPenaltyConfig))
    if unknown:
        raise ValueError(f"unknown length_penalty settings: {', '.join(sorted(unknown))}")
    budget = section.get("budget_tokens")
    return LengthPenaltyConfig(
        penalty_per_token=float(section.get("penalty_per_token", 0.0)),
        penalty_per_token_by_family={
            str(family): float(price) for family, price in (section.get("penalty_per_token_by_family") or {}).items()
        },
        budget_tokens=None if budget is None else int(budget),
        budget_tokens_by_family={
            str(family): int(tokens) for family, tokens in (section.get("budget_tokens_by_family") or {}).items()
        },
        limit_tokens=int(section.get("limit_tokens") or 0),
    )


def _validate_length_penalty(config: LengthPenaltyConfig) -> None:
    prices = {"penalty_per_token": config.penalty_per_token} | {
        f"penalty_per_token_by_family.{family}": price for family, price in config.penalty_per_token_by_family.items()
    }
    for name, price in prices.items():
        if not math.isfinite(price) or price < 0:
            raise ValueError(f"length_penalty.{name} must be non-negative and finite")
    budgets = {} if config.budget_tokens is None else {"budget_tokens": config.budget_tokens}
    budgets |= {f"budget_tokens_by_family.{family}": tokens for family, tokens in config.budget_tokens_by_family.items()}
    for name, tokens in budgets.items():
        if not 0 <= tokens < config.limit_tokens:
            raise ValueError(
                f"length_penalty.{name} must be within [0, length_penalty.limit_tokens={config.limit_tokens})"
            )


def parse_trajectory_reward_shaping_config(config: Mapping[str, Any] | None) -> TrajectoryRewardShapingConfig:
    """Parse and validate the runner-independent reward-shaping configuration."""
    if config is None:
        return TrajectoryRewardShapingConfig()
    if not isinstance(config, Mapping):
        raise ValueError("generator.trajectory_reward_shaping must be a mapping")

    loop = _section(config, "loop")
    allowed_loop_keys = {entry.name for entry in fields(LoopCreditConfig)}
    unknown_loop_keys = set(loop).difference(allowed_loop_keys)
    if unknown_loop_keys:
        raise ValueError(f"unknown loop settings: {', '.join(sorted(unknown_loop_keys))}")
    family = _section(loop, "family")
    allowed_family_keys = {entry.name for entry in fields(LoopFamilyConfig)}
    unknown_family_keys = set(family).difference(allowed_family_keys)
    if unknown_family_keys:
        raise ValueError(f"unknown loop.family settings: {', '.join(sorted(unknown_family_keys))}")
    non_termination = _section(config, "non_termination")
    passthrough = _section(config, "passthrough")
    overlong = _section(config, "overlong")
    successful_length = _section(config, "successful_length")
    defaults = TrajectoryRewardShapingConfig()
    raw_stop_reasons = non_termination.get("accepted_stop_reasons", defaults.non_termination.accepted_stop_reasons)
    if not isinstance(raw_stop_reasons, Sequence) or isinstance(raw_stop_reasons, (str, bytes)):
        raise ValueError("non_termination.accepted_stop_reasons must be a sequence of strings")
    accepted_stop_reasons = tuple(str(reason).strip().lower() for reason in raw_stop_reasons)
    parsed = TrajectoryRewardShapingConfig(
        schema_version=int(config.get("schema_version", defaults.schema_version)),
        enabled=bool(config.get("enabled", defaults.enabled)),
        loop=LoopCreditConfig(
            max_period_tokens=int(loop.get("max_period_tokens", defaults.loop.max_period_tokens)),
            tail_tokens=int(loop.get("tail_tokens", defaults.loop.tail_tokens)),
            minimum_occurrences=int(loop.get("minimum_occurrences", defaults.loop.minimum_occurrences)),
            advantage_penalty_per_token=float(
                loop.get("advantage_penalty_per_token", defaults.loop.advantage_penalty_per_token)
            ),
            max_advantage_penalty=float(loop.get("max_advantage_penalty", defaults.loop.max_advantage_penalty)),
            penalty=float(loop.get("penalty", defaults.loop.penalty)),
            family=LoopFamilyConfig(
                periodic_max_period_tokens=int(
                    family.get("periodic_max_period_tokens", defaults.loop.family.periodic_max_period_tokens)
                ),
                periodic_tail_tokens=int(
                    family.get("periodic_tail_tokens", defaults.loop.family.periodic_tail_tokens)
                ),
                periodic_minimum_occurrences=int(
                    family.get("periodic_minimum_occurrences", defaults.loop.family.periodic_minimum_occurrences)
                ),
                ngram=int(family.get("ngram", defaults.loop.family.ngram)),
                ngram_ratio_threshold=float(
                    family.get("ngram_ratio_threshold", defaults.loop.family.ngram_ratio_threshold)
                ),
                ngram_min_tokens=int(family.get("ngram_min_tokens", defaults.loop.family.ngram_min_tokens)),
                near_dup_jaccard=float(family.get("near_dup_jaccard", defaults.loop.family.near_dup_jaccard)),
                near_dup_window=int(family.get("near_dup_window", defaults.loop.family.near_dup_window)),
                near_dup_chain=int(family.get("near_dup_chain", defaults.loop.family.near_dup_chain)),
            ),
        ),
        passthrough=PassthroughPenaltyConfig(
            penalty=float(passthrough.get("penalty", defaults.passthrough.penalty)),
        ),
        non_termination=NonTerminationPenaltyConfig(
            penalty=float(non_termination.get("penalty", defaults.non_termination.penalty)),
            accepted_stop_reasons=accepted_stop_reasons,
        ),
        overlong=OverlongPenaltyConfig(
            l_max=int(overlong.get("l_max", defaults.overlong.l_max)),
            l_cache=int(overlong.get("l_cache", defaults.overlong.l_cache)),
            penalty_scale=float(overlong.get("penalty_scale", defaults.overlong.penalty_scale)),
        ),
        successful_length=SuccessfulLengthPenaltyConfig(
            free_tokens=int(successful_length.get("free_tokens", defaults.successful_length.free_tokens)),
            penalty_per_token=float(
                successful_length.get("penalty_per_token", defaults.successful_length.penalty_per_token)
            ),
            max_penalty=float(successful_length.get("max_penalty", defaults.successful_length.max_penalty)),
        ),
        length_penalty=_parse_length_penalty(_section(config, "length_penalty")),
        reasoning_span=ReasoningSpanPenaltyConfig.from_section(_section(config, "reasoning_span")),
        closure_compiler=ClosureCompilerConfig.from_section(_section(config, "closure_compiler")),
    )
    _validate_config(parsed)
    return parsed


def _validate_config(config: TrajectoryRewardShapingConfig) -> None:
    if config.schema_version != SHAPING_SCHEMA_VERSION:
        raise ValueError(
            f"trajectory reward shaping schema_version must be {SHAPING_SCHEMA_VERSION}, got {config.schema_version}"
        )
    if config.loop.max_period_tokens < 1:
        raise ValueError("loop.max_period_tokens must be at least 1")
    if config.loop.tail_tokens < config.loop.max_period_tokens * config.loop.minimum_occurrences:
        raise ValueError("loop.tail_tokens must cover max_period_tokens * minimum_occurrences")
    if config.loop.minimum_occurrences < 2:
        raise ValueError("loop.minimum_occurrences must be at least 2")
    _validate_length_penalty(config.length_penalty)
    if config.successful_length.free_tokens < 0:
        raise ValueError("successful_length.free_tokens must be non-negative")
    if config.closure_compiler.charges_tokens and config.reasoning_span.charges_tokens:
        raise ValueError(
            "closure_compiler and reasoning_span marker charges both penalize an unclosed reasoning span; "
            "enable one of them"
        )
    if config.overlong.l_max < 0:
        raise ValueError("overlong.l_max must be non-negative")
    if config.overlong.l_cache < 0:
        raise ValueError("overlong.l_cache must be non-negative")
    if config.overlong.l_cache > config.overlong.l_max:
        raise ValueError("overlong.l_cache must not exceed overlong.l_max")
    if not math.isfinite(config.overlong.penalty_scale) or config.overlong.penalty_scale < 0:
        raise ValueError("overlong.penalty_scale must be non-negative and finite")

    magnitudes = {
        "loop.advantage_penalty_per_token": config.loop.advantage_penalty_per_token,
        "loop.max_advantage_penalty": config.loop.max_advantage_penalty,
        "loop.penalty": config.loop.penalty,
        "passthrough.penalty": config.passthrough.penalty,
        "non_termination.penalty": config.non_termination.penalty,
        "successful_length.penalty_per_token": config.successful_length.penalty_per_token,
        "successful_length.max_penalty": config.successful_length.max_penalty,
        "reasoning_span.penalty": config.reasoning_span.penalty,
    }
    for name, value in magnitudes.items():
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    if config.loop.family.ngram < 2:
        raise ValueError("loop.family.ngram must be at least 2")
    if config.loop.family.ngram_min_tokens < 1:
        raise ValueError("loop.family.ngram_min_tokens must be at least 1")
    if config.loop.family.periodic_max_period_tokens < 1:
        raise ValueError("loop.family.periodic_max_period_tokens must be at least 1")
    if config.loop.family.periodic_tail_tokens < 1:
        raise ValueError("loop.family.periodic_tail_tokens must be at least 1")
    if config.loop.family.periodic_minimum_occurrences < 2:
        raise ValueError("loop.family.periodic_minimum_occurrences must be at least 2")
    if not 0 <= config.loop.family.ngram_ratio_threshold <= 1:
        raise ValueError("loop.family.ngram_ratio_threshold must be within [0, 1]")
    if not 0 <= config.loop.family.near_dup_jaccard <= 1:
        raise ValueError("loop.family.near_dup_jaccard must be within [0, 1]")
    if config.loop.family.near_dup_window < 2:
        raise ValueError("loop.family.near_dup_window must be at least 2")
    if not 2 <= config.loop.family.near_dup_chain <= config.loop.family.near_dup_window:
        raise ValueError("loop.family.near_dup_chain must be within [2, loop.family.near_dup_window]")
    if config.loop.advantage_penalty_per_token > 0 and config.loop.max_advantage_penalty == 0:
        raise ValueError(
            "loop.max_advantage_penalty must be positive when loop.advantage_penalty_per_token is positive"
        )
    if config.non_termination.penalty > 0 and not config.non_termination.accepted_stop_reasons:
        raise ValueError("non_termination.accepted_stop_reasons cannot be empty when its penalty is positive")
