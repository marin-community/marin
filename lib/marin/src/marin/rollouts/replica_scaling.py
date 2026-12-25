# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decide whether a teacher needs one more or one fewer serving replica.

The inputs are the signals the replica autoscaler already reads: the teacher's vLLM queue depth and
latency from telemetry, the number of registrations behind its alias, and the unclaimed shard count from
its shared queue. The policy keeps three safety rules in one place so the controller job only has to read
and act:

- scale up only while the queue still has unclaimed shards, and only after the queueing signal holds for
  two consecutive passes,
- scale down only when the queue has no unclaimed shard and the alias has been completely idle (no
  requests running or waiting, no tokens generated) for three consecutive passes,
- never step outside the teacher's replica bounds, and do nothing until the cooldown since the last action
  has passed.
"""

from dataclasses import dataclass
from enum import StrEnum


class ScaleDecision(StrEnum):
    """One autoscaler verdict for one teacher."""

    SCALE_UP = "scale_up"
    SCALE_DOWN = "scale_down"
    HOLD = "hold"


@dataclass(frozen=True)
class ReplicaSignal:
    """One teacher's current serving and queue state."""

    teacher: str
    alias: str
    replicas: int
    running: float
    waiting: float
    kv_cache_usage: float
    queue_time_share: float
    generated_tokens: float


@dataclass(frozen=True)
class ScalePolicy:
    """Bounds and thresholds for one teacher."""

    min_replicas: int = 1
    max_replicas: int = 4
    waiting_trigger: float = 2.0
    queue_share_trigger: float = 0.2
    scale_up_passes: int = 2
    idle_passes: int = 3
    action_cooldown_seconds: float = 900.0


@dataclass(frozen=True)
class ScaleStreak:
    """How many consecutive passes each signal has held."""

    queueing_passes: int = 0
    idle_passes: int = 0


def advance_streak(
    streak: ScaleStreak, signal: ReplicaSignal, *, unclaimed: int | None, policy: ScalePolicy
) -> ScaleStreak:
    """Advance the streak counters for one observation, so a decision and its streak use one rule."""
    return ScaleStreak(
        queueing_passes=streak.queueing_passes + 1 if queued(signal, policy) else 0,
        idle_passes=streak.idle_passes + 1 if unclaimed == 0 and idle(signal) else 0,
    )


def queued(signal: ReplicaSignal, policy: ScalePolicy) -> bool:
    """Whether the alias is queueing enough to justify another replica."""
    return signal.waiting > policy.waiting_trigger or signal.queue_time_share > policy.queue_share_trigger


def idle(signal: ReplicaSignal) -> bool:
    """Whether the alias served nothing at all in the window."""
    return signal.running == 0 and signal.waiting == 0 and signal.generated_tokens == 0


def decide_scale(
    signal: ReplicaSignal,
    *,
    unclaimed: int | None,
    streak: ScaleStreak,
    policy: ScalePolicy,
    since_last_action_seconds: float,
) -> tuple[ScaleDecision, str]:
    """Return the action and a human-readable reason for the action log.

    ``unclaimed`` is the teacher queue's unclaimed shard count; ``None`` means the teacher has no shared
    queue yet, and the autoscaler must not act on a work signal it cannot read.
    """
    if unclaimed is None:
        return ScaleDecision.HOLD, "no shared queue, so remaining work is unknown"
    if since_last_action_seconds < policy.action_cooldown_seconds:
        return ScaleDecision.HOLD, f"cooldown: {since_last_action_seconds:.0f}s since the last action"

    if unclaimed > 0 and queued(signal, policy) and streak.queueing_passes >= policy.scale_up_passes:
        if signal.replicas >= policy.max_replicas:
            return ScaleDecision.HOLD, f"queueing but already at {signal.replicas} replicas"
        return (
            ScaleDecision.SCALE_UP,
            f"queueing for {streak.queueing_passes} passes (waiting={signal.waiting:.0f}, "
            f"queue_share={signal.queue_time_share:.0%}) with {unclaimed} unclaimed shards",
        )

    if unclaimed == 0 and idle(signal) and streak.idle_passes >= policy.idle_passes:
        if signal.replicas <= policy.min_replicas:
            return ScaleDecision.HOLD, f"idle but already at the {signal.replicas}-replica floor"
        return (
            ScaleDecision.SCALE_DOWN,
            f"no unclaimed shards and {streak.idle_passes} idle passes",
        )

    if unclaimed == 0 and idle(signal):
        return ScaleDecision.HOLD, f"idle ({streak.idle_passes}/{policy.idle_passes} passes), keeping replicas"
    if queued(signal, policy):
        return ScaleDecision.HOLD, f"queueing ({streak.queueing_passes}/{policy.scale_up_passes} passes), waiting"
    return ScaleDecision.HOLD, (
        f"no action (unclaimed={unclaimed}, running={signal.running:.0f}, waiting={signal.waiting:.0f})"
    )
