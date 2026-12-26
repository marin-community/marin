# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
from marin.rollouts.replica_scaling import (
    ReplicaSignal,
    ScaleDecision,
    ScalePolicy,
    ScaleStreak,
    advance_streak,
    decide_scale,
)

POLICY = ScalePolicy(min_replicas=1, max_replicas=3, action_cooldown_seconds=600)


def signal(**overrides) -> ReplicaSignal:
    base = ReplicaSignal(
        teacher="deepseek",
        alias="/serve/teacher-deepseek",
        replicas=2,
        running=4,
        waiting=0,
        kv_cache_usage=0.3,
        queue_time_share=0.05,
        generated_tokens=1000,
    )
    return replace(base, **overrides)


def decide(current, *, unclaimed=10, streak=ScaleStreak(), since=10_000):
    return decide_scale(current, unclaimed=unclaimed, streak=streak, policy=POLICY, since_last_action_seconds=since)


def test_a_queueing_teacher_with_too_little_queued_work_does_not_grow() -> None:
    decision, _ = decide(signal(replicas=5, waiting=4), unclaimed=5, streak=ScaleStreak(queueing_passes=2))

    assert decision is ScaleDecision.HOLD


def test_queueing_for_two_passes_with_unclaimed_work_scales_up() -> None:
    decision, _ = decide(signal(waiting=5), streak=ScaleStreak(queueing_passes=2))

    assert decision is ScaleDecision.SCALE_UP


def test_queue_time_share_alone_can_trigger_a_scale_up() -> None:
    decision, _ = decide(signal(queue_time_share=0.35), streak=ScaleStreak(queueing_passes=2))

    assert decision is ScaleDecision.SCALE_UP


def test_a_drained_and_fully_idle_alias_with_no_unclaimed_work_retires_a_replica() -> None:
    decision, _ = decide(
        signal(running=0, waiting=0, generated_tokens=0),
        unclaimed=0,
        streak=ScaleStreak(idle_passes=3),
    )

    assert decision is ScaleDecision.SCALE_DOWN


@pytest.mark.parametrize(
    "current, unclaimed, streak, since",
    [
        pytest.param(signal(waiting=9), 10, ScaleStreak(queueing_passes=1), 10_000, id="one-queueing-pass"),
        pytest.param(signal(waiting=9), 0, ScaleStreak(queueing_passes=5), 10_000, id="no-unclaimed-work"),
        pytest.param(signal(replicas=3, waiting=9), 10, ScaleStreak(queueing_passes=9), 10_000, id="at-ceiling"),
        pytest.param(
            signal(running=0, waiting=0, generated_tokens=17),
            0,
            ScaleStreak(idle_passes=5),
            10_000,
            id="still-generating",
        ),
        pytest.param(
            signal(replicas=1, running=0, waiting=0, generated_tokens=0),
            0,
            ScaleStreak(idle_passes=9),
            10_000,
            id="at-floor",
        ),
        pytest.param(signal(waiting=9), 10, ScaleStreak(queueing_passes=9, idle_passes=9), 10, id="cooldown"),
        pytest.param(signal(waiting=9), None, ScaleStreak(queueing_passes=9), 10_000, id="no-shared-queue"),
    ],
)
def test_unmet_conditions_hold(current, unclaimed, streak, since) -> None:
    decision, _ = decide(current, unclaimed=unclaimed, streak=streak, since=since)

    assert decision is ScaleDecision.HOLD


def test_the_streak_advances_and_resets_on_the_same_rule_as_the_decision() -> None:
    queueing = signal(waiting=9)
    assert advance_streak(ScaleStreak(queueing_passes=1), queueing, unclaimed=3, policy=POLICY).queueing_passes == 2
    assert (
        advance_streak(ScaleStreak(queueing_passes=1), signal(waiting=1), unclaimed=3, policy=POLICY).queueing_passes
        == 0
    )

    idle_signal = signal(running=0, waiting=0, generated_tokens=0)
    assert advance_streak(ScaleStreak(idle_passes=1), idle_signal, unclaimed=0, policy=POLICY).idle_passes == 2
    assert advance_streak(ScaleStreak(idle_passes=1), idle_signal, unclaimed=4, policy=POLICY).idle_passes == 0
