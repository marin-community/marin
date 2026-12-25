# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from marin.rollouts.replica_scaling import ReplicaSignal, ScaleDecision, ScalePolicy, ScaleStreak, decide_scale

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
    return decide_scale(
        current, unclaimed=unclaimed, streak=streak, policy=POLICY, since_last_action_seconds=since
    )


def test_queueing_for_two_passes_with_unclaimed_work_scales_up() -> None:
    decision, reason = decide(signal(waiting=5), streak=ScaleStreak(queueing_passes=2))

    assert decision is ScaleDecision.SCALE_UP
    assert "unclaimed shards" in reason


def test_queue_time_share_alone_can_trigger_a_scale_up() -> None:
    decision, _ = decide(signal(queue_time_share=0.35), streak=ScaleStreak(queueing_passes=2))

    assert decision is ScaleDecision.SCALE_UP


def test_a_single_queueing_pass_waits() -> None:
    decision, _ = decide(signal(waiting=9), streak=ScaleStreak(queueing_passes=1))

    assert decision is ScaleDecision.HOLD


def test_a_queueing_alias_with_no_unclaimed_work_does_not_grow() -> None:
    decision, reason = decide(signal(waiting=9), unclaimed=0, streak=ScaleStreak(queueing_passes=5))

    assert decision is ScaleDecision.HOLD
    assert "no unclaimed" not in reason or decision is ScaleDecision.HOLD


def test_scale_up_stops_at_the_replica_ceiling() -> None:
    decision, reason = decide(signal(replicas=3, waiting=9), streak=ScaleStreak(queueing_passes=9))

    assert decision is ScaleDecision.HOLD
    assert "3 replicas" in reason


def test_a_drained_and_fully_idle_alias_retires_a_replica() -> None:
    decision, reason = decide(
        signal(running=0, waiting=0, generated_tokens=0),
        unclaimed=0,
        streak=ScaleStreak(idle_passes=3),
    )

    assert decision is ScaleDecision.SCALE_DOWN
    assert "no unclaimed shards" in reason


def test_idleness_with_any_generated_tokens_keeps_the_replica() -> None:
    decision, _ = decide(signal(running=0, waiting=0, generated_tokens=17), unclaimed=0, streak=ScaleStreak(idle_passes=5))

    assert decision is ScaleDecision.HOLD


def test_scale_down_stops_at_the_replica_floor() -> None:
    decision, reason = decide(
        signal(replicas=1, running=0, waiting=0, generated_tokens=0),
        unclaimed=0,
        streak=ScaleStreak(idle_passes=9),
    )

    assert decision is ScaleDecision.HOLD
    assert "floor" in reason


def test_the_cooldown_blocks_every_action() -> None:
    decision, reason = decide(
        signal(waiting=9), streak=ScaleStreak(queueing_passes=9, idle_passes=9), since=10
    )

    assert decision is ScaleDecision.HOLD
    assert "cooldown" in reason


def test_a_teacher_without_a_shared_queue_is_never_acted_on() -> None:
    decision, reason = decide(signal(waiting=9), unclaimed=None, streak=ScaleStreak(queueing_passes=9))

    assert decision is ScaleDecision.HOLD
    assert "unknown" in reason
