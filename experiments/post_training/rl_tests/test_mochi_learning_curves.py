# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from experiments.post_training.mochi_levanter.learning_curves import Curve, paired_gain, panel_scores, read_curve
from experiments.post_training.mochi_levanter.qualification import Backend, matched_preset
from experiments.post_training.mochi_rl import MOCHI


def test_native_records_compare_fixed_panel_separately_from_training_reward(recorded_runs):
    arms = []
    for backend, score in [(Backend.MEGATRON, 0.5), (Backend.LEVANTER, 0.6)]:
        preset = matched_preset(backend, 2)
        root = recorded_runs(
            preset.name,
            f"qualification-{backend}",
            table=replace(MOCHI, presets=(preset,)),
            attempt_id=f"attempt-{backend}",
            initial_score=0.4,
            score=score,
            metrics={
                "policy/policy_update_steps": 1,
                "async/performance/consumed_loss_tokens": 80,
                "async/performance/consumed_response_tokens": 120,
                "consumed/sequences": 8,
                "timing/step": 15,
                "reward/avg_raw_reward": 0.75,
                "policy/policy_entropy": 0.7,
            },
        )
        arms.append(read_curve(str(root), backend))
    _, point = paired_gain(*arms)
    assert point["difference_in_gain"] == pytest.approx(0.1)
    assert point["family_mean"]["difference_in_gain"] == pytest.approx(0.1)
    assert arms[1].training[-1]["reward"] == 0.75
    assert arms[1].training[-1]["loss_tokens"] == 160
    assert arms[1].training[-1]["response_tokens"] == 240


def test_compare_changes_even_when_the_initial_scores_differ():
    protocol = {"seed": 3, "tasks": 3, "families": {"a": "small", "b": "large", "c": "large"}}
    megatron = Curve("m", protocol, {0: {"a": 0, "b": 0, "c": 0}, 2: {"c": 1, "b": 0, "a": 0}}, [], None)
    levanter = Curve("l", protocol, {0: {"c": 0, "b": 1, "a": 0}, 2: {"b": 1, "a": 0, "c": 1}}, [], None)
    _, point = paired_gain(megatron, levanter)
    assert point["megatron"] == pytest.approx(1 / 3)
    assert point["levanter"] == pytest.approx(2 / 3)
    assert point["adequate_coverage"]
    assert point["difference_in_gain"] == 0
    assert tuple(point["task_interval_95"]) == (0, 0)
    with pytest.raises(ValueError, match="trainer"):
        paired_gain(megatron, replace(levanter, protocol={**protocol, "trainer": {"batch_policy": "rolling"}}))


def test_unscored_answer_removes_the_same_task_from_all_four_means():
    protocol = {"seed": 3, "tasks": 3, "families": {"a": "small", "b": "large", "c": "large"}}
    rows = [
        dict(task_id=task, step=step, score=score, scored=score is not None)
        for step, values in ((0, (0, 1, 1)), (2, (1, 1, None)))
        for task, score in zip("abc", values, strict=True)
    ]
    scores = panel_scores(rows, tuple("abc"), {0, 2})
    megatron = Curve("m", protocol, {0: {"a": 0, "b": 1, "c": 0}, 2: {"a": 0, "b": 1, "c": 1}}, [], None)
    _, point = paired_gain(megatron, Curve("l", protocol, scores, [], None))
    assert point["matched"] == 2
    assert not point["adequate_coverage"]
    assert point["difference_in_gain"] == 0.5
    assert point["full_panel_gain_bounds"] == pytest.approx((-1 / 3, 0))
    assert point["family_mean"]["full_panel_gain_bounds"] == pytest.approx((0, 0.25))
    with pytest.raises(ValueError, match="duplicate"):
        panel_scores([*rows, dict(rows[-1], score=0, scored=True)], tuple("abc"), {0, 2})


def test_equal_family_gain_preserves_small_families_when_resampling():
    protocol = {"seed": 3, "tasks": 4, "families": {"a": "tools", "b": "math", "c": "math", "d": "math"}}
    initial = dict.fromkeys("abcd", 0.0)
    megatron = Curve("m", protocol, {0: initial, 2: dict(initial, b=1, c=1, d=1)}, [], None)
    levanter = Curve("l", protocol, {0: initial, 2: dict(initial, a=1)}, [], None)
    _, point = paired_gain(megatron, levanter)
    assert point["difference_in_gain"] == -0.5
    family = point["family_mean"]
    assert family["megatron_gain"] == family["levanter_gain"] == 0.5
    assert family["task_interval_95"] == [0, 0]
    assert family["by_family"]["tools"]["difference_in_gain"] == 1
    assert family["by_family"]["math"]["difference_in_gain"] == -1
    with pytest.raises(ValueError, match="held-out family tools"):
        paired_gain(megatron, replace(levanter, scores={0: initial, 2: dict.fromkeys("bcd", 1.0)}))
    with pytest.raises(ValueError, match="families"):
        paired_gain(megatron, replace(levanter, protocol={**protocol, "families": dict.fromkeys("abcd", "math")}))
