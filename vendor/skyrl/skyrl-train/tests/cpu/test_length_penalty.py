# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the linear per-token reward price and the over-budget ramp."""

import pytest
from omegaconf import OmegaConf
from skyrl_train.config.rollout_validation import FAMILY_COLUMN
from skyrl_train.config.utils import get_default_config
from skyrl_train.dataset import tasks as dataset_tasks
from skyrl_train.dataset.tasks import TASK_SPEC_COLUMN
from skyrl_train.rollouts.finalization import finalize_trajectory_batch
from skyrl_train.trajectory_runners.trajectory_reward_shaping import shape_trajectory_rewards
from skyrl_train.trajectory_runners.types import TaskRequestBatch, TrajectoryID

from tests.cpu.task_specs import text_task


def trajectories(rewards, lengths, **fields):
    return {
        "prompt_token_ids": [[1]] * len(lengths),
        "response_ids": [list(range(10, 10 + length)) for length in lengths],
        "loss_masks": [[1] * length for length in lengths],
        "rewards": list(rewards),
        "stop_reasons": ["stop"] * len(lengths),
        "rollout_metrics": {},
        **fields,
    }


def shape(output, families=None, **length_penalty):
    shape_trajectory_rewards(output, {"enabled": True, "length_penalty": length_penalty}, families=families)
    return output["rewards"]


def test_price_charges_passing_and_failing_trajectories_and_keeps_raw_outcomes():
    output = trajectories([1.0, 0.0], [10, 20])
    assert shape(output, penalty_per_token=0.01) == pytest.approx([0.9, -0.2])
    assert output["unshaped_rewards"] == [1.0, 0.0]
    assert output["rollout_metrics"]["generate/reward_shaping/length_penalty_mean"] == pytest.approx(-0.15)


def test_price_counts_only_generated_tokens_across_a_step_wise_trajectory():
    output = trajectories([0.0, 1.0], [4, 6], is_last_step=[False, True])
    output["loss_masks"] = [[1, 1, 0, 0], [1, 1, 1, 0, 0, 0]]
    assert shape(output, penalty_per_token=0.1) == pytest.approx([0.0, 0.5])


def test_token_rewards_carry_the_charge_on_the_last_generated_token():
    output = trajectories([[0.0, 0.0, 1.0]], [3])
    output["loss_masks"] = [[1, 1, 0]]
    assert shape(output, penalty_per_token=0.1) == [pytest.approx([0.0, -0.2, 1.0])]


def test_trajectories_excluded_from_the_baseline_are_not_charged():
    output = trajectories([0.0, 0.0], [10, 10], exclude_from_baseline=[True, False])
    assert shape(output, penalty_per_token=0.01) == pytest.approx([0.0, -0.1])


def test_family_price_replaces_the_global_price():
    output = trajectories([1.0] * 3, [10] * 3)
    rewards = shape(
        output,
        families=["math", "code", "other"],
        penalty_per_token=0.01,
        penalty_per_token_by_family={"math": 0.02, "code": 0.0},
    )
    assert rewards == pytest.approx([0.8, 1.0, 0.9])


def test_family_prices_require_a_family_on_every_trajectory():
    with pytest.raises(ValueError, match="require a task family"):
        shape(trajectories([1.0], [10]), penalty_per_token_by_family={"math": 0.02})


def test_budget_ramps_passing_reward_to_zero_at_the_limit():
    output = trajectories([1.0, 1.0, 1.0, 1.0, 0.0], [10, 15, 20, 30, 20])
    # Failing trajectories keep their reward: only a passing one can lose credit to the ramp.
    assert shape(output, budget_tokens=10, limit_tokens=20) == pytest.approx([1.0, 0.5, 0.0, 0.0, 0.0])


def test_family_budget_replaces_the_global_budget():
    output = trajectories([1.0, 1.0], [15, 15])
    rewards = shape(
        output,
        families=["math", "code"],
        budget_tokens=10,
        budget_tokens_by_family={"code": 15},
        limit_tokens=20,
    )
    assert rewards == pytest.approx([0.5, 1.0])


def test_default_configuration_charges_nothing():
    config = OmegaConf.to_container(get_default_config().generator, resolve=True)["trajectory_reward_shaping"]
    output = trajectories([1.0, 0.0], [10, 20])
    shape_trajectory_rewards(output, {**config, "enabled": True})
    assert output["rewards"] == [1.0, 0.0]


def test_dataset_family_prices_rollouts_returned_in_another_order():
    """The family column reaches shaping through the request, and follows trajectory IDs rather than row order."""
    configs = OmegaConf.to_container(get_default_config().environment.task_sessions, resolve=True)
    prompts = [
        dataset_tasks._canonical_task_prompt(
            {TASK_SPEC_COLUMN: text_task().model_dump_json(), FAMILY_COLUMN: family}, 0, environment_configs=configs
        )
        for family in ("math", "code")
    ]
    rows = dataset_tasks.TaskDataset.collate_fn(
        None, [(prompt["prompt"], prompt["env_class"], prompt, str(uid)) for uid, prompt in enumerate(prompts)]
    )
    ids = [TrajectoryID("0", 0), TrajectoryID("1", 0)]
    request = TaskRequestBatch(rows=tuple(row["input"] for row in rows), trajectory_ids=tuple(ids))
    output = trajectories([1.0, 1.0], [10, 10], trajectory_ids=ids[::-1])
    config = {"enabled": True, "length_penalty": {"penalty_per_token_by_family": {"math": 0.05}}}
    finalize_trajectory_batch(request, output, {"trajectory_reward_shaping": config})
    assert output["rewards"] == pytest.approx([1.0, 0.5])
