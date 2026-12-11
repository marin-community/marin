# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cover the RLOO advantage clamp for equally graded failures."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import open_dict

from skyrl_train.batch_assembly import BatchPlan, assemble_slice, install_plan_advantages
from skyrl_train.config.utils import get_default_config
from skyrl_train.group_admission import GroupAdvantageInvariant
from skyrl_train.metric_reduction import LocalReduction
from skyrl_train.rollouts.buffer import RowFacts
from skyrl_train.trajectory_runners.types import BatchFields
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.training_batch import TrainingInputBatch
from skyrl_train.utils.advantage_estimators import batch_advantages, compute_rloo_n_outcome_advantage

INVARIANT = GroupAdvantageInvariant.minimum_baseline_eligible(physical_group_size=8, minimum_group_size=2)


def run(shaped, unshaped, *, clamp, filter_zero_reward_groups=True):
    shaped = torch.asarray(shaped, dtype=torch.float32)
    rewards = shaped.clone()[:, None]
    mask = torch.ones((len(shaped), 1), dtype=torch.float32)
    index = np.asarray(["g"] * len(shaped))
    config = {"rloo_n_filter_zero_reward_groups": filter_zero_reward_groups}
    kwargs = {"unshaped_outcomes": list(unshaped)} if clamp else {}
    advantages, _ = compute_rloo_n_outcome_advantage(
        token_level_rewards=rewards,
        response_mask=mask,
        index=index,
        group_advantage_invariant=INVARIANT,
        config=config,
        **kwargs,
    )
    return advantages.sum(-1).tolist()


ALL_FAIL_SHAPED = [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_clamp_gives_clean_fails_zero_and_loops_negative():
    advantages = run(ALL_FAIL_SHAPED, [0.0] * 8, clamp=True)
    assert advantages[0] < 0 and advantages[1] < 0, "looping rows must keep negative advantage"
    assert advantages[2:] == [0.0] * 6, "clean wrong answers must get exactly zero advantage"


def test_unclamped_all_fail_group_reinforces_clean_fails():
    advantages = run(ALL_FAIL_SHAPED, [0.0] * 8, clamp=False)
    assert any(value > 0 for value in advantages[2:])


@pytest.mark.parametrize(
    ("shaped", "unshaped"),
    [
        # Mixed outcomes: the clamp only touches all-fail groups.
        ([-1.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.25, 0.0], [0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.25, 0.0]),
        # All-fail with naturally varied shaped rewards: nothing to clamp.
        ([0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ],
    ids=["mixed-outcomes", "naturally-varied-all-fail"],
)
def test_clamp_leaves_groups_with_natural_variance_untouched(shaped, unshaped):
    without = run(shaped, unshaped, clamp=False)
    with_clamp = run(shaped, unshaped, clamp=True)
    assert without == with_clamp


def test_clamp_is_inert_when_the_group_stays_filtered():
    shaped = [0.0] * 8
    advantages = run(shaped, [0.0] * 8, clamp=True)
    assert advantages == [0.0] * 8


def test_clamp_requires_one_outcome_per_row():
    shaped = torch.asarray(ALL_FAIL_SHAPED, dtype=torch.float32)[:, None]
    with pytest.raises(ValueError, match="unshaped_outcomes"):
        compute_rloo_n_outcome_advantage(
            token_level_rewards=shaped,
            response_mask=torch.ones((8, 1)),
            index=np.asarray(["g"] * 8),
            group_advantage_invariant=INVARIANT,
            config={"rloo_n_filter_zero_reward_groups": True},
            unshaped_outcomes=[0.0] * 7,
        )


def test_clamp_does_not_touch_excluded_rows():
    shaped = torch.asarray(ALL_FAIL_SHAPED, dtype=torch.float32)
    index = np.asarray(["g"] * 8)
    excludes = np.asarray([False, True, False, False, False, False, False, False])
    advantages, _ = compute_rloo_n_outcome_advantage(
        token_level_rewards=shaped.clone()[:, None],
        response_mask=torch.ones((8, 1)),
        index=index,
        exclude_from_baseline=excludes,
        group_advantage_invariant=GroupAdvantageInvariant.minimum_baseline_eligible(
            physical_group_size=8, minimum_group_size=2
        ),
        config={"rloo_n_filter_zero_reward_groups": True},
        unshaped_outcomes=[0.0] * 8,
    )
    values = advantages.sum(-1).tolist()
    assert values[1] == 0.0, "excluded rows keep zero advantage"


def test_batch_builders_clamp_advantages_using_unshaped_outcomes():
    batch = {
        "prompt_token_ids": [[1]] * 8,
        "response_ids": [[2, 3]] * 8,
        "loss_masks": [[1, 1]] * 8,
        "rewards": [list(row) for row in torch.asarray(ALL_FAIL_SHAPED)[:, None].tolist()],
        "is_last_step": [True] * 8,
        "stop_reasons": ["stop"] * 8,
        "unshaped_rewards": [0.0] * 8,
    }
    facts = RowFacts.from_batch(batch)
    plan = BatchPlan(
        global_step=0,
        uids=("g0",) * 8,
        facts=(facts,),
        fields=BatchFields.from_batch(batch),
        rollout_staleness=None,
        num_experts=None,
    )
    assembled = assemble_slice(plan, range(8), batch, pad_token_id=0, algorithm=_clamp_algorithm())
    assert assembled.metadata["unshaped_outcomes"] == [0.0] * 8

    def driver_call(clamp):
        algorithm = _clamp_algorithm()
        algorithm.rloo_clamp_all_fail_positive_advantage = clamp
        batch = TrainingInputBatch(
            {
                "rewards": assembled["rewards"],
                "response_mask": assembled["response_mask"],
            }
        )
        batch.metadata = {"uids": list(plan.uids), "unshaped_outcomes": [0.0] * 8}
        advantages, _ = batch_advantages(batch, algorithm, invariant=INVARIANT)
        return advantages.sum(-1).tolist()

    clamped = driver_call(True)
    assert clamped[0] < 0 and clamped[1] < 0, "looping rows must keep negative advantage"
    assert clamped[2:] == [0.0] * 6, "clean wrong answers must get exactly zero advantage"
    algorithm = _clamp_algorithm()
    algorithm.rloo_clamp_all_fail_positive_advantage = True
    install_plan_advantages(assembled, plan, range(8), algorithm, reduction=LocalReduction())
    assert assembled["advantages"].sum(-1).tolist() == clamped

    unclamped = driver_call(False)
    assert any(value > 0 for value in unclamped[2:]), "without the flag the driver path must not clamp"


def _clamp_algorithm():
    cfg = get_default_config()
    algorithm = cfg.trainer.algorithm
    algorithm.advantage_estimator = "rloo_n"
    algorithm.group_advantage_min_size = 2
    algorithm.rloo_n_filter_zero_reward_groups = True
    with open_dict(algorithm):
        algorithm.resolved_group_advantage = INVARIANT.to_config()
    return algorithm


def test_pad_batch_extends_unshaped_outcomes_with_the_rows():
    """DP padding must keep one outcome per row so the clamp's row contract holds."""
    cfg = get_default_config()
    cfg.trainer.batch_builder = "driver"
    cfg.trainer.train_batch_size = 4
    cfg.trainer.policy_mini_batch_size = 4
    cfg.generator.n_samples_per_prompt = 2
    with open_dict(cfg):
        cfg.trainer.algorithm.resolved_group_advantage = INVARIANT.to_config()
    trainer = RayPPOTrainer(
        cfg=cfg,
        tracker=None,
        tokenizer=None,
        train_dataset=range(4),
        inference_engine_client=None,
        trajectory_runner=SimpleNamespace(set_trajectory_sink=lambda sink: None),
        context=None,
        callbacks=[],
    )
    trainer.policy_model = SimpleNamespace(actor_infos=[SimpleNamespace(rank=SimpleNamespace(dp_size=2))])
    batch = TrainingInputBatch(
        {
            "rewards": torch.zeros((3, 2), dtype=torch.float32),
            "response_mask": torch.ones((3, 2), dtype=torch.float32),
        }
    )
    batch.metadata = {"uids": ["g0", "g0", "g1"], "unshaped_outcomes": [0.0, 0.0, 1.0]}
    padded = trainer.pad_batch(batch)
    assert padded.batch_size == 4
    assert padded.metadata["uids"] == ["g0", "g0", "g1", "pad0"]
    assert padded.metadata["unshaped_outcomes"] == [0.0, 0.0, 1.0, 1.0]
