# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from omegaconf import open_dict

from skyrl_train.batch_assembly import BatchPlan, assemble_slice
from skyrl_train.config.utils import get_default_config
from skyrl_train.group_admission import GroupAdvantageInvariant
from skyrl_train.rollouts.buffer import RowFacts
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.trajectory_runners.trajectory_processing import token_reward_rows
from skyrl_train.trajectory_runners.types import BatchFields


def step_wise_rloo_trainer() -> RayPPOTrainer:
    cfg = get_default_config()
    cfg.trainer.batch_builder = "driver"
    cfg.trainer.step_wise_training = True
    cfg.trainer.train_batch_size = 1
    cfg.trainer.policy_mini_batch_size = 1
    cfg.trainer.algorithm.advantage_estimator = "rloo"
    cfg.generator.n_samples_per_prompt = 2
    with open_dict(cfg):
        cfg.trainer.algorithm.resolved_group_advantage = GroupAdvantageInvariant.exact_physical(
            physical_group_size=2
        ).to_config()
    return RayPPOTrainer(
        cfg=cfg,
        tracker=None,
        tokenizer=None,
        train_dataset=range(1),
        inference_engine_client=None,
        trajectory_runner=SimpleNamespace(set_trajectory_sink=lambda sink: None),
        context=None,
        callbacks=[],
    )


@pytest.mark.parametrize(("first_step_len", "last_step_len"), [(6, 2), (2, 6)])
def test_step_wise_training_credits_every_response_token_of_every_step(first_step_len, last_step_len):
    # Two trajectories of one prompt with two steps each; only the first passes, so RLOO gives them +1 and -1.
    response_ids = [[7] * first_step_len, [8] * last_step_len] * 2
    batch = {
        "prompt_token_ids": [[1], [1, 2, 3]] * 2,
        "response_ids": response_ids,
        "loss_masks": [[1] * len(row) for row in response_ids],
        "rewards": token_reward_rows([0.0, 1.0, 0.0, 0.0], response_ids),
        "is_last_step": [False, True, False, True],
        "stop_reasons": ["stop"] * 4,
    }
    plan = BatchPlan(
        global_step=0,
        uids=("g",) * 4,
        facts=(RowFacts.from_batch(batch),),
        fields=BatchFields.from_batch(batch),
        rollout_staleness=None,
        num_experts=None,
    )
    trainer = step_wise_rloo_trainer()
    data = assemble_slice(plan, range(4), batch, pad_token_id=0, algorithm=trainer.cfg.trainer.algorithm)
    data.metadata = {"uids": list(plan.uids), "avg_response_length": 0.0}
    response_mask = data["response_mask"].clone()

    advantages = trainer.compute_advantages(data)["advantages"]

    torch.testing.assert_close(advantages, torch.tensor([[1.0], [1.0], [-1.0], [-1.0]]) * response_mask)
