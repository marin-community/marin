# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the contributions of each physical row to a Megatron optimizer step on CPU."""

from itertools import chain
from math import lcm
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from marinskyrl.runtime_options import R3Transport
from skyrl_train.config.driver_validation import policy_mini_batch_size_per_gpu, validate_batch_sizes
from skyrl_train.config.objective_spec import LossReduction
from skyrl_train.config.utils import get_default_config
from skyrl_train.dataset.routed_expert_batch import RoutedExpertRows
from skyrl_train.distributed.dispatch import DispatchSettings, MeshDispatch, MeshRank
from skyrl_train.objective.objective import megatron_loss_scale
from skyrl_train.objective.reduction import reduce_to_step, step_counts
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.training_batch import (
    STEP_WISE_MINI_BATCH_SIZE_KEY,
    TrainingBatchIterator,
    TrainingInputBatch,
    TrainingOutputBatch,
)


def replicas(size):
    # Capture the actual mesh payload at the Ray boundary.
    handle = SimpleNamespace(ppo_train=SimpleNamespace(remote=lambda batch: batch))
    ranks = [MeshRank(dp=i, sp=0, tp=0, pp=0, world_size=size, dp_size=size, pp_size=1) for i in range(size)]
    return [SimpleNamespace(rank=rank, handle=handle) for rank in ranks]


def scoring_model(size, scale):
    def run(dispatch, method, data=None):
        if method == "empty_cache":
            return []
        assert method == "forward" and len(data) % size == 0
        # Encode row IDs in each model's scores, including its temporary padding.
        assert torch.equal(data.routed_experts_tensor()[:, 0, 0, 0], data["sequences"][:, 0])
        scores = -scale * (data["sequences"] + 1).double().expand(-1, data.metadata["response_length"])
        return [TrainingOutputBatch(output=part) for part in scores.chunk(size)]

    return SimpleNamespace(actor_infos=replicas(size), async_run_ray_method=run)


def batch_config(prompts, samples, mini, dp, ref_dp, micro):
    cfg = get_default_config()
    cfg.generator.n_samples_per_prompt = samples
    cfg.trainer.train_batch_size = prompts
    cfg.trainer.policy_mini_batch_size = mini
    cfg.trainer.micro_train_batch_size_per_gpu = micro
    cfg.trainer.placement.policy_num_gpus_per_node = dp
    cfg.trainer.algorithm.use_kl_loss = ref_dp is not None
    if ref_dp:
        cfg.trainer.placement.ref_num_gpus_per_node = ref_dp
    return cfg


# Real row IDs in each optimizer step, in rank order, before inserting any padding.
FIVE_TWO_ROW_UPDATES = [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]
TWO_TEN_ROW_UPDATES = [[*range(5), *range(10, 15)], [*range(5, 10), *range(15, 20)]]


@pytest.mark.parametrize(
    "prompts, samples, mini, dp, ref_dp, micro, turns, groups",
    [
        (128, 8, 128, 3, None, 1, None, [range(1024)]),
        (10, 2, 10, 3, None, 1, None, [range(20)]),
        (11, 2, 11, 4, None, 2, None, [range(22)]),
        (14, 1, 14, 2, 3, 1, None, [range(14)]),
        (12, 2, 12, 3, None, 2, None, [range(24)]),
        (
            12,
            2,
            6,
            3,
            None,
            2,
            None,
            [[0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19], [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23]],
        ),
        (8, 4, 8, 2, None, 4, 37, [range(37)]),
        (8, 4, 8, 2, None, 4, 64, [[*range(16), *range(32, 48)], [*range(16, 32), *range(48, 64)]]),
        (8, 4, 4, 2, None, 4, 37, [[*range(9), *range(18, 27)], [*range(9, 18), *range(27, 37)]]),
        (5, 2, 5, 3, None, 1, 10, [range(10)]),
        (5, 2, 5, 3, None, 1, 18, [range(18)]),  # The global target is ten, even on three replicas.
        (8, 4, 8, 2, None, 4, 63, [range(63)]),
        (12, 1, 4, 2, 3, 1, 12, [[0, 1, 6, 7], [2, 3, 8, 9], [4, 5, 10, 11]]),
        (12, 1, 4, 2, 3, 1, 17, [[0, 1, 8, 9], [2, 3, 10, 11], [4, 5, 12, 13], [6, 7, 14, 15, 16]]),
        (4, 2, 1, 1, None, 2, 9, [[0, 1], [2, 3], [4, 5], [6, 7, 8]]),
        (4, 2, 1, 4, None, 1, 9, [[1, 5], [2, 6], [3, 7], [0, 4, 8]]),  # One rank has only padding.
        (5, 2, 5, 2, 2, 1, 20, TWO_TEN_ROW_UPDATES),
        (5, 2, 5, 2, 4, 1, 20, TWO_TEN_ROW_UPDATES),
        (5, 2, 5, 2, 4, 5, 20, TWO_TEN_ROW_UPDATES),
        (4, 2, 1, 2, 2, 1, 10, FIVE_TWO_ROW_UPDATES),
        (4, 2, 1, 2, 4, 1, 10, FIVE_TWO_ROW_UPDATES),
        (1, 2, 1, 2, 8, 1, 3, [range(3)]),  # Reference scoring needs more padding rows than turns.
        (
            8,
            2,
            4,
            2,
            3,
            2,
            24,
            [[*range(4), *range(12, 16)], [*range(4, 8), *range(16, 20)], [*range(8, 12), *range(20, 24)]],
        ),
    ],
)
def test_optimizer_uses_each_real_row_once(monkeypatch, prompts, samples, mini, dp, ref_dp, micro, turns, groups):
    monkeypatch.setattr("skyrl_train.trainer.ray.get", lambda refs: refs)
    cfg = batch_config(prompts, samples, mini, dp, ref_dp, micro)
    cfg.trainer.step_wise_training = turns is not None
    cfg.trainer.placement.colocate_policy_ref = False
    validate_batch_sizes(cfg)
    rows = turns or prompts * samples
    width = 5
    ids = torch.arange(rows)
    mask = (torch.arange(width) <= (ids % width)[:, None]).double()
    batch = TrainingInputBatch(
        sequences=ids[:, None],
        attention_mask=torch.ones(rows, 1),
        response_mask=mask,
        loss_mask=mask,
        rollout_staleness=torch.zeros(rows),
        advantages=torch.ones_like(mask),
        routed_expert_rows=RoutedExpertRows(
            tuple(np.full((width, 1, 1), i, np.int16) for i in range(rows)), width, 2048
        ),
    )
    batch.metadata = {"uids": (ids // samples).tolist(), "response_length": width}
    trainer = SimpleNamespace(
        cfg=cfg,
        policy_model=scoring_model(dp, 1),
        ref_model=scoring_model(ref_dp, 2) if ref_dp else None,
        colocate_all=False,
        global_step=1,
        all_metrics={},
        _training_metrics_enabled=False,
    )
    batch = RayPPOTrainer.pad_batch(trainer, batch)
    scored = RayPPOTrainer.fwd_logprobs_values_reward(trainer, batch)
    # Scoring pads step-wise inputs only during the forward pass. A pad left
    # here would enter batch-wide advantage statistics such as REINFORCE++.
    assert len(scored) == (rows if turns else rows + (-rows % lcm(dp, ref_dp or 1)))
    assert scored.metadata["pad_size"] == len(scored) - rows  # Used when attaching teacher scores.
    padded = RayPPOTrainer.prepare_policy_batch(trainer, scored)
    if turns:
        local_rows = padded.metadata[STEP_WISE_MINI_BATCH_SIZE_KEY]
        assert len(padded) - len(groups) * dp * micro < rows <= len(padded)
    else:
        local_rows = policy_mini_batch_size_per_gpu(cfg, dp)
    assert torch.equal(padded.routed_experts_tensor()[:, 0, 0, 0], padded["sequences"][:, 0])
    assert torch.equal(padded["action_log_probs"][:, 0], -padded["sequences"][:, 0] - 1)
    if ref_dp:
        assert torch.equal(padded["base_action_log_probs"], 2 * padded["action_log_probs"])
    # Give cloned rows their own parameters to expose any gradient from padding.
    padding = ~padded["loss_mask"].any(dim=1)
    padded["sequences"][padding, 0] = torch.arange(rows, len(padded))
    settings = DispatchSettings(r3_transport=R3Transport.BY_VALUE, r3_dispatch_put_timeout_seconds=0)
    shards = MeshDispatch.dispatch(trainer.policy_model.actor_infos, "ppo_train", padded, settings=settings)
    windows = [TrainingBatchIterator(shard, micro).mini_batches(local_rows) for shard in shards]

    parameter = torch.nn.Parameter(torch.zeros(len(padded), width, dtype=torch.float64))
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    tokens = []
    gradients = []
    contributions = []
    for window in zip(*windows, strict=True):
        micros = list(chain.from_iterable(window))
        contributions.append(torch.cat([m.sequences[m.loss_mask.any(dim=1), 0] for m in micros]).tolist())
        accumulation = len(micros) // dp
        masks = [m.loss_mask for m in micros]
        # Count all replicas together in place of the data-parallel collective.
        counts = step_counts(masks, masks, [], [m.advantages for m in micros], width, lambda value: value)
        tokens.append(counts.policy.tokens)
        optimizer.zero_grad()
        for m in micros:
            loss = reduce_to_step(
                parameter[m.sequences[:, 0]],
                m.loss_mask,
                counts.policy,
                LossReduction.TOKEN_MEAN,
                max_seq_len=width,
                nonzero_advantage_rows=counts.nonzero_advantage_rows,
            )
            # Megatron divides by the microbatch count and averages replica gradients.
            (loss * megatron_loss_scale(accumulation, dp) / accumulation / dp).backward()
        optimizer.step()
        scheduler.step()
        gradients.append(parameter.grad.clone())

    assert optimizer.state[parameter]["step"].item() == scheduler.last_epoch == len(groups)
    assert all(tokens), (tokens, contributions)
    assert contributions == [list(group) for group in groups]
    for gradient, count, group in zip(gradients, tokens, contributions, strict=True):
        weights = mask[group]
        assert count == weights.sum().item()
        expected = torch.zeros_like(parameter)
        expected[group] = weights / weights.sum()
        torch.testing.assert_close(gradient, expected, atol=1e-14, rtol=1e-14)

    assert sorted(chain.from_iterable(contributions)) == list(range(rows))
    assert parameter[rows:].count_nonzero() == 0


@pytest.mark.parametrize(
    "prompts, mini, dp, ref_dp, micro",
    [
        (10, 10, 3, None, 3),  # The floor fits, but each padded shard has four rows.
        (12, 4, 3, None, 1),  # Four updates instead of three even without padding.
        (16, 8, 2, 3, 1),  # Reference alignment pads only the end of the batch.
    ],
)
def test_preflight_rejects_incomplete_optimizer_windows(prompts, mini, dp, ref_dp, micro):
    cfg = batch_config(prompts, 1, mini, dp, ref_dp, micro)
    with pytest.raises(ValueError):
        validate_batch_sizes(cfg)


def test_partial_shard_fails_before_the_first_optimizer_step():
    # Four microbatches would appear to fill two steps, but the last has only one row.
    shard = TrainingInputBatch(sequences=torch.arange(7)[:, None])
    loader = TrainingBatchIterator(shard, sample_batch_size=2)
    with pytest.raises(ValueError):
        next(loader.mini_batches(per_rank_mini_batch_size=4))
