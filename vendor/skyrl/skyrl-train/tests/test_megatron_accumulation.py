# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the contributions of each physical row to a Megatron optimizer step on CPU."""

from itertools import chain, count
from types import SimpleNamespace

import pytest
import torch

from marinskyrl.runtime_options import R3Transport
from skyrl_train.config.driver_validation import policy_mini_batch_size_per_gpu, validate_batch_sizes
from skyrl_train.config.objective_spec import LossReduction
from skyrl_train.config.utils import get_default_config
from skyrl_train.distributed.dispatch import DispatchSettings, MeshDispatch
from skyrl_train.objective.objective import megatron_loss_scale
from skyrl_train.objective.reduction import reduce_to_step, step_counts
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.training_batch import TrainingBatchIterator, TrainingInputBatch


def replicas(size):
    # Capture the actual mesh payload at the Ray boundary.
    handle = SimpleNamespace(ppo_train=SimpleNamespace(remote=lambda batch: batch))
    return [SimpleNamespace(rank=SimpleNamespace(dp=i, dp_size=size), handle=handle) for i in range(size)]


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


@pytest.mark.parametrize(
    "prompts, samples, mini, dp, ref_dp, micro, turns, steps",
    [
        (128, 8, 128, 3, None, 1, None, 1),
        (10, 2, 10, 3, None, 1, None, 1),
        (11, 2, 11, 4, None, 2, None, 1),
        (14, 1, 14, 2, 3, 1, None, 1),
        (12, 2, 12, 3, None, 2, None, 1),
        (12, 2, 6, 3, None, 2, None, 2),
        (8, 4, 8, 2, None, 4, 37, 1),  # Five second turns in a batch of 32 responses.
        (8, 4, 8, 2, None, 4, 64, 2),  # Two complete windows already fit.
        (8, 4, 4, 2, None, 4, 37, 2),
        (5, 2, 5, 3, None, 1, 10, 1),
        (12, 1, 4, 2, 3, 1, 12, 3),  # The reference sees all three mini-batches at once.
        (12, 1, 4, 2, 3, 1, 17, 3),
    ],
)
def test_optimizer_uses_each_real_row_once(prompts, samples, mini, dp, ref_dp, micro, turns, steps):
    cfg = batch_config(prompts, samples, mini, dp, ref_dp, micro)
    cfg.trainer.step_wise_training = turns is not None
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
        advantages=torch.ones_like(mask),
        action_log_probs=torch.zeros_like(mask),
        base_action_log_probs=torch.zeros_like(mask),
    )
    batch.metadata = {"uids": (ids // samples).tolist(), "response_length": width}
    actors = replicas(dp)
    trainer = SimpleNamespace(
        cfg=cfg,
        policy_model=SimpleNamespace(actor_infos=actors),
        ref_model=SimpleNamespace(actor_infos=replicas(ref_dp)) if ref_dp else None,
    )
    padded = RayPPOTrainer.pad_batch(trainer, batch)
    # Find the first size that gives both meshes equal shards and every step full microbatches.
    expected_rows = next(n for n in count(rows) if n % (ref_dp or 1) == 0 and n % (dp * steps * micro) == 0)
    assert len(padded) == expected_rows
    # Give cloned rows their own parameters to expose any gradient from padding.
    padded["sequences"][rows:, 0] = torch.arange(rows, len(padded))
    settings = DispatchSettings(r3_transport=R3Transport.BY_VALUE, r3_dispatch_put_timeout_seconds=0)
    shards = MeshDispatch.dispatch(actors, "ppo_train", padded, settings=settings)
    local_rows = policy_mini_batch_size_per_gpu(cfg, dp)
    windows = [TrainingBatchIterator(shard, micro).mini_batches(local_rows) for shard in shards]

    parameter = torch.nn.Parameter(torch.zeros(len(padded), width, dtype=torch.float64))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    tokens = []
    contributions = []
    for window in zip(*windows, strict=True):
        micros = list(chain.from_iterable(window))
        contributions.extend(torch.cat([m.sequences[:, 0] for m in micros]).tolist())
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

    # Direct token means on the real rows, in rank order within each step.
    expected = torch.zeros_like(parameter)
    reference_tokens = []
    groups = torch.arange(expected_rows).reshape(dp, steps, -1).transpose(0, 1).flatten(1)
    for group in groups:
        group = group[group < rows]
        weights = mask[group]
        reference_tokens.append(weights.sum().item())
        expected[group] = -weights / weights.sum()
    assert sorted(contributions) == list(range(len(padded)))
    assert len(tokens) == steps
    assert tokens == reference_tokens
    assert parameter[rows:].count_nonzero() == 0
    torch.testing.assert_close(parameter, expected, atol=1e-14, rtol=1e-14)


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
