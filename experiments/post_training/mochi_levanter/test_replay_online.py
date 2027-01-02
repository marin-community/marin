# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from experiments.grug.moe_hero_ep.model import GrugModelConfig
from experiments.post_training.mochi_levanter.replay import pack_rank, pack_replay
from experiments.post_training.mochi_levanter.replay_online import (
    TRAINING_CONTEXT_SIZE,
    OnlineBatch,
    ReplayRow,
    generated_replay,
    split_online,
)


def _generated(steps):
    prompts = [np.array([2, 1]), np.array([3]), np.array([4, 5, 6, 7])]
    ids = [[8, 9], [10, 11], [12, 13, 14, 15]]
    output = {
        "response_ids": ids,
        "response_logprobs": [[-float(token) for token in response] for response in ids],
        "routed_experts": [np.tile(np.array([[1, 2]]), (len(response), 1, 1)) for response in ids],
        "response_policy_steps": [steps, [7, 8], [8] * 4],
        "student_topk_indices": [[[token, 1] for token in response] for response in ids],
        "behavior_topk_logprobs": [[[-1.0, -2.0]] * len(response) for response in ids],
    }
    advantages = [np.full(len(response), index - 1.0) for index, response in enumerate(ids)]
    return generated_replay(prompts, output, advantages=advantages, learner_step=8, max_staleness_steps=2)


@pytest.mark.parametrize("context_size", [4, 8])
@pytest.mark.parametrize("expert_size", [1, 2, 3])
def test_online_host_context_slices_match_global_learner_packing(expert_size, context_size):
    batch = _generated([6, 8])
    np.testing.assert_array_equal(batch.staleness[0], [2, 0])
    model = GrugModelConfig(vocab_size=32, num_layers=1, num_experts=4, num_experts_per_token=2)
    reference = pack_replay(batch.rows, sequence_length=8, batch_multiple=expert_size, model=model)
    assert reference.old_logprobs is None and reference.correction_weights is None
    host_count = expert_size * context_size // 4
    hosts = split_online(batch, host_count=host_count, gpus_per_host=4, context_size=context_size, sequence_length=8)
    width = 8 // context_size
    for host_index, host in enumerate(hosts):
        for device, shard in enumerate(host):
            expert, cp = divmod(4 * host_index + device, context_size)
            local = pack_rank(shard, model=model, context_rank=cp, context_size=context_size)
            for key in reference._fields:
                want = getattr(reference, key)
                have = getattr(local, key)
                if want is None:
                    assert have is None
                    continue
                columns = slice(None) if key == "tokens" else slice(width * cp, width * (cp + 1))
                np.testing.assert_array_equal(have, want[expert::expert_size, None, columns])


@pytest.mark.parametrize("context_size", [1, 2, 4])
def test_packed_predictors_keep_fractional_weights_and_distinct_policy_scores(context_size):
    model = GrugModelConfig(vocab_size=32, num_layers=1, num_experts=4, num_experts_per_token=2)
    rows = tuple(
        ReplayRow(
            tokens=np.array(tokens),
            loss_mask=np.array(weights),
            advantages=np.array([1.0, -1.0]),
            old_logprobs=np.array(old),
            rollout_logprobs=np.array(behavior),
            replay_experts=np.array([[[1, 2]], [[2, 3]]], np.uint16),
        )
        for tokens, weights, old, behavior in [
            ([1, 2, 3, 4], [0.25, 0.75], [-1, -2], [-1.5, -2.25]),
            ([5, 6, 7], [0.0, 0.5], [-3, -4], [-3.25, -4.75]),
        ]
    )
    batch = OnlineBatch(rows, tuple(np.zeros(2, np.int32) for _ in rows), captured_tokens=4)
    hosts = split_online(batch, host_count=2, gpus_per_host=context_size, context_size=context_size, sequence_length=8)
    weights, old_scores, rollout_scores = [], [], []
    for host in hosts:
        for rank, shard in enumerate(host):
            part = pack_rank(shard, model=model, context_rank=rank, context_size=context_size)
            assert part.old_logprobs is not None and part.rollout_logprobs is not None
            active = part.loss_mask > 0
            weights.extend(part.loss_mask.ravel())
            old_scores.extend(part.old_logprobs[active])
            rollout_scores.extend(part.rollout_logprobs[active])

    # Token 4 ends a document and token 5 predicts a masked action. The second host gets only padding.
    np.testing.assert_array_equal(weights, [0, 0.25, 0.75, 0, 0, 0.5, 0, 0] + [0] * 8)
    np.testing.assert_array_equal(old_scores, [-1, -2, -4])
    np.testing.assert_array_equal(rollout_scores, [-1.5, -2.25, -4.75])


def test_context_shards_preserve_masked_routes_and_cross_boundary_labels():
    # The first response starts at token 4. Its predictor belongs to rank 0.
    # Rank 2 sees only observations. A masked model token still has a route.
    model = GrugModelConfig(vocab_size=32, num_layers=1, num_experts=384, num_experts_per_token=2)
    mask = np.zeros(12, np.float32)
    mask[[0, 1, 10, 11]] = 1
    routes = np.zeros((12, 1, 2), np.uint16)
    routes[[0, 1, 2, 10, 11], 0] = [[0, 257], [1, 2], [3, 4], [7, 8], [9, 10]]
    row = ReplayRow(
        tokens=np.arange(16),
        loss_mask=mask,
        advantages=mask,
        rollout_logprobs=-mask,
        replay_experts=routes,
        score_topk_indices=np.where(mask[:, None], [4, 5], [-1, -1]),
        score_behavior_logprobs=np.where(mask[:, None], [-1.0, -2.0], [np.nan, np.nan]),
    )
    batch = OnlineBatch((row,), (np.zeros(len(mask), np.int32),), captured_tokens=5)
    (shards,) = split_online(batch, host_count=1, gpus_per_host=4, context_size=4, sequence_length=16)
    assert [len(shard.packs[0][0].row.replay_experts) for shard in shards] == [1, 2, 0, 2]
    parts = [pack_rank(shard, model=model, context_rank=i, context_size=4) for i, shard in enumerate(shards)]
    np.testing.assert_array_equal(parts[0].tokens[0, 0], row.tokens)
    assert parts[0].replay_experts is not None
    np.testing.assert_array_equal(parts[0].replay_experts[0, 0, -1], [[0, 257]])
    for name in ("loss_mask", "score_topk_indices", "score_behavior_logprobs", "replay_experts", "advantages"):
        joined = np.concatenate([getattr(part, name)[0, 0] for part in parts])
        np.testing.assert_array_equal(joined[3:15], getattr(row, name))
    with pytest.raises(ValueError, match="wrong learner rank"):
        pack_rank(shards[1], model=model, context_rank=0, context_size=4)


@pytest.mark.parametrize("context", [8, TRAINING_CONTEXT_SIZE])
def test_48_rank_learner_preserves_labels_and_routes_across_hosts(context):
    # The first sampled token starts the second half of the context. Its
    # predictor, score and route belong to the preceding physical host.
    model = GrugModelConfig(vocab_size=512, num_layers=1, num_experts=384, num_experts_per_token=2)
    rows = tuple(
        ReplayRow(
            tokens=16 * index + np.arange(16),
            loss_mask=np.ones(8),
            advantages=np.arange(8) + 8 * index,
            rollout_logprobs=-np.arange(1, 9),
            replay_experts=np.column_stack((np.arange(8), np.full(8, 256 + index)))[:, None, :],
        )
        for index in range(13)
    )
    batch = OnlineBatch(rows, tuple(np.zeros(8, np.int32) for _ in rows), captured_tokens=8 * len(rows))
    hosts = split_online(batch, host_count=12, gpus_per_host=4, context_size=context, sequence_length=16)
    assert len(hosts) == 12 and all(len(host) == 4 for host in hosts)
    experts = 48 // context
    half = context // 2
    for expert in range(experts):
        boundary = (expert * context + half) // 4
        left = pack_rank(hosts[boundary - 1][3], model=model, context_rank=half - 1, context_size=context)
        right = pack_rank(hosts[boundary][0], model=model, context_rank=half, context_size=context)
        np.testing.assert_array_equal(left.tokens, right.tokens)
        for microbatch in range(left.tokens.shape[0]):
            row_index = microbatch * experts + expert
            if row_index >= len(rows):
                assert not left.loss_mask[microbatch].any() and not right.loss_mask[microbatch].any()
                continue
            row = rows[row_index]
            assert left.tokens[microbatch, 0, 8] == row.tokens[8]
            for name in ("loss_mask", "advantages", "rollout_logprobs", "replay_experts"):
                np.testing.assert_array_equal(getattr(left, name)[microbatch, 0, -1], getattr(row, name)[0])
                np.testing.assert_array_equal(
                    getattr(right, name)[microbatch, 0], getattr(row, name)[1 : 1 + 16 // context]
                )


@pytest.mark.parametrize("steps", [[5, 8], [9, 8], [-1, 8], [8]])
def test_online_rejects_misaligned_unstamped_and_stale_generations(steps):
    with pytest.raises(ValueError, match=r"staleness|policy"):
        _generated(steps)
