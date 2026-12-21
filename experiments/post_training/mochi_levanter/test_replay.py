# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import numpy as np
import pytest

from experiments.grug.moe_hero_ep.model import GrugModelConfig
from experiments.post_training.mochi_levanter.replay import pack_replay
from experiments.post_training.mochi_levanter.replay_online import CONTEXT_LENGTH, ReplayRow


def test_full_context_keeps_the_final_prediction_and_cannot_truncate():
    length = CONTEXT_LENGTH
    model = GrugModelConfig(vocab_size=32, max_seq_len=length)
    tokens = np.arange(length) % model.vocab_size
    row = ReplayRow(tokens, np.array([0.0, 1.0, 1.0]))
    batch = pack_replay([row], sequence_length=length, batch_multiple=1, model=model)
    np.testing.assert_array_equal(batch.tokens[0], tokens)
    np.testing.assert_array_equal(np.flatnonzero(batch.loss_mask), [length - 3, length - 2])
    np.testing.assert_array_equal(batch.position_ids[0], np.arange(length))
    with pytest.raises(ValueError, match="exceeds"):
        pack_replay([row], sequence_length=length - 1, batch_multiple=1, model=model)


def test_centering_channels_follow_response_tokens_across_tool_gaps():
    model = GrugModelConfig(vocab_size=32)
    row = ReplayRow(
        tokens=np.array([3, 4, 5, 6, 7]),
        loss_mask=np.array([1, 0, 1]),
        advantages=np.array([1.0, 0.0, -2.0]),
        rollout_logprobs=np.array([-1.0, 0.0, -3.0]),
        score_topk_indices=np.array([[5, 6], [-1, -1], [1, 2]]),
        score_behavior_logprobs=np.array([[-1, -2], [np.nan, np.nan], [-2, -1]]),
    )
    batch = pack_replay([row, row], sequence_length=10, batch_multiple=1, model=model)
    active = batch.loss_mask > 0
    np.testing.assert_array_equal(np.flatnonzero(active), [1, 3, 6, 8])
    np.testing.assert_array_equal(batch.score_topk_indices[active], [[5, 6], [1, 2]] * 2)
    np.testing.assert_array_equal(batch.score_behavior_logprobs[active], [[-1, -2], [-2, -1]] * 2)
    # A shifted mask that brings the gap into the objective must fail before JIT.
    shifted = replace(row, loss_mask=np.array([0, 1, 1]))
    with pytest.raises(ValueError, match="vocabulary"):
        pack_replay([shifted], sequence_length=5, batch_multiple=1, model=model)
    duplicate = replace(row, score_topk_indices=np.array([[5, 5], [-1, -1], [1, 2]]))
    with pytest.raises(ValueError, match="Duplicate"):
        pack_replay([duplicate], sequence_length=5, batch_multiple=1, model=model)
