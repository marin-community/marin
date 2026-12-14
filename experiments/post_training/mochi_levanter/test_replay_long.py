# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import hashlib
import json

import numpy as np
import pytest
from levanter.data.text.length_bucket import LENGTH_STATS_FILE, BucketLengthStats, document_length_stats
from levanter.store.cache import TreeCache, write_levanter_cache

from experiments.grug.moe_hero_ep.model import GrugModelConfig
from experiments.post_training.mochi_levanter.replay import ReplayRow
from experiments.post_training.mochi_levanter.replay_long import (
    CONTEXT_LENGTH,
    PROMPT_LENGTH,
    RESPONSE_LENGTH,
    load_long_documents,
    load_long_replay,
    pack_long_control,
    pack_long_ppo,
)
from experiments.post_training.mochi_levanter.replay_online import (
    CAPTURE_GROUPS,
    CAPTURE_REWARD,
    CAPTURE_TEMPERATURE,
    SAMPLES_PER_GROUP,
)


def test_paired_ppo_capture_preserves_actions_and_routes_when_disabling_centering(tmp_path):
    path = tmp_path / "capture.npz"
    shape = (CAPTURE_GROUPS * SAMPLES_PER_GROUP, RESPONSE_LENGTH)
    metadata = {
        "export_id": "policy",
        "policy_step": 1,
        "top_k": 2,
        "temperature": CAPTURE_TEMPERATURE,
        "reward": CAPTURE_REWARD,
        "samples_per_group": SAMPLES_PER_GROUP,
        "documents": list(range(CAPTURE_GROUPS)),
    }
    np.savez_compressed(
        path,
        metadata=json.dumps(metadata),
        documents=np.arange(CAPTURE_GROUPS * CONTEXT_LENGTH, dtype=np.int32).reshape(CAPTURE_GROUPS, -1),
        response_ids=np.arange(np.prod(shape), dtype=np.int32).reshape(shape),
        response_logprobs=np.full(shape, -1.0, np.float32),
        response_policy_steps=np.ones(shape, np.int32),
        routed_experts=np.broadcast_to(np.array([[3, 4]], np.uint16), (*shape, 1, 2)),
        advantages=np.ones(shape, np.float32),
        student_topk_indices=np.broadcast_to(np.array([1, 2], np.int32), (*shape, 2)),
        behavior_topk_logprobs=np.broadcast_to(np.log([0.4, 0.3]), (*shape, 2)),
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    plain = load_long_replay(str(path), digest, export_id="policy", top_k=0)
    centered = load_long_replay(str(path), digest, export_id="policy", top_k=2)
    for left, right in zip(plain.rows, centered.rows, strict=True):
        for field in ("tokens", "rollout_logprobs", "advantages", "loss_mask", "replay_experts"):
            np.testing.assert_array_equal(getattr(left, field), getattr(right, field))
        assert left.score_topk_indices is None and left.score_behavior_logprobs is None
        np.testing.assert_array_equal(right.score_topk_indices[-1], [1, 2])
        np.testing.assert_allclose(right.score_behavior_logprobs[-1], np.log([0.4, 0.3]))
    with pytest.raises(ValueError, match="captured top-k"):
        load_long_replay(str(path), digest, export_id="policy", top_k=3)


def test_read_single_document_windows_without_crossing_source_boundaries(tmp_path):
    path = str(tmp_path / "cluster=1" / "quality=3")
    # Two short documents could fill a context together. Neither is eligible.
    lengths = [150_000, 150_000, CONTEXT_LENGTH + 3, 15, CONTEXT_LENGTH + 10, CONTEXT_LENGTH + 1]
    inputs = [{"input_ids": np.arange(n, dtype=np.int32) + index} for index, n in enumerate(lengths)]
    write_levanter_cache(inputs, path, metadata={})
    cache = TreeCache.load(path, {"input_ids": np.empty(0, dtype=np.int32)})
    cell = asyncio.run(document_length_stats(cache, thresholds=[CONTEXT_LENGTH], chunk_rows=2))
    stats = BucketLengthStats(chunk_rows=2, buckets={"c01q3": cell})
    (tmp_path / LENGTH_STATS_FILE).write_text(stats.model_dump_json())
    docs = asyncio.run(load_long_documents(count=2, start=1, store=str(tmp_path), stats_path=str(tmp_path)))
    assert [(doc.cell, doc.index) for doc in docs] == [("c01q3", 4), ("c01q3", 5)]
    for doc in docs:
        original = inputs[doc.index]["input_ids"]
        np.testing.assert_array_equal(doc.prompt, original[:245_760])
        np.testing.assert_array_equal(doc.reference, original[245_760:262_144])


def test_long_ppo_matches_control_on_exact_tokens_and_attention():
    model = GrugModelConfig(vocab_size=64, max_seq_len=CONTEXT_LENGTH, num_layers=1, num_experts_per_token=2)
    tokens = np.arange(CONTEXT_LENGTH, dtype=np.int32) % 64
    routes = np.tile(np.array([[0, 1]], dtype=np.uint16), (RESPONSE_LENGTH, 1, 1))
    row = ReplayRow(
        tokens,
        np.ones(RESPONSE_LENGTH),
        advantages=np.ones(RESPONSE_LENGTH),
        rollout_logprobs=np.full(RESPONSE_LENGTH, -0.5),
        replay_experts=routes,
    )
    policy = pack_long_ppo([row], model=model, batch_multiple=1)
    control = pack_long_control([row.tokens], model=model, batch_multiple=1)
    np.testing.assert_array_equal(control.tokens, policy.tokens)
    np.testing.assert_array_equal(policy.segment_ids, 0)
    np.testing.assert_array_equal(control.segment_ids, policy.segment_ids)
    np.testing.assert_array_equal(control.position_ids, policy.position_ids)
    np.testing.assert_array_equal(policy.position_ids[0], np.arange(CONTEXT_LENGTH))
    np.testing.assert_array_equal(np.flatnonzero(policy.loss_mask), np.arange(PROMPT_LENGTH - 1, CONTEXT_LENGTH - 1))
    np.testing.assert_array_equal(np.flatnonzero(control.loss_mask), np.arange(CONTEXT_LENGTH - 1))
    with pytest.raises(ValueError, match="without padded rows"):
        pack_long_ppo([row], model=model, batch_multiple=2)
    routes[-1] = 0
    with pytest.raises(ValueError, match="captured routes"):
        pack_long_ppo([row], model=model, batch_multiple=1)
