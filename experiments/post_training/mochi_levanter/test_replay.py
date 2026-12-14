# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.grug.moe_hero_ep.model import GrugModelConfig
from experiments.post_training.mochi_levanter import replay_bank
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


def _fixture_bank(root, monkeypatch):
    def sha256(data):
        return hashlib.sha256(data).hexdigest()

    bank = root / "frozen-v1"
    bank.mkdir()
    table = pa.table(
        {
            "rollout_id": ["a", "b"],
            "native_uid": ["group", "group"],
            "prompt_token_ids": [[1, 2], [3]],
            "response_token_ids": [[4, 5], [6]],
            "logprobs": [[-1.5, -2.5], [-3.5]],
        }
    )
    parquet = bank / "step2.parquet"
    pq.write_table(table, parquet)
    step = dict(
        step=2,
        filename=parquet.name,
        sha256=sha256(parquet.read_bytes()),
        groups=1,
        rows=2,
        loss=3,
        nonpadding=6,
        pad_id=7,
    )
    manifest = json.dumps({"bank": [None, step]}).encode()
    (bank / "manifest.json").write_bytes(manifest)
    monkeypatch.setattr(replay_bank, "MANIFEST_SHA256", sha256(manifest))

    folder = root / replay_bank._ROUTES / "routes"
    folder.mkdir(parents=True)
    data = np.asarray([[[0, 2]], [[1, 3]], [[3, 2]]], dtype="<i2").tobytes()
    parts = []
    # DA7 stores byte chunks. One reconstructed token can span two objects.
    for index, chunk in enumerate([data[:6], data[6:]]):
        path = folder / f"{index}.i16"
        path.write_bytes(chunk)
        parts.append(dict(key=f"routes/{path.name}", bytes=len(chunk), sha256=sha256(chunk)))
    meta = dict(step=2, ids=sha256(b"a\nb"), geometry={"experts": 4}, shape=[3, 1, 2], parts=parts)
    raw = json.dumps(meta).encode()
    (folder / "s2.json").write_bytes(raw)
    monkeypatch.setitem(replay_bank._ROUTE_MANIFESTS, 2, sha256(raw))

    evidence = root / replay_bank._PPO / "evidence/base1/s2/driver.npz"
    evidence.parent.mkdir(parents=True)
    np.savez(evidence, advantages=[1, 2, -1], action_log_probs=[-1, -2, -4], correction_weights=[1.5, 1.5, 0.5])
    monkeypatch.setitem(replay_bank._DRIVER_DIGESTS, 2, sha256(evidence.read_bytes()))


def test_ppo_rejects_unpinned_step_before_reading_any_inputs(monkeypatch):
    monkeypatch.delitem(replay_bank._DRIVER_DIGESTS, 3, raising=False)
    with pytest.raises(ValueError, match=r"pins for steps \[3\]"):
        replay_bank.check_ppo_pins((2, 3))


def test_same_rollouts_keep_full_token_and_policy_targets_distinct(tmp_path, monkeypatch):
    _fixture_bank(tmp_path, monkeypatch)
    model = GrugModelConfig(vocab_size=8, num_experts=4, num_experts_per_token=2, num_layers=1)
    kwargs = dict(step=2, root=str(tmp_path), sequence_length=8, batch_multiple=2, model=model)
    control = replay_bank.load_control(**kwargs)
    cache = tmp_path / "cache"
    ppo = replay_bank.load_ppo(**kwargs, route_cache=cache)
    np.testing.assert_array_equal(control.tokens, ppo.tokens)
    np.testing.assert_array_equal(ppo.tokens, [[1, 2, 4, 5, 3, 6, 7, 7], [7] * 8])
    np.testing.assert_array_equal(ppo.segment_ids, [[0, 0, 0, 0, 1, 1, -1, -1], [-1] * 8])
    np.testing.assert_array_equal(ppo.position_ids[0], [0, 1, 2, 3, 0, 1, 0, 0])
    np.testing.assert_array_equal(np.flatnonzero(control.loss_mask), [0, 1, 2, 4])
    np.testing.assert_array_equal(np.flatnonzero(ppo.loss_mask), [1, 2, 4])
    active = ppo.loss_mask > 0
    np.testing.assert_array_equal(ppo.advantages[active], [1, 2, -1])
    np.testing.assert_array_equal(ppo.rollout_logprobs[active], [-1.5, -2.5, -3.5])
    np.testing.assert_array_equal(ppo.replay_experts[active], [[[0, 2]], [[1, 3]], [[3, 2]]])
    np.testing.assert_array_equal(ppo.replay_experts[~active], 0)
    assert ppo.old_logprobs is None and ppo.correction_weights is None
    ref = replay_bank.load_ppo(**kwargs, route_cache=cache, scores=replay_bank.ScoreSource.MEGATRON_REFERENCE)
    np.testing.assert_array_equal(ref.old_logprobs[active], [-1, -2, -4])
    np.testing.assert_array_equal(ref.correction_weights[active], [1.5, 1.5, 0.5])
    next(cache.glob("*.i16")).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Corrupted cached route"):
        replay_bank.load_ppo(**kwargs, route_cache=cache)
