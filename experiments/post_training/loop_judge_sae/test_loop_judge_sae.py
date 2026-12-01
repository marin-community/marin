# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the loop-judge SAE pipeline (local CPU, tiny synthetic inputs)."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.post_training.loop_judge_sae import post_filter, serialize, train_sae
from experiments.post_training.loop_judge_sae.extract import sample_positions, windowed_token_ids


class FakeTokenizer:
    """Splits on whitespace; right-padable."""

    padding_side = "right"

    def __call__(self, text, **kwargs):
        return {"input_ids": [1000 + i for i, _ in enumerate(text.split())]}

    def pad(self, features, padding=True, return_tensors="pt"):
        import torch

        maxlen = max(len(f["input_ids"]) for f in features)
        ids, mask = [], []
        for f in features:
            pad = maxlen - len(f["input_ids"])
            ids.append(f["input_ids"] + [0] * pad)
            mask.append([1] * len(f["input_ids"]) + [0] * pad)
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}


def test_serialize_trace_parquet_shape():
    row = {"source_file": "dump_a.parquet", "dump": "dump_a.parquet", "uid": 42,
           "input_prompt": "do the task",
           "messages_json": json.dumps([
               {"role": "user", "content": "do the task"},
               {"role": "assistant", "content": "did it"},
           ]),
           "output_response": "final<|eot_id|>"}
    t = serialize.serialize_trace(row)
    assert t.trace_id == "dump_a.parquet:42"
    assert t.turns == ("USER: do the task", "ASSISTANT: did it")
    assert t.final_response == "final"
    assert "final" in t.full_text()


def test_serialize_trace_jsonl_shape_without_messages():
    row = {"uid": 7, "input_prompt": "prompt body", "messages_json": None,
           "output_response": "resp"}
    t = serialize.serialize_trace(row)
    assert t.turns == ()
    assert t.final_response == "resp"


def test_serialize_trace_prefers_dump_over_source_file():
    """The join key must be dump:uid — source_file collides across dumps."""
    row = {"dump": "lr-3e-5-ratio-2026.11.29.735_val75", "source_file": "traces.parquet",
           "uid": 3, "input_prompt": "x", "messages_json": None, "output_response": "y"}
    t = serialize.serialize_trace(row)
    assert t.trace_id.startswith("lr-3e-5-ratio-2026.11.29.735_val75:")


def test_serialize_trace_caps_final_response():
    row = {"uid": 1, "input_prompt": "", "messages_json": None,
           "output_response": "x" * (serialize.MAX_TRACE_CHARS + 10)}
    assert len(serialize.serialize_trace(row).final_response) == serialize.MAX_TRACE_CHARS


def test_sample_positions_always_includes_last_token():
    assert sample_positions(10, 64) == [9]
    assert sample_positions(130, 64) == [63, 127, 129]
    assert sample_positions(64, 64) == [63]
    assert sample_positions(0, 64) == []


def test_windowed_token_ids_short_trace_is_single_window():
    tok = FakeTokenizer()
    # stride 1 with max_window 2: window (1) already reaches the trace end,
    # so the loop stops after it — token 1002 is covered inside window (1)
    windows = windowed_token_ids(tok, "a b c", max_window=2, stride=1)
    assert windows == [(0, [1000, 1001]), (1, [1001, 1002])]
    # a trace that fits in one window is returned whole
    whole = windowed_token_ids(tok, "a b", max_window=8, stride=4)
    assert whole == [(0, [1000, 1001])]


def test_windowed_token_ids_empty_text_yields_no_windows():
    tok = FakeTokenizer()
    assert windowed_token_ids(tok, "", max_window=8, stride=4) == []


def test_topk_sae_reduces_fvu_and_reports_dead_rate():
    rng = np.random.default_rng(0)
    # latent structure: x lives on 5 random directions + noise
    basis = rng.normal(size=(5, 32)).astype(np.float32)
    coef = rng.normal(size=(2000, 5)).astype(np.float32)
    x = coef @ basis + 0.05 * rng.normal(size=(2000, 32)).astype(np.float32)
    z, _, _ = train_sae.normalize(x)
    sae = train_sae.TopKSae(d_in=32, n_latent=64, k=8, seed=0)
    metrics = sae.train(z, steps=800, lr=0.05, batch=512)
    assert metrics["fvu"] < 0.1, "SAE should reconstruct its own latent structure"
    assert 0.0 <= metrics["dead_rate"] < 0.5
    enc = sae.encode(z[:10])
    assert (enc > 0).sum(axis=1).max() <= 8, "top-k caps active latents"


def test_l1_logistic_separates_and_sparsifies():
    rng = np.random.default_rng(1)
    # signal in feature 0 only; 31 noise features
    x = rng.normal(size=(60, 32)).astype(np.float32)
    x[:30, 0] += 2.0
    x[30:, 0] -= 2.0
    y = np.asarray([1] * 30 + [0] * 30, dtype=np.float32)
    w, b = post_filter.fit_l1_logistic(x, y, l1=0.05, steps=3000)
    assert abs(w[0]) > 0.1, "signal feature should carry weight"
    assert (w != 0).sum() <= 8, "L1 should keep the model small"
    scores = post_filter.sigmoid(x @ w + b)
    assert float(scores[y == 1].mean() - scores[y == 0].mean()) > 0.5


def test_evaluate_counts():
    y = np.asarray([1, 1, 0, 0])
    score = np.asarray([0.9, 0.2, 0.8, 0.1])
    m = post_filter.evaluate(y, score, threshold=0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)


def test_top_features_orders_by_abs_weight():
    w = np.asarray([0.0, -3.0, 0.1, 2.0], dtype=np.float32)
    assert post_filter.top_features(w, k=2) == [(1, -3.0), (3, 2.0)]


def test_trace_mean_aggregates_by_episode():
    x = np.asarray([[1.0, 1.0], [3.0, 5.0], [10.0, 20.0]], dtype=np.float32)
    idx = np.asarray([0, 0, 1])
    m = post_filter.trace_mean(x, idx, 2)
    np.testing.assert_allclose(m, [[2.0, 3.0], [10.0, 20.0]])
