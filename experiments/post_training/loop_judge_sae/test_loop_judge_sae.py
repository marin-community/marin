# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the loop-judge SAE pipeline (local CPU, tiny synthetic inputs)."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.post_training.loop_judge_sae import post_filter, serialize, train_sae


def test_serialize_trace_parquet_shape():
    row = {"source_file": "dump_a.parquet", "uid": 42,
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


def test_serialize_trace_caps_final_response():
    row = {"uid": 1, "input_prompt": "", "messages_json": None,
           "output_response": "x" * (serialize.MAX_TRACE_CHARS + 10)}
    assert len(serialize.serialize_trace(row).final_response) == serialize.MAX_TRACE_CHARS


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
