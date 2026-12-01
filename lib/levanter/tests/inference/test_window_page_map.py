# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
from functools import partial

import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import levanter.grug.attention._token_local as local_attention
import levanter.models.snowball as snowball_model
from levanter.grug.attention._paged import _reference_attention
from levanter.grug.sharding import compact_grug_mesh
from levanter.inference.engine import InferenceEngine, InferenceEngineConfig, Request
from levanter.inference.jit_scheduler import FinishReason, SeqDecodingParams
from levanter.inference.snowball_engine_replay import generate_snowball_replay
from levanter.models.snowball import EXPERT_LOCAL_KV_SHARDING, SnowballConfig, SnowballLMHeadModel
from levanter.testing.devices import use_test_devices


@pytest.mark.parametrize(
    "window_capacity,retained_spans,replay",
    [(48, 1, False), (57, 1, False), (57, 2, False), (57, 2, True)],
    ids=["minimum", "with-spare-pages", "two-retained-spans", "captured-prefixes"],
)
def test_window_pool_matches_full_cache_across_eviction_and_reuse(window_capacity, retained_spans, replay):
    config = SnowballConfig(
        vocab_size=23,
        hidden_dim=16,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_layers=2,
        num_experts=4,
        num_experts_per_token=2,
        num_heads=2,
        num_kv_heads=1,
        head_dim=8,
        max_seq_len=64,
        sliding_window=4,
        attention_implementation="reference",
        inference_attention_implementation="reference",
        inference_decode_implementation="unrolled_split_cache",
        inference_max_unrolled_prefill_tokens=64,
        moe_implementation="ring",
    )
    serving = InferenceEngineConfig(
        max_seq_len=64,
        max_prefill_size=64,
        max_pages=128,
        page_size=2,
        max_seqs=4,
        max_seqs_in_prefill=4,
        max_queued_tokens=4,
        max_rounds=8,
        compute_dtype=jnp.float32,
        prefix_cache="recent_prompts",
    )

    def request(tokens, rid):
        params = dataclasses.replace(
            SeqDecodingParams.default(),
            max_num_tokens=jnp.array(len(tokens) + 3),
            temperature=jnp.array(0.0),
        )
        return Request(tokens, rid, params, 1)

    rng = np.random.default_rng(663)
    initial, second, third = [rng.integers(0, 23, 40).tolist() for _ in range(3)]
    related = initial[:35] + [7, 8, 9, 10, 11]
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)), jax.default_matmul_precision("highest"):
        model = SnowballLMHeadModel.init(hax.Axis("vocab", 23), config, key=jax.random.key(41))
        full = InferenceEngine.from_model_with_config(model, None, serving)
        hybrid = InferenceEngine.from_model_with_config(
            model,
            None,
            dataclasses.replace(
                serving, window_cache_max_pages=window_capacity, window_cache_retained_spans=retained_spans
            ),
        )
        # The histories exceed the compact pool and revisit an evicted prefix.
        for rid, batch in enumerate(((initial,), (related,), (second, third), (initial, related))):
            requests = [request(tokens, rid * 2 + i) for i, tokens in enumerate(batch)]
            baseline = full.generate(requests)
            if replay:
                captured = generate_snowball_replay(hybrid, requests, policy_id="fixture:41")
                for payload, req, output in zip(captured.payloads, requests, baseline.tokens, strict=True):
                    np.testing.assert_array_equal(payload.tokens, [*req.prompt_tokens, *output])
                    _, routes = payload.training_inputs(model, policy_id="fixture:41")
                    assert len(routes.route_captures) == config.num_layers
                actual = captured.generation
            else:
                actual = hybrid.generate(requests)
            assert actual.tokens == baseline.tokens
            assert actual.finish_reasons == baseline.finish_reasons
            np.testing.assert_allclose(actual.logprobs, baseline.logprobs, rtol=1e-5, atol=1e-5)
        hybrid.reset()
        assert hybrid.generate([request(initial, 20)]).tokens == full.generate([request(initial, 20)]).tokens


@pytest.fixture
def reference_rank_local_attention(monkeypatch):
    # Use the reference at the GPU kernel boundary so the test exercises the
    # same mesh, admission, cache updates, and sampling on CPU or accelerator.

    def prefill(pages, q, length, page_ids, count, *, sm_scale, sliding_window):
        return _reference_attention(
            q,
            pages,
            length[None],
            page_ids[None],
            jnp.stack((0, count)),
            jnp.int32(1),
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            soft_cap=None,
        )

    def decode(q, pages, page_ids, bounds, scale, *, max_splits):
        del max_splits
        position = jnp.arange(page_ids.shape[1] * pages.shape[1])
        cache = pages[page_ids].reshape(q.shape[0], position.size, *pages.shape[2:]).astype(jnp.float32)
        scores = jnp.einsum("thgd,tshd->thgs", q.astype(jnp.float32), cache[:, :, 0::2]) * scale
        valid = (position >= bounds[:, :1]) & (position < bounds[:, 1:])
        logits = jnp.where(valid[:, None, None, :], scores, -jnp.inf)
        probabilities = jax.nn.softmax(jnp.where((bounds[:, 1] > 0)[:, None, None, None], logits, 0), axis=-1)
        probabilities = jnp.where(valid[:, None, None, :], probabilities, 0)
        return jnp.einsum("thgs,tshd->thgd", probabilities, cache[:, :, 1::2]).astype(q.dtype)

    monkeypatch.setattr(local_attention, "_gpu_paged_prefill_sequence", prefill)
    monkeypatch.setattr(
        snowball_model, "token_local_paged_decode", partial(local_attention.token_local_paged_decode, kernel=decode)
    )


@pytest.fixture
def two_expert_mesh():
    with use_test_devices(2) as devices:
        yield jax.sharding.Mesh(
            np.asarray(devices).reshape(1, 1, 2, 1, 1),
            ("replica_dcn", "data", "expert", "context", "model"),
            axis_types=(jax.sharding.AxisType.Explicit,) * 5,
        )


@pytest.mark.multidevice
@pytest.mark.timeout(120)
def test_rank_local_window_pool_matches_head_sharding_during_admission(
    reference_rank_local_attention, two_expert_mesh
):
    config = SnowballConfig(
        vocab_size=23,
        hidden_dim=32,
        intermediate_dim=16,
        shared_expert_intermediate_dim=32,
        num_layers=2,
        num_experts=4,
        num_experts_per_token=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        max_seq_len=64,
        sliding_window=4,
        inference_attention_implementation="reference",
        inference_decode_implementation="unrolled_split_cache",
        inference_max_unrolled_prefill_tokens=64,
        inference_kv_sharding="expert",
    )
    serving = InferenceEngineConfig(
        max_seq_len=64,
        max_prefill_size=64,
        max_pages=128,
        page_size=2,
        max_seqs=4,
        max_seqs_in_prefill=4,
        max_queued_tokens=4,
        max_rounds=4,
        compute_dtype=jnp.bfloat16,
        prefix_cache="recent_prompts",
        window_cache_max_pages=96,
    )
    rng = np.random.default_rng(44)
    prompts = [rng.integers(0, config.vocab_size, length).tolist() for length in (17, 9, 20, 14, 11, 10)]
    prompts[-1] = prompts[0][:9] + [3]

    def request(index):
        prompt = prompts[index]
        params = dataclasses.replace(
            SeqDecodingParams.default(),
            max_num_tokens=jnp.array(len(prompt) + 3 + index % 3),
            key=jax.random.PRNGKey(index),
        )
        return Request(prompt, index, params, 1)

    with jax.set_mesh(two_expert_mesh):
        reference = SnowballLMHeadModel.init(hax.Axis("vocab", config.vocab_size), config, key=jax.random.key(41))
        reference = jax.tree.map(lambda weight: weight.astype(jnp.bfloat16), reference)
        local_config = dataclasses.replace(
            config, inference_attention_implementation="gpu", inference_kv_sharding=EXPERT_LOCAL_KV_SHARDING
        )
        local = SnowballLMHeadModel.init(hax.Axis("vocab", config.vocab_size), local_config, key=jax.random.key(41))
        local = jax.tree.map(lambda weight: weight.astype(jnp.bfloat16), local)
        baseline_engine = InferenceEngine.from_model_with_config(reference, None, serving)
        local_engine = InferenceEngine.from_model_with_config(local, None, serving)
        expected = [baseline_engine.generate([request(i)]) for i in range(6)]
        pending = [request(i) for i in range(2, 6)]
        completed = {}

        def receive(capacity):
            batch = pending[:capacity]
            del pending[:capacity]
            return batch

        local_engine.generate_continuously(
            [request(0), request(1)],
            receive,
            completed.__setitem__,
            should_abort=lambda: False,
            on_tokens=lambda *_: None,
        )
        assert sorted(completed) == list(range(6))
        assert not pending
        for i, baseline in enumerate(expected):
            assert completed[i].tokens == baseline.tokens
            assert completed[i].finish_reasons == baseline.finish_reasons
            np.testing.assert_allclose(completed[i].logprobs, baseline.logprobs, atol=1e-4, rtol=1e-4)

        streamed = []
        aborted = {}
        local_engine.generate_continuously(
            [request(0)],
            lambda _: (),
            aborted.__setitem__,
            should_abort=lambda: bool(streamed),
            on_tokens=lambda *event: streamed.append(event),
        )
        assert aborted[0].finish_reasons == [FinishReason.ABORT]
        reused = local_engine.generate([request(0)])
        assert reused.tokens == expected[0].tokens
        np.testing.assert_allclose(reused.logprobs, expected[0].logprobs, atol=1e-4, rtol=1e-4)
