# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Round-trip Snowball expert choices from paged generation to the learner on CPU."""

from dataclasses import replace

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import jax.random as random
import numpy as np
import pytest
from haliax import Axis

from levanter.grug.sharding import compact_grug_mesh
from levanter.inference.engine import InferenceEngine, InferenceEngineConfig, Request
from levanter.inference.jit_scheduler import SeqDecodingParams
from levanter.inference.page_table import PageBatchInfo, PageTableSpec
from levanter.models.lm_model import LmExample
from levanter.models.snowball import SnowballLMHeadModel
from levanter.testing.devices import use_cpu_devices
from levanter.testing.model_configs import snowball_test_config


def test_snowball_learner_loss_replays_expert_routes():
    cfg = snowball_test_config(num_layers=2, initializer_std=0.1)
    with use_cpu_devices(1), jax.set_mesh(compact_grug_mesh()):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=random.key(19))
        tokens = hax.named(jnp.asarray([[3, 13, 7, 20, 21, 6]], dtype=jnp.int32), ("batch", "position"))
        example = LmExample(tokens, hax.ones(tokens.axes, dtype=jnp.float32))
        token_valid = hax.ones(tokens.axes, dtype=jnp.bool_)
        _, stats = model.activations_with_stats(tokens, token_valid)
        capture = model.prepare_route_replay(stats.routes, token_valid)
        switched = model.prepare_route_replay((stats.routes + 1) % cfg.num_experts, token_valid)

        def score(replay):
            loss, _ = model.next_token_loss_and_metrics(example, route_replay=replay, reduction=None)
            return loss.array

        compiled = jax.jit(score)
        expected = compiled(None)
        replayed = compiled(capture)
        other = compiled(switched)

    np.testing.assert_allclose(replayed, expected, atol=1e-6, rtol=0)
    assert np.max(np.abs(np.asarray(other - replayed))) > 1e-3


def test_snowball_paged_routes_replay_into_learner():
    cfg = snowball_test_config(num_layers=2, initializer_std=0.1)
    position = Axis("position", 6)
    with use_cpu_devices(1), jax.set_mesh(compact_grug_mesh()):
        prompt = hax.named(jnp.asarray([3, 13, 7, 20, 21, 0], dtype=jnp.int32), position)
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=random.key(19))
        batch = PageBatchInfo(
            slot_ids=hax.named(jnp.asarray([0]), "seq"),
            page_indices=hax.named(jnp.asarray([[0, 1]]), ("seq", "page")),
            seq_lens=hax.named(jnp.asarray([5]), "seq"),
            cu_q_lens=hax.named(jnp.asarray([0, 5]), "seq"),
            num_seqs=jnp.asarray(1),
            new_token_dests=hax.named(jnp.asarray([0, 1, 2, 3, 4, -1]), position),
            page_size=4,
        )
        cache = model.initial_cache(PageTableSpec(num_pages=2, page_size=4), dtype=jnp.float32)
        logits, _, routes = eqx.filter_jit(model.decode_with_routes)(
            prompt, cache, batch, hax.arange(position, dtype=jnp.int32)
        )
        assert routes is not None
        replay = model.prepare_route_replay(routes.expert_ids, hax.named(routes.token_valid, position))
        features, _, _ = model._activations(prompt, False, None, route_replay=replay)
        replayed = hax.dot(features, model.get_lm_head(), axis=model.Embed)

    np.testing.assert_array_equal(routes.token_valid, [True, True, True, True, True, False])
    np.testing.assert_allclose(logits.array[:5], replayed.array[:5], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("compact_window, retain_prompts", [(False, False), (True, False), (True, True)])
def test_snowball_engine_capture_preserves_samples_and_predictor_routes(compact_window, retain_prompts, monkeypatch):
    cfg = snowball_test_config(num_layers=2)
    with use_cpu_devices(1), jax.set_mesh(compact_grug_mesh()):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=random.key(21))
        if compact_window:
            model = model.with_split_decode_cache()
        engine = InferenceEngine.from_model_with_config(
            model,
            tokenizer=None,
            config=InferenceEngineConfig(
                max_seq_len=16,
                max_pages=32,
                window_cache_max_pages=22 if compact_window else None,
                max_retained_prompts=2 if retain_prompts else 0,
                prefill_bucket_sizes=(2, 6),
                max_rounds=2,
                page_size=2,
                compute_dtype=jnp.float32,
                max_seqs=4,
                max_queued_tokens=8,
                max_seqs_in_prefill=4,
                max_prefill_size=12,
            ),
        )
        prompt = [2, 7, 4, 9, 6]
        params = replace(SeqDecodingParams.default(), max_num_tokens=jnp.asarray(len(prompt) + 4))
        requests = [Request(prompt, request_id=10, decode_params=params, n_generations=1 if compact_window else 2)]
        plain = engine.generate(requests)
        captured = engine.generate(requests, capture_routes=True)
        assert captured.expert_routes is not None
        if retain_prompts:
            submitted = []
            prefill = engine._prefill_prompts

            def record_prefill(*args):
                work = prefill(*args)
                if work is not None:
                    submitted.append(int(work.queue.num_queued_tokens))
                return work

            monkeypatch.setattr(engine, "_prefill_prompts", record_prefill)
            warm = engine.generate(requests, capture_routes=True)
            assert submitted == [1]
            assert warm.tokens == captured.tokens
            np.testing.assert_allclose(warm.logprobs, captured.logprobs, atol=1e-5, rtol=0)
            assert warm.expert_routes is not None
            np.testing.assert_array_equal(warm.expert_routes[0].expert_ids, captured.expert_routes[0].expert_ids)
            np.testing.assert_array_equal(warm.expert_routes[0].valid, captured.expert_routes[0].valid)

        assert captured.tokens == plain.tokens
        np.testing.assert_allclose(captured.logprobs, plain.logprobs, atol=1e-5, rtol=0)
        for generated, scores, routes in zip(captured.tokens, captured.logprobs, captured.expert_routes, strict=True):
            tokens = hax.named(jnp.asarray([prompt + generated]), ("batch", "position"))
            valid = hax.named(routes.valid[None], tokens.axes)
            replay = model.prepare_route_replay(jnp.asarray(routes.expert_ids[:, None]), valid)
            loss, _ = model.next_token_loss_and_metrics(
                LmExample(tokens, hax.ones(tokens.axes)), route_replay=replay, reduction=None
            )
            np.testing.assert_array_equal(routes.valid, [True] * (len(prompt) + len(generated) - 1) + [False])
            np.testing.assert_allclose(scores, -loss.array[0, len(prompt) - 1 : -1], atol=1e-5, rtol=0)
