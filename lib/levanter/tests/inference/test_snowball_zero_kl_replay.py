# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from levanter.data.text.examples import LmExample
from levanter.grug.sharding import compact_grug_mesh
from levanter.inference.engine import InferenceEngine, InferenceEngineConfig, Request
from levanter.inference.jit_scheduler import SeqDecodingParams
from levanter.layers.attention import AttentionMask
from levanter.layers.kv_cache import StackedKvPageCache
from levanter.layers.sampler import LogprobMode
from levanter.main.train_lm import preserve_hf_runtime_settings
from levanter.models.snowball import SnowballConfig, SnowballLMHeadModel, _fixed_suffix_positions
from levanter.testing.devices import use_cpu_devices


def _strict_config() -> SnowballConfig:
    return SnowballConfig(
        vocab_size=23,
        hidden_dim=128,
        intermediate_dim=32,
        shared_expert_intermediate_dim=32,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        num_experts=2,
        num_experts_per_token=1,
        max_seq_len=256,
        sliding_window=128,
    ).with_zero_kl_replay()


def _engine_config() -> InferenceEngineConfig:
    return InferenceEngineConfig(
        max_seq_len=256,
        max_seqs=4,
        max_pages=8,
        max_seqs_in_prefill=4,
        max_prefill_size=1024,
        max_queued_tokens=4,
        max_tokens_per_round=4,
        max_rounds=4,
        page_size=128,
        compute_dtype=jnp.bfloat16,
        logprob_mode=LogprobMode.POLICY,
    )


def test_fixed_suffix_positions_reject_an_in_range_query_from_the_previous_page():
    # Two prefill rows cross a page, then a different request decodes position 128.
    lengths = jnp.array([129, 129, -1, -1])
    offsets = jnp.array([0, 2, 3, 3, 3])
    used = jnp.array([True, True, False, False])
    sequences, valid = _fixed_suffix_positions(lengths, offsets, used, jnp.array([127, 128, 0, -1]))
    np.testing.assert_array_equal(sequences[:3], [0, 0, 1])
    np.testing.assert_array_equal(valid, [True, True, False, False])


def test_strict_replay_rejects_mixed_norms_and_an_undersized_mesh():
    cfg = _strict_config()
    with use_cpu_devices(1), jax.set_mesh(compact_grug_mesh()):
        model = SnowballLMHeadModel.init(hax.Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(19))
        with pytest.raises(ValueError, match="RMSNorm"):
            model.with_rmsnorm("reference")
        with pytest.raises(ValueError, match="four-device explicit data mesh"):
            InferenceEngine.from_model_with_config(model, tokenizer=None, config=_engine_config())
        with pytest.raises(ValueError, match="four-device explicit data mesh"):
            model.activations(hax.zeros((hax.Axis("position", 256),), dtype=jnp.int32), AttentionMask.causal())


def test_reloaded_strict_profile_allocates_replicated_kv_and_requires_policy_scores():
    requested = _strict_config()
    reloaded = SnowballConfig.from_hf_config(requested.to_hf_config(requested.vocab_size))
    cfg = preserve_hf_runtime_settings(reloaded, requested)
    assert isinstance(cfg, SnowballConfig)
    with use_cpu_devices(4), jax.set_mesh(compact_grug_mesh()):
        model = SnowballLMHeadModel.init(hax.Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(19))
        config = _engine_config()
        with pytest.raises(ValueError, match="raw policy"):
            InferenceEngine.from_model_with_config(
                model, tokenizer=None, config=dataclasses.replace(config, logprob_mode=LogprobMode.BEHAVIOR)
            )
        with pytest.raises(ValueError, match="BF16 serving KV"):
            InferenceEngine.from_model_with_config(
                model, tokenizer=None, config=dataclasses.replace(config, compute_dtype=jnp.float32)
            )
        engine = InferenceEngine.from_model_with_config(model, tokenizer=None, config=config)
        cache = engine.gen_state.cache
        assert isinstance(cache, StackedKvPageCache)
        pages = cache.kv_pages.array
        assert pages.shape == (1, 8, 128, 2, 128)
        assert pages.dtype == jnp.bfloat16
        assert pages.sharding.is_fully_replicated


@pytest.mark.tpu
@pytest.mark.timeout(300)
def test_snowball_strict_zero_kl_replays_all_served_policy_scores():
    if (
        jax.default_backend() != "tpu"
        or jax.device_count() != 4
        or jax.local_device_count() != 4
        or jax.devices()[0].device_kind != "TPU v4"
    ):
        pytest.skip("The zero-KL fixture requires one four-chip TPUv4 host")
    cfg = _strict_config()
    rng = np.random.default_rng(91)
    n_generated = 8
    prompts = [rng.integers(1, cfg.vocab_size, size=length).tolist() for length in (124, 128, 129, 131)]
    request_params = SeqDecodingParams.default()
    requests = [
        Request(
            prompt_tokens=prompt,
            request_id=index,
            decode_params=dataclasses.replace(
                request_params,
                key=jax.random.PRNGKey(index),
                temperature=jnp.float32(0.7),
                top_p=jnp.float32(0.8),
                max_num_tokens=jnp.int32(len(prompt) + n_generated),
            ),
            n_generations=1,
        )
        for index, prompt in enumerate(prompts)
    ]
    with jax.set_mesh(compact_grug_mesh()), jax.default_matmul_precision("default"):
        model = SnowballLMHeadModel.init(hax.Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(19))
        engine = InferenceEngine.from_model_with_config(
            model,
            tokenizer=None,
            config=_engine_config(),
        )
        result = engine.generate(requests)
        assert result.logprobs is not None
        tokens = np.zeros((4, 256), dtype=np.int32)
        for row, (prompt, generated) in enumerate(zip(prompts, result.tokens, strict=True)):
            assert len(generated) == n_generated
            full = prompt + generated
            tokens[row, : len(full)] = full

        @jax.jit
        def replay_scores(current, tokens):
            example = LmExample(tokens=tokens, loss_weight=jnp.ones_like(tokens, dtype=jnp.float32))
            return -current.compute_next_token_loss(example, reduction=None)

        scores = np.asarray(replay_scores(model, jnp.asarray(tokens)))

    for row, (prompt, generated, served) in enumerate(zip(prompts, result.tokens, result.logprobs, strict=True)):
        positions = np.arange(len(prompt) - 1, len(prompt) + len(generated) - 1)
        assert np.all(np.isfinite(served))
        np.testing.assert_array_equal(
            scores[row, positions].view(np.uint32), np.asarray(served, np.float32).view(np.uint32)
        )
