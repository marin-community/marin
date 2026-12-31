# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import replace

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import levanter.inference.engine as engine_module
from levanter.inference.engine import InferenceEngine, InferenceEngineConfig, Request
from levanter.inference.jit_scheduler import FinishReason, SeqDecodingParams
from levanter.inference.page_table import PageBatchInfo, PageTableSpec
from levanter.inference.utils import INVALID
from levanter.models.apertus import ApertusConfig
from levanter.models.llama import LlamaConfig
from levanter.utils.mesh import create_mesh_from_axis_specs


def test_auto_page_sizing_uses_explicit_axis_resources(monkeypatch, fixed_token_model):
    # Device memory statistics are an accelerator I/O boundary. Supply a deterministic ample
    # budget so this test reaches the useful page-capacity bound on any host.
    monkeypatch.setattr(engine_module, "estimated_free_device_memory", lambda _device: 100.0)
    mesh = create_mesh_from_axis_specs(ici_axes={"model": jax.device_count()}, dcn_axes={})

    with hax.partitioning.set_mesh(mesh):
        service = InferenceEngine.from_model_with_config(
            model=fixed_token_model(vocab_size=10, token_id=3),  # type: ignore
            tokenizer=None,
            config=InferenceEngineConfig(
                max_seq_len=32,
                max_seqs=8,
                page_size=8,
                compute_dtype=jnp.float32,
                max_queued_tokens=64,
                max_seqs_in_prefill=4,
            ),
            axis_resources={"kv_head": "model"},
        )

    assert service.config.max_pages is not None
    assert service.config.max_pages == service.config.max_seqs * service.config.max_pages_per_seq


@pytest.mark.parametrize("max_rounds", [6, 32])
def test_generate_decodes_through_short_context_limit(max_rounds, fixed_token_model):
    mesh = create_mesh_from_axis_specs(ici_axes={"model": jax.device_count()}, dcn_axes={})
    with hax.partitioning.set_mesh(mesh):
        engine = InferenceEngine.from_model_with_config(
            model=fixed_token_model(vocab_size=10, token_id=3),  # type: ignore
            tokenizer=None,
            config=InferenceEngineConfig(
                max_seq_len=10,
                max_pages=4,
                page_size=4,
                max_rounds=max_rounds,
                max_seqs=2,
                max_seqs_in_prefill=2,
                max_queued_tokens=4,
                max_prefill_size=4,
            ),
        )
        params = SeqDecodingParams.default()
        result = engine.generate([Request([1], request_id=0, decode_params=params, n_generations=1)])
    assert result.tokens == [[3] * 9]


def test_generate_commits_stopped_and_live_decode_rows(fixed_token_model):
    vocab_size, preferred_token = 10, 7
    engine = InferenceEngine.from_model_with_config(
        model=fixed_token_model(vocab_size=vocab_size, token_id=preferred_token),  # type: ignore
        tokenizer=None,
        config=InferenceEngineConfig(
            max_seq_len=32,
            max_pages=64,
            max_seqs=8,
            page_size=8,
            compute_dtype=jnp.float32,
            max_queued_tokens=64,
            max_seqs_in_prefill=4,
        ),
    )
    params = SeqDecodingParams.default()
    stop = hax.named(jnp.array([[preferred_token] * 2], dtype=jnp.int32), ("stop_seq", "position"))
    result = engine.generate(
        [
            Request([1, 2], 0, replace(params, stop_tokens=stop), 1),
            Request([1], 1, replace(params, max_num_tokens=jnp.int32(4)), 1),
        ]
    )

    assert result.tokens == [[preferred_token] * 2, [preferred_token] * 3]
    assert result.finish_reasons == [FinishReason.STOP, FinishReason.LENGTH]
    assert result.total_generated == 5
    assert result.logprobs is not None
    score = 1 - math.log(math.e + vocab_size - 1)
    for tokens, scores in zip(result.tokens, result.logprobs, strict=True):
        assert scores == pytest.approx([score] * len(tokens))


@pytest.mark.parametrize("config_type", [LlamaConfig, ApertusConfig], ids=["llama", "apertus"])
def test_paged_decode_projects_selected_rows_and_keeps_the_full_cache(config_type):
    config = config_type(max_seq_len=8, hidden_dim=16, intermediate_dim=32, num_layers=1, num_heads=2, num_kv_heads=2)
    spec = PageTableSpec(num_pages=2, page_size=4, max_seqs=1)
    input_ids = hax.named(jnp.array([2, 3, 4, 5]), "position")
    positions = hax.arange(input_ids.resolve_axis("position"))
    logit_positions = hax.named(jnp.array([3, 1, 3]), "sample")
    batch = PageBatchInfo(
        slot_ids=hax.named(jnp.array([0]), "seq"),
        page_indices=hax.named(jnp.array([[1]]), ("seq", "page")),
        seq_lens=hax.named(jnp.array([4]), "seq"),
        cu_q_lens=hax.named(jnp.array([0, 4]), "seq"),
        num_seqs=jnp.int32(1),
        new_token_dests=positions + spec.page_size,
        page_size=spec.page_size,
    )
    mesh = create_mesh_from_axis_specs(ici_axes={"model": jax.device_count()}, dcn_axes={})
    with hax.partitioning.set_mesh(mesh):
        model = config.model_type.init(hax.Axis("vocab", 32), config, key=jax.random.key(0))
        cache = model.initial_cache(spec, dtype=jnp.float32)
        decode = eqx.filter_jit(model.decode)
        full, full_cache = decode(input_ids, cache, batch, positions)
        selected, selected_cache = decode(input_ids, cache, batch, positions, logit_positions=logit_positions)

    assert selected.axes == (*logit_positions.axes, model.Vocab)
    expected = np.asarray(full.array)[np.asarray(logit_positions.array)]
    np.testing.assert_allclose(selected.array, expected, atol=1e-5, rtol=1e-5)
    for full_pages, selected_pages in zip(jax.tree.leaves(full_cache), jax.tree.leaves(selected_cache), strict=True):
        np.testing.assert_array_equal(full_pages, selected_pages)


def test_generate_admits_waiting_requests_with_reused_pages(fixed_token_model):
    output_lengths = (1, 5, 2, 4, 3)
    mesh = create_mesh_from_axis_specs(ici_axes={"model": jax.device_count()}, dcn_axes={})
    with hax.partitioning.set_mesh(mesh):
        engine = InferenceEngine.from_model_with_config(
            model=fixed_token_model(vocab_size=10, token_id=3),  # type: ignore
            tokenizer=None,
            config=InferenceEngineConfig(
                max_seq_len=8,
                max_pages=4,
                page_size=4,
                max_rounds=2,
                max_seqs=2,
                max_seqs_in_prefill=1,
                max_queued_tokens=4,
                max_prefill_size=4,
            ),
        )
        stops = hax.named(jnp.array([[INVALID, 3], [4, 5]]), ("stop_seq", "position"))
        requests = [
            Request(
                [1, 2, 4],
                request_id=i,
                decode_params=replace(
                    SeqDecodingParams.default(),
                    max_num_tokens=jnp.asarray(3 + length),
                    stop_tokens=stops if i == 0 else None,
                ),
                n_generations=2 if i == 0 else 1,
            )
            for i, length in enumerate(output_lengths)
        ]
        result = engine.generate(requests)

    assert result.tokens == [[3], *[[3] * length for length in output_lengths]]
    assert result.finish_reasons == [FinishReason.STOP, FinishReason.STOP, *[FinishReason.LENGTH] * 4]
    assert result.total_generated == 1 + sum(output_lengths)


def test_generate_reports_eos_at_the_token_limit(local_gpt2_tokenizer, fixed_token_model):
    eos = local_gpt2_tokenizer.eos_token_id
    assert eos is not None
    engine = InferenceEngine.from_model_with_config(
        model=fixed_token_model(vocab_size=len(local_gpt2_tokenizer), token_id=eos),  # type: ignore
        tokenizer=local_gpt2_tokenizer,
        config=InferenceEngineConfig(
            max_seq_len=4,
            max_pages=2,
            page_size=4,
            max_seqs=1,
            max_seqs_in_prefill=1,
            max_queued_tokens=4,
        ),
    )
    params = replace(SeqDecodingParams.default(), max_num_tokens=jnp.array(2))
    result = engine.generate([Request([1], request_id=0, decode_params=params, n_generations=1)])

    assert result.tokens == [[eos]]
    assert result.finish_reasons == [FinishReason.STOP]


def test_generate_waits_for_kv_pages_when_a_slot_is_free(fixed_token_model):
    mesh = create_mesh_from_axis_specs(ici_axes={"model": jax.device_count()}, dcn_axes={})
    with hax.partitioning.set_mesh(mesh):
        engine = InferenceEngine.from_model_with_config(
            model=fixed_token_model(vocab_size=10, token_id=3),  # type: ignore
            tokenizer=None,
            config=InferenceEngineConfig(
                max_seq_len=8,
                max_pages=3,
                page_size=4,
                max_rounds=1,
                max_seqs=2,
                max_seqs_in_prefill=2,
                max_queued_tokens=4,
                max_prefill_size=6,
            ),
        )
        requests = [
            Request(
                prompt,
                request_id=i,
                decode_params=replace(SeqDecodingParams.default(), max_num_tokens=jnp.asarray(len(prompt) + length)),
                n_generations=1,
            )
            for i, (prompt, length) in enumerate([([1, 2, 4, 5, 6], 3), ([1], 1), ([1, 2, 4, 5, 6], 1)])
        ]
        result = engine.generate(requests)

    assert result.tokens == [[3, 3, 3], [3], [3]]


def test_generate_reserves_pages_needed_during_decode(fixed_token_model):
    mesh = create_mesh_from_axis_specs(ici_axes={"model": jax.device_count()}, dcn_axes={})
    with hax.partitioning.set_mesh(mesh):
        engine = InferenceEngine.from_model_with_config(
            model=fixed_token_model(vocab_size=10, token_id=3),  # type: ignore
            tokenizer=None,
            config=InferenceEngineConfig(
                max_seq_len=8,
                max_pages=3,
                page_size=4,
                max_rounds=1,
                max_seqs=2,
                max_seqs_in_prefill=2,
                max_queued_tokens=4,
                max_prefill_size=6,
            ),
        )
        params = replace(SeqDecodingParams.default(), max_num_tokens=jnp.int32(8))
        requests = [Request([1, 2, 4], request_id=i, decode_params=params, n_generations=1) for i in range(2)]
        result = engine.generate(requests)

    assert result.tokens == [[3] * 5, [3] * 5]


def test_generate_reuses_kv_reservation_when_one_choice_stops(monkeypatch, fixed_token_model):
    class EarlyStopCloneModel(fixed_token_model):
        def decode(self, input_ids, kv_cache, batch_info, pos_ids, *, logit_positions=None):
            if logit_positions is not None:
                input_ids = input_ids["position", logit_positions]
            # Only the prompt's final token offers a choice between continuing and stopping.
            logits = jnp.where(
                input_ids.array[..., None] == 2,
                jnp.array([0.0, 0.0, -jnp.inf]),
                jnp.array([0.0, -jnp.inf, -jnp.inf]),
            )
            return hax.named(logits, (*input_ids.axes, self.Vocab)), kv_cache

    run_prefill = engine_module._run_prefill
    compiled_prefill = None

    def run_same_prefill(state, model, sampler, work, max_seqs_in_prefill):
        nonlocal compiled_prefill
        if compiled_prefill is None:
            compiled_prefill = run_prefill.lower(state, model, sampler, work, max_seqs_in_prefill).compile()
        return compiled_prefill(state, model, sampler, work)

    # The first prefill has two choices. The waiting request has one choice and
    # must run through the same executable when the early stop frees KV pages.
    monkeypatch.setattr(engine_module, "_run_prefill", run_same_prefill)
    mesh = create_mesh_from_axis_specs(ici_axes={"model": jax.device_count()}, dcn_axes={})
    with hax.partitioning.set_mesh(mesh):
        engine = InferenceEngine.from_model_with_config(
            model=EarlyStopCloneModel(vocab_size=3, token_id=0),  # type: ignore
            tokenizer=None,
            config=InferenceEngineConfig(
                max_seq_len=8,
                max_pages=4,
                page_size=4,
                max_rounds=1,
                max_seqs=2,
                max_seqs_in_prefill=2,
                max_queued_tokens=4,
                max_prefill_size=8,
            ),
        )
        params = replace(SeqDecodingParams.default(), max_num_tokens=jnp.int32(8))
        cloned_params = replace(
            params,
            temperature=jnp.float32(1),
            stop_tokens=hax.named(jnp.array([[1]], dtype=jnp.int32), ("stop_seq", "position")),
        )
        requests = [
            Request([0, 0, 0, 2], request_id=0, decode_params=cloned_params, n_generations=2),
            Request([0, 0, 0, 0], request_id=1, decode_params=params, n_generations=1),
        ]
        rounds = []
        result = engine.generate(requests, step_callback=rounds.append)

    assert result.tokens == [[1], [0] * 4, [0] * 4]
    assert result.finish_reasons == [FinishReason.STOP, FinishReason.LENGTH, FinishReason.LENGTH]
    assert rounds == [0, 1, 2]
