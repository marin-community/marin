# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from levanter.policy import ClippedPolicyConfig, clipped_policy_loss
from levanter.policy_model import (
    PolicyBatch,
    pack_policy_batch,
    policy_model_loss,
    prepare_policy_route_replay,
    response_logprobs,
)
from levanter.grug.sharding import compact_grug_mesh
from levanter.layers.attention import AttentionBackend, AttentionMask
from levanter.models.llama import LlamaConfig
from levanter.models.qwen import QwenConfig
from levanter.models.snowball import SnowballConfig, SnowballLMHeadModel
from levanter.testing.devices import use_cpu_devices
from levanter.testing.policy_reference import full_softmax_response_logprobs


@pytest.fixture(params=[LlamaConfig, QwenConfig])
def model_batch(request):
    config = request.param(
        max_seq_len=8,
        hidden_dim=16,
        intermediate_dim=32,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        attn_backend=AttentionBackend.VANILLA,
    )
    model = config.build(hax.Axis("vocab", 32), key=jax.random.PRNGKey(0))
    B, S, T = hax.Axis("batch", 2 * len(jax.devices())), hax.Axis("position", 8), hax.Axis("response", 3)
    tokens = np.tile([[3, 4, 5, 6, 7, 8, 9, 10], [0, 0, 3, 4, 5, 8, 9, 0]], (len(jax.devices()), 1))
    mask = np.tile([[1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1, 0]], (len(jax.devices()), 1))
    response_mask = hax.named(mask[:, -3:].astype(np.float32), (B, T))
    weights = response_mask / response_mask.sum(T) / B.size
    batch = PolicyBatch(
        tokens=hax.named(tokens, (B, S)),
        attention_mask=hax.named(mask, (B, S)),
        position_ids=hax.named(np.maximum(mask.cumsum(-1) - 1, 0), (B, S)),
        response_mask=response_mask,
        advantages=response_mask,
        policy_weights=weights,
        kl_weights=weights,
        old_logprobs=hax.full((B, T), -3.5),
        reference_logprobs=None,
    )
    # Compare blocked and full projections with the same FP32 multiplication policy.
    with jax.default_matmul_precision("float32"):
        yield model, batch


@pytest.mark.parametrize("block_size", [8, 64])
def test_response_scores_match_full_softmax_and_unpadded_context(model_batch, block_size):
    model, batch = model_batch
    actual = eqx.filter_jit(response_logprobs)(model, batch, block_size=block_size)
    np.testing.assert_allclose(actual.array, full_softmax_response_logprobs(model, batch).array, atol=1e-5, rtol=1e-5)
    # Remove left padding from the second trajectory. Its response stays at
    # the end and real tokens keep the same explicit rotary positions.
    row = jax.tree_util.tree_map(
        lambda x: x["batch", hax.ds(1, 1)] if isinstance(x, hax.NamedArray) else x,
        batch,
        is_leaf=lambda x: isinstance(x, hax.NamedArray),
    )
    unpadded = dataclasses.replace(
        row,
        tokens=row.tokens["position", hax.ds(2, 6)],
        attention_mask=row.attention_mask["position", hax.ds(2, 6)],
        position_ids=row.position_ids["position", hax.ds(2, 6)],
    )
    without_padding = eqx.filter_jit(response_logprobs)(model, unpadded, block_size=block_size)
    np.testing.assert_allclose(actual.array[1, :2], without_padding.array[0, :2], atol=1e-5, rtol=1e-5)


def test_policy_model_value_and_gradients_match_full_softmax(model_batch):
    model, batch = model_batch
    old = response_logprobs(model, batch, block_size=8)
    batch = dataclasses.replace(batch, old_logprobs=old)
    config = ClippedPolicyConfig(0.2, 0.2, 0.0)

    def fused_loss(model):
        return policy_model_loss(
            model, batch, key=jax.random.PRNGKey(9), config=config, accumulation_steps=1, block_size=8
        )[0]

    def reference_loss(model):
        return clipped_policy_loss(
            full_softmax_response_logprobs(model, batch),
            batch.old_logprobs,
            None,
            batch.advantages,
            batch.policy_weights,
            batch.kl_weights,
            config=config,
            accumulation_steps=1,
        )[0]

    actual, gradient = eqx.filter_jit(eqx.filter_value_and_grad(fused_loss))(model)
    expected, expected_gradient = eqx.filter_jit(eqx.filter_value_and_grad(reference_loss))(model)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
    for observed, reference in zip(
        jax.tree_util.tree_leaves(gradient), jax.tree_util.tree_leaves(expected_gradient), strict=True
    ):
        np.testing.assert_allclose(observed, reference, atol=1e-6, rtol=1e-5)
    assert max(float(jnp.max(jnp.abs(g))) for g in jax.tree_util.tree_leaves(gradient)) > 1e-3


@pytest.mark.parametrize("with_reference", [False, True])
def test_packed_response_scores_preserve_context_positions_and_objectives(model_batch, with_reference):
    model, batch = model_batch
    batch = dataclasses.replace(
        batch, reference_logprobs=hax.full(batch.response_mask.axes, -3.2) if with_reference else None
    )
    packed = pack_policy_batch(batch, sequence_length=13, pad_token_id=0, batch_size_multiple=2, minimum_rows=3)
    expected_rows = ((max(3, len(jax.devices())) + 1) // 2) * 2
    assert packed.tokens.array.shape == (expected_rows, 13)
    assert packed.response_mask.array.shape == (expected_rows, 12)
    assert packed.segment_ids is not None
    source_active = np.asarray(batch.response_mask.array) > 0
    packed_active = np.asarray(packed.response_mask.array) > 0
    original_scores = eqx.filter_jit(response_logprobs)(model, batch, block_size=8)
    packed_scores = eqx.filter_jit(response_logprobs)(model, packed, block_size=8)
    np.testing.assert_allclose(
        packed_scores.array[packed_active], original_scores.array[source_active], atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        packed_scores.array, full_softmax_response_logprobs(model, packed).array, atol=1e-5, rtol=1e-5
    )
    response_names = ("response_mask", "advantages", "policy_weights", "kl_weights", "old_logprobs")
    if with_reference:
        response_names += ("reference_logprobs",)
    else:
        assert packed.reference_logprobs is None
    for name in response_names:
        np.testing.assert_array_equal(
            np.asarray(getattr(packed, name).array)[packed_active],
            np.asarray(getattr(batch, name).array)[source_active],
        )
    segments = np.asarray(packed.segment_ids.array)
    for document in range(batch.tokens.axis_size("batch")):
        locations = segments == document
        valid = np.asarray(batch.attention_mask.array[document]) > 0
        np.testing.assert_array_equal(np.asarray(packed.tokens.array)[locations], batch.tokens.array[document][valid])
        np.testing.assert_array_equal(
            np.asarray(packed.position_ids.array)[locations], batch.position_ids.array[document][valid]
        )
    boundary = (segments[:, 1:] != segments[:, :-1]) | (segments[:, 1:] < 0)
    for name in ("response_mask", "policy_weights", "kl_weights"):
        assert np.all(np.asarray(getattr(packed, name).array)[boundary] == 0)
    if expected_rows > len(jax.devices()):
        assert np.all(segments[len(jax.devices()) :] == -1)
    with pytest.raises(ValueError, match="exceeds"):
        pack_policy_batch(batch, sequence_length=7, pad_token_id=0)
    with pytest.raises(ValueError, match="unpacked trajectories"):
        pack_policy_batch(packed, sequence_length=13, pad_token_id=0)


@pytest.mark.parametrize("with_reference", [False, True])
def test_packed_policy_value_and_gradients_match_unpacked_full_softmax(model_batch, with_reference):
    model, batch = model_batch
    old = full_softmax_response_logprobs(model, batch)
    Batch = batch.tokens.resolve_axis("batch")
    signs = hax.named(jnp.where(jnp.arange(Batch.size) % 2 == 0, 0.7, -1.2), Batch)
    batch = dataclasses.replace(
        batch,
        advantages=batch.response_mask * signs,
        old_logprobs=old + 0.03,
        reference_logprobs=old - 0.2 if with_reference else None,
    )
    packed = pack_policy_batch(batch, sequence_length=13, pad_token_id=0)
    config = ClippedPolicyConfig(0.2, 0.2, 0.15 if with_reference else 0.0)

    def packed_loss(model):
        return policy_model_loss(model, packed, key=None, config=config, accumulation_steps=1, block_size=8)[0]

    def reference_loss(model):
        return clipped_policy_loss(
            full_softmax_response_logprobs(model, batch),
            batch.old_logprobs,
            batch.reference_logprobs,
            batch.advantages,
            batch.policy_weights,
            batch.kl_weights,
            config=config,
            accumulation_steps=1,
        )[0]

    actual, gradient = eqx.filter_jit(eqx.filter_value_and_grad(packed_loss))(model)
    expected, expected_gradient = eqx.filter_jit(eqx.filter_value_and_grad(reference_loss))(model)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
    for observed, reference in zip(jax.tree.leaves(gradient), jax.tree.leaves(expected_gradient), strict=True):
        np.testing.assert_allclose(observed, reference, atol=1e-6, rtol=1e-5)
    assert max(float(jnp.max(jnp.abs(g))) for g in jax.tree.leaves(gradient)) > 1e-3


def test_packed_snowball_scores_use_the_same_captured_expert_ids():
    cfg = SnowballConfig(
        vocab_size=32,
        hidden_dim=16,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        num_experts=4,
        num_experts_per_token=1,
        head_dim=8,
        max_seq_len=16,
        initializer_std=0.12,
        sliding_window=4,
        attention_implementation="reference",
    )
    B, S, R = hax.Axis("batch", 2), hax.Axis("position", 8), hax.Axis("response", 2)
    tokens = hax.named(jnp.asarray([[0, 1, 2, 3, 4, 5, 6, 7], [0, 0, 0, 2, 1, 7, 9, 12]]), (B, S))
    attended = hax.named(jnp.asarray([[0, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 1, 1]]), (B, S))
    route_valid = attended.astype(bool).at[S, -1].set(False)
    # Supply recorded routes that don't follow the live router. The final targets have no predictor forward.
    row, position, layer = jnp.indices((B.size, S.size, cfg.num_layers))
    expert = (row + position + 2 * layer) % cfg.num_experts
    forced = hax.named(expert[..., None], (B, S, hax.Axis("layer", cfg.num_layers), hax.Axis("top_k", 1)))
    active = hax.ones((B, R), dtype=jnp.float32)
    with use_cpu_devices(1), jax.set_mesh(compact_grug_mesh()):
        model = SnowballLMHeadModel.init(hax.Axis("vocab", 32), cfg, key=jax.random.key(15))
        routes = prepare_policy_route_replay(model, tokens, forced, route_valid)
        batch = PolicyBatch(
            tokens=tokens,
            attention_mask=attended,
            position_ids=hax.maximum(hax.cumsum(attended, S) - 1, 0),
            response_mask=active,
            advantages=active,
            policy_weights=active / 4,
            kl_weights=active / 4,
            old_logprobs=hax.zeros((B, R)),
            reference_logprobs=None,
            route_replay=routes,
        )
        packed = pack_policy_batch(batch, sequence_length=13, pad_token_id=0)
        score = eqx.filter_jit(response_logprobs)
        original = np.asarray(score(model, batch, block_size=8).array)
        natural = np.asarray(score(model, dataclasses.replace(batch, route_replay=None), block_size=8).array)
        packed_scores = np.asarray(score(model, packed, block_size=8).array)
        assert not np.allclose(natural, original, atol=1e-5, rtol=0)
        np.testing.assert_allclose(
            packed_scores[np.asarray(packed.response_mask.array, dtype=bool)], original.ravel(), atol=1e-5, rtol=0
        )

        # Preserve live routing for the real prompt prefix even when only predictors were captured.
        _, live_ids = eqx.filter_jit(model.activations_with_routes)(
            tokens, AttentionMask.causal().with_segment_ids(attended)
        )
        recorded = (hax.arange(S) >= S.size - R.size - 1).broadcast_to((B, S)) & route_valid
        partial = prepare_policy_route_replay(model, tokens, hax.named(live_ids, ("layer", B, S, "top_k")), recorded)
        partial_batch = dataclasses.replace(batch, route_replay=partial)
        partial_packed = pack_policy_batch(partial_batch, sequence_length=13, pad_token_id=0)
        np.testing.assert_allclose(score(model, partial_batch, block_size=8).array, natural, atol=1e-5, rtol=0)
        packed_scores = np.asarray(score(model, partial_packed, block_size=8).array)
        np.testing.assert_allclose(
            packed_scores[np.asarray(partial_packed.response_mask.array, dtype=bool)],
            natural.ravel(),
            atol=1e-5,
            rtol=0,
        )
