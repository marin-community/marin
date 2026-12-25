# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import math
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask, _fa4_cute
from levanter.grug.grug_moe import MOE_SKIPPED_PADDING_ASSIGNMENTS_METRIC, MOE_VALID_ASSIGNMENTS_METRIC
from levanter.testing.devices import use_test_devices
from levanter.testing.fa4 import dense_fa4_forward

from experiments.grug.moe_hero_ep import model
from experiments.grug.moe_hero_ep.grugmuon_hero import (
    _newtonschulz_padded_stack_sharded,
    _zeropower_via_newtonschulz_local,
)


def _mesh(devices, *, context, expert):
    return Mesh(
        np.asarray(devices).reshape(1, 1, expert, context, 1),
        ("replica_dcn", "data", "expert", "context", "model"),
        axis_types=(AxisType.Explicit,) * 5,
    )


def _tiny_config(**overrides):
    fields = dict(
        vocab_size=128,
        hidden_dim=32,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_shared_experts=1,
        num_experts=4,
        num_experts_per_token=2,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        local_kv_heads=2,
        global_kv_heads=2,
        head_dim=8,
        max_seq_len=8,
        sliding_window=4,
        global_every=2,
        capacity_factor=4.0,
        initializer_std=0.5 / math.sqrt(32),
        qk_mult=1.3,
        attention_implementation="reference",
        moe_implementation="fixed_all_to_all",
    )
    return model.GrugModelConfig(**(fields | overrides))


@pytest.mark.multidevice
def test_context_parallel_logits_match_unsharded_sequence():
    # The MLPs flatten each device's own (rows, sequence shard) block, so under context parallelism
    # the experts see tokens in a different order. With capacity for every token nothing drops, and
    # the logits must equal the unsharded-sequence run on the same parameters.
    with use_test_devices(4) as devices:
        config = _tiny_config()
        tokens = np.random.default_rng(0).integers(0, config.vocab_size, size=(4, 8), dtype=np.int32)
        logits = {}
        for context, expert in [(1, 4), (2, 2)]:
            with jax.set_mesh(_mesh(devices, context=context, expert=expert)):
                transformer = model.Transformer.init(config, key=jax.random.key(0))
                logits[context] = np.asarray(jax.jit(lambda m, ids: m.logits(ids))(transformer, jnp.asarray(tokens)))
        np.testing.assert_allclose(logits[2], logits[1], rtol=1e-5, atol=1e-5)


@pytest.mark.multidevice
def test_log_scaling_context_parallel_logits_match_unsharded_sequence():
    # The per-row scale reads global key positions. A scale built from each shard's local positions
    # would leave CP4's later shards below the floor and diverge from CP1.
    with use_test_devices(4) as devices:
        config = _tiny_config(
            max_seq_len=16, capacity_factor=8.0, log_scaling_n_floor=4, log_scaling_alpha=0.1, log_scaling_power=1.0
        )
        tokens = np.random.default_rng(0).integers(0, config.vocab_size, size=(4, 16), dtype=np.int32)
        # One row is unpacked, and the rest carry a document boundary or padding off a shard boundary.
        segment_ids = np.zeros((4, 16), dtype=np.int32)
        segment_ids[1, 3:] = 1
        segment_ids[2, 10:] = 1
        segment_ids[3, 13:] = -1
        mask = AttentionMask.causal().with_segment_ids(jnp.asarray(segment_ids))

        def logits(cfg, context, expert):
            with jax.set_mesh(_mesh(devices, context=context, expert=expert)):
                transformer = model.Transformer.init(cfg, key=jax.random.key(0))
                return np.asarray(jax.jit(lambda m, ids: m.logits(ids, mask))(transformer, jnp.asarray(tokens)))

        cp4 = logits(config, context=4, expert=1)
        cp1 = logits(config, context=1, expert=4)
        off = logits(
            dataclasses.replace(config, log_scaling_n_floor=None, log_scaling_alpha=None, log_scaling_power=None),
            context=4,
            expert=1,
        )

    np.testing.assert_allclose(cp4, cp1, rtol=1e-5, atol=1e-5)
    assert np.max(np.abs(cp4 - off)) > 1e-3


@pytest.mark.multidevice
def test_context_halo_matches_full_exchange_through_hero_scan(monkeypatch):
    # Exercise both scanned layers and the real collectives on CPU, substituting
    # dense attention for the GPU kernel and bypassing its hardware check.
    monkeypatch.setattr(_fa4_cute, "fa4_cute_attention_forward", dense_fa4_forward)
    monkeypatch.setattr(
        _fa4_cute,
        "gpu_fa4_cute_attention",
        partial(_fa4_cute._gpu_fa4_cute_attention, kernel_config=_fa4_cute.sm100_flash4_cute_kernel_config()),
    )
    with use_test_devices(4) as devices, jax.set_mesh(_mesh(devices, context=4, expert=1)):
        config = _tiny_config(max_seq_len=16, attention_implementation="gpu_fa4_cute")
        transformer = model.Transformer.init(config, key=jax.random.key(0))
        tokens = jax.random.randint(jax.random.key(1), (2, 16), 0, config.vocab_size)
        weights = jax.random.normal(jax.random.key(2), (2, 16, config.vocab_size))

        @eqx.filter_jit
        @eqx.filter_value_and_grad(has_aux=True)
        def project(network, mask):
            logits = network.logits(tokens, mask)
            return jnp.mean(logits * weights), logits

        # Six-token documents cross shard boundaries. One longer document
        # forces the whole batch to gather for the global layer only.
        packed = jnp.arange(16) // 6
        for row in (packed, jnp.zeros_like(packed)):
            mask = AttentionMask.causal().with_segment_ids(jnp.stack([packed, row]))
            (_, expected), expected_grad = project(transformer, mask)
            (_, actual), actual_grad = project(transformer, mask.with_context_halo(6))
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
            for got, want in zip(jax.tree.leaves(actual_grad), jax.tree.leaves(expected_grad), strict=True):
                np.testing.assert_allclose(got, want, atol=1e-5, rtol=1e-5)


@pytest.mark.multidevice
def test_captured_routes_match_native_expert_selection_and_live_gate_gradients():
    # Make each token its own document so we can assemble an independent reference from
    # two native forwards. Biases force the choices but never enter the combine weights.
    cfg = _tiny_config(latent_dim=16, report_capacity_overflow=True)
    rng = np.random.default_rng(72)
    ids = rng.integers(0, cfg.vocab_size, size=(4, 8), dtype=np.int32)
    complete = rng.random(ids.shape) > 0.5
    routes = np.zeros((*ids.shape, cfg.num_layers, cfg.num_experts_per_token), dtype=np.uint16)
    routes[complete] = [[2, 3], [0, 1]]
    # A missing capture in just one layer disables replay in *every* layer at that token.
    routes[~complete, 0, :] = [2, 3]
    routes[:, 0] = 0
    complete[:, 0] = False
    model.validate_replay_experts(routes, cfg)

    with use_test_devices(4) as devices, jax.set_mesh(_mesh(devices, context=2, expert=2)):
        tokens = jnp.asarray(ids)
        mask = AttentionMask.causal().with_segment_ids(jnp.broadcast_to(jnp.arange(ids.shape[1]), ids.shape))
        cotangent = jnp.asarray(rng.normal(size=(*ids.shape, cfg.hidden_dim)), dtype=jnp.float32)
        transformer = model.Transformer.init(cfg, key=jax.random.key(0))
        bias = jnp.asarray([[40, 20, 0, -20], [0, -20, 40, 20]], dtype=jnp.float32)
        native = model.apply_qb_betas(transformer, -bias)
        forced = model.apply_qb_betas(transformer, -jnp.flip(bias, axis=0))

        def project(transformer, weight, replay):
            hidden, metrics = transformer(tokens, mask=mask, replay_experts=replay)
            return jnp.sum(hidden * cotangent * weight[..., None]), (hidden, metrics["capacity_overflow_per_layer"])

        evaluate = eqx.filter_jit(eqx.filter_value_and_grad(project, has_aux=True))
        (_, (base_hidden, _)), base_grad = evaluate(native, jnp.asarray(~complete), None)
        (_, (forced_hidden, _)), forced_grad = evaluate(forced, jnp.asarray(complete), None)
        (_, (hidden, dropped)), grad = evaluate(native, jnp.ones_like(tokens, dtype=bool), jnp.asarray(routes))
        np.testing.assert_array_equal(dropped, 0)
        expected = np.where(complete[..., None], np.asarray(forced_hidden), np.asarray(base_hidden))
        np.testing.assert_allclose(hidden, expected, rtol=1e-5, atol=1e-5)
        actual = grad.stacked_blocks.stacked.mlp
        base = base_grad.stacked_blocks.stacked.mlp
        chosen = forced_grad.stacked_blocks.stacked.mlp
        assert np.linalg.norm(chosen.router) > 1e-4
        np.testing.assert_allclose(actual.router, base.router + chosen.router, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(actual.router_bias, 0)


def test_replay_experts_apply_at_predictors_across_turns_and_packed_documents():
    # With one layer, attention precedes the router. Each position's loss can
    # therefore be compared directly to a native run biased toward its experts.
    cfg = _tiny_config(num_layers=1, report_capacity_overflow=True)
    ids = np.array([[0, 0, 0, 0, 1, 1, 1, -1]], dtype=np.int32)
    recorded = np.array([[True, False, True, False, False, True, False, False]])
    routes = np.zeros((*ids.shape, 1, 2), dtype=np.uint16)
    routes[recorded | (ids < 0)] = [2, 3]
    with use_test_devices(1) as devices, jax.set_mesh(_mesh(devices, context=1, expert=1)):
        tokens = jnp.arange(8, dtype=jnp.int32)[None, :]
        mask = AttentionMask.causal().with_segment_ids(jnp.asarray(ids))
        weight = jnp.asarray([[1, 1, 1, 0, 1, 1, 0, 0]], dtype=jnp.float32)
        transformer = model.Transformer.init(cfg, key=jax.random.key(2))
        bias = jnp.asarray([[40, 20, 0, -20]], dtype=jnp.float32)
        native = model.apply_qb_betas(transformer, -bias)
        forced = model.apply_qb_betas(transformer, jnp.roll(-bias, 2, axis=-1))

        @eqx.filter_jit
        def losses(network, replay):
            return network.next_token_loss(
                tokens, weight, mask=mask, replay_experts=replay, reduction="none", return_router_metrics=True
            )

        base, _ = losses(native, None)
        chosen, _ = losses(forced, None)
        actual, metrics = losses(native, jnp.asarray(routes))
        np.testing.assert_allclose(actual, np.where(recorded, chosen, base), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(metrics[MOE_VALID_ASSIGNMENTS_METRIC], [14])
        np.testing.assert_array_equal(metrics[MOE_SKIPPED_PADDING_ASSIGNMENTS_METRIC], [2])


@pytest.mark.parametrize("route", [[-1, 1], [0, 4], [3, 3]])
def test_replay_experts_reject_invalid_capture_before_narrowing(route):
    cfg = _tiny_config(num_layers=1)
    routes = np.array([[[0, 1]], [route]], dtype=np.int32)
    with pytest.raises(ValueError):
        model.validate_replay_experts(routes, cfg)


@pytest.mark.multidevice
def test_embedding_lookup_and_gradient_match_dense_table_across_fsdp_shards():
    # The table is stored in four row blocks over expert x context, and every device looks up every
    # row. The values need the whole table in storage order on each device, and each row's gradient
    # needs the sum over all devices returned to the block that stores the row.
    with use_test_devices(4) as devices:
        mesh = _mesh(devices, context=2, expert=2)
        rng = np.random.default_rng(0)
        table = rng.normal(size=(16, 8)).astype(np.float32)
        # Each context shard of each row is a permutation of the vocabulary.
        token_ids = np.stack([np.concatenate([rng.permutation(16), rng.permutation(16)]) for _ in range(4)])
        # Integer cotangents keep the float32 sums exact in any order.
        cotangent = rng.integers(-4, 5, size=(*token_ids.shape, 8)).astype(np.float32)
        expected_grad = np.zeros_like(table)
        np.add.at(expected_grad, token_ids, cotangent)
        with jax.set_mesh(mesh):
            stored = jax.device_put(table, NamedSharding(mesh, P(("data", "expert", "context"), None)))
            hidden, pullback = jax.vjp(lambda t: model._embedding_gather(t, jnp.asarray(token_ids)), stored)
            (grad,) = pullback(jax.device_put(cotangent, hidden.sharding))
        hidden, grad = np.asarray(hidden), np.asarray(grad)

    np.testing.assert_array_equal(hidden, table[token_ids])
    np.testing.assert_array_equal(grad, expected_grad)


@pytest.mark.multidevice
@pytest.mark.parametrize(
    "spec",
    [P(None, ("data", "expert", "context"), "model"), P(None, "model", ("data", "expert", "context"))],
    ids=["fan_in_split", "fan_out_split"],
)
def test_ep_padded_newton_schulz_context_split_stack_avoids_gather(spec):
    # Output placement and values alone cannot detect a gather of the whole stack on the way in.
    with use_test_devices(4) as devices:
        mesh = _mesh(devices, context=2, expert=2)
        sharding = NamedSharding(mesh, spec)
        values = np.random.default_rng(0).normal(size=(3, 8, 4)).astype(np.float32)
        reference = jax.jit(jax.vmap(_zeropower_via_newtonschulz_local))(jnp.asarray(values, dtype=jnp.bfloat16))
        x = jax.device_put(jnp.asarray(values, dtype=jnp.bfloat16), sharding)
        apply_ns = jax.jit(lambda y: _newtonschulz_padded_stack_sharded(y, target_sharding=sharding))
        with jax.set_mesh(mesh):
            hlo = apply_ns.lower(x).compile().as_text()
            out = apply_ns(x)
        assert out.sharding == sharding
        np.testing.assert_array_equal(np.asarray(out), np.asarray(reference))
        assert "all-gather" not in hlo, "the padded stack was gathered whole"
