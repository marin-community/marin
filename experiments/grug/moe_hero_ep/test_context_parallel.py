# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask
from levanter.testing.devices import use_test_devices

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
@pytest.mark.parametrize("outer_norms", [model._embedding_norms, model._final_norms], ids=["embedding", "final"])
def test_outer_norms_match_autodiff_of_the_two_modules(outer_norms):
    # Both functions wrap RMSNorm then GatedNorm in a hand-written VJP. Plain autodiff of the two modules is
    # the reference for the output, the weights' gradients, and the hidden state's cotangent.
    def reference(norms, hidden):
        rms_norm, gated_norm = norms
        return gated_norm(rms_norm(hidden))

    with use_test_devices(4) as devices:
        mesh = _mesh(devices, context=2, expert=2)
        rng = np.random.default_rng(0)
        replicated = NamedSharding(mesh, P(None, None))
        hidden_sharding = NamedSharding(mesh, P(("replica_dcn", "data", "expert"), "context", None))
        with jax.set_mesh(mesh):
            norms = (
                model.RMSNorm(weight=jnp.asarray(rng.normal(size=8), jnp.float32), eps=1e-6),
                model.GatedNorm(
                    w_down=jax.device_put(rng.normal(size=(8, 4)).astype(np.float32), replicated),
                    w_up=jax.device_put(rng.normal(size=(4, 8)).astype(np.float32), replicated),
                ),
            )
            hidden = jax.device_put(rng.normal(size=(4, 32, 8)).astype(np.float32), hidden_sharding)
            cotangent = jax.device_put(rng.normal(size=(4, 32, 8)).astype(np.float32), hidden_sharding)
            expected_out, expected_pullback = jax.vjp(reference, norms, hidden)
            out, pullback = jax.vjp(outer_norms, norms, hidden)
            expected = [np.asarray(leaf) for leaf in jax.tree.leaves((expected_out, expected_pullback(cotangent)))]
            actual = [np.asarray(leaf) for leaf in jax.tree.leaves((out, pullback(cotangent)))]

    assert len(actual) == len(expected) == 5
    for actual_leaf, expected_leaf in zip(actual, expected, strict=True):
        np.testing.assert_allclose(actual_leaf, expected_leaf, rtol=1e-5, atol=1e-6)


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
