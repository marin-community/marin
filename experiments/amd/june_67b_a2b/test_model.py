# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The AMD copy of the June model against June's own, on four CPU devices (its Pallas kernels in the interpreter)."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_test_devices

from experiments.amd.june_67b_a2b import model as amd
from experiments.june_tpu_67b_a2b.moe import model as june

# Widths the kernels tile (hidden a multiple of 128, head_dim // 4 a power of two >= 16); five layers, so the
# scan runs both attention kinds (layers 3 and 4 are long); the long layers' own options and a router z-loss on.
CONFIG = june.GrugModelConfig(
    vocab_size=64,
    hidden_dim=128,
    intermediate_dim=32,
    shared_expert_intermediate_dim=32,
    num_experts=4,
    num_experts_per_token=2,
    num_layers=5,
    num_heads=2,
    num_kv_heads=1,
    head_dim=64,
    max_seq_len=16,
    sliding_window=8,
    qk_mult_long_scale=1.5,
    disable_long_rope=True,
    router_z_loss_coef=0.01,
    capacity_factor=1.0,
    pooled_transport_capacity_factor=1.0,
    attention_implementation="reference",
    moe_implementation="ring_filtered",
    use_array_stacked_blocks=True,
    disable_pko=True,
)
BATCH = 4


def _loss_and_grads(params_like, tokens, loss_weight, mask):
    params, static = eqx.partition(params_like, eqx.is_array)

    def loss(p):
        return eqx.combine(p, static).next_token_loss(
            tokens, loss_weight, mask=mask, return_router_metrics=True, logsumexp_weight=1e-3
        )

    compiled = jax.jit(jax.value_and_grad(loss, has_aux=True)).lower(params).compile()
    (value, metrics), grads = compiled(params)
    # The result types of each all-reduce, one string per collective (a tuple when XLA combined several).
    all_reduces = [
        line.split(" = ", 1)[1].split(" all-reduce(")[0]
        for line in compiled.as_text().splitlines()
        if " all-reduce(" in line
    ]
    return value, metrics, grads, all_reduces


def test_amd_model_trains_like_june_from_the_same_parameters():
    with use_test_devices(4), jax.set_mesh(compact_grug_mesh(expert_axis_size=2)):
        tokens = jax.random.randint(jax.random.key(1), (BATCH, CONFIG.max_seq_len), 0, CONFIG.vocab_size)
        loss_weight = jnp.ones(tokens.shape).at[:, -1].set(0)
        # Two documents per row, the second ending in padding (segment -1), so masking and token validity matter.
        segments = np.zeros(tokens.shape, np.int32)
        segments[:, 6:] = 1
        segments[::2, -3:] = -1
        mask = AttentionMask(is_causal=True, segment_ids=(jnp.asarray(segments), jnp.asarray(segments)))
        loss_weight = jnp.where(segments >= 0, loss_weight, 0)

        june_model = jax.jit(june.Transformer.init, static_argnums=0)(CONFIG, key=jax.random.key(0))
        amd_model = jax.jit(amd.Transformer.init, static_argnums=0)(CONFIG, key=jax.random.key(0))
        # The same parameter tree: paths (hence checkpoint layout), shapes and values.
        june_leaves = jax.tree_util.tree_flatten_with_path(june_model)[0]
        amd_leaves = jax.tree_util.tree_flatten_with_path(amd_model)[0]
        assert [jax.tree_util.keystr(p) for p, _ in amd_leaves] == [jax.tree_util.keystr(p) for p, _ in june_leaves]
        for (_, a), (_, b) in zip(amd_leaves, june_leaves, strict=True):
            np.testing.assert_array_equal(a, b)

        june_loss, june_metrics, june_grads, _ = _loss_and_grads(june_model, tokens, loss_weight, mask)
        amd_loss, amd_metrics, amd_grads, amd_all_reduces = _loss_and_grads(amd_model, tokens, loss_weight, mask)

    # The kernels compute the norms' float32 statistics in another order than XLA, so values agree to float32
    # rounding; routing and capacity drops come out the same.
    np.testing.assert_allclose(amd_loss, june_loss, rtol=1e-5)
    np.testing.assert_allclose(
        amd_metrics["train/cross_entropy_loss"], june_metrics["train/cross_entropy_loss"], rtol=1e-5
    )
    np.testing.assert_allclose(
        amd_metrics["train/router/router_z_loss"], june_metrics["train/router/router_z_loss"], rtol=1e-5
    )
    np.testing.assert_allclose(amd_metrics["qb_beta_per_layer"], june_metrics["qb_beta_per_layer"], rtol=1e-5, atol=1e-6)
    for key in (
        amd.MOE_DROPPED_ASSIGNMENTS_METRIC,
        amd.MOE_SKIPPED_PADDING_ASSIGNMENTS_METRIC,
        amd.MOE_VALID_ASSIGNMENTS_METRIC,
    ):
        np.testing.assert_array_equal(amd_metrics[key], june_metrics[key])
    # The drop and padding rates the training loop logs, under June's names.
    rate_keys = [
        "train/router/capacity_overflow_rate_mean",
        "train/router/skipped_padding_fraction_mean",
        *(f"train/router/layer_{i}/capacity_overflow_rate" for i in range(CONFIG.num_layers)),
    ]
    assert int(np.sum(amd_metrics[amd.MOE_DROPPED_ASSIGNMENTS_METRIC])) > 0
    for key in rate_keys:
        np.testing.assert_allclose(amd_metrics[key], june_metrics[key], rtol=1e-6, err_msg=key)
    # The drop counts are reduced in float32 with the other routing statistics: no integer all-reduce.
    assert not any("s32" in types for types in amd_all_reduces), amd_all_reduces
    for (path, g), (_, want) in zip(
        jax.tree_util.tree_flatten_with_path(amd_grads)[0],
        jax.tree_util.tree_flatten_with_path(june_grads)[0],
        strict=True,
    ):
        g, want = np.asarray(g, np.float64), np.asarray(want, np.float64)
        assert np.linalg.norm(g - want) <= 1e-4 * max(np.linalg.norm(want), 1e-30), jax.tree_util.keystr(path)


@pytest.mark.parametrize(
    "change",
    [
        {"moe_implementation": "ring"},
        {"pooled_transport_capacity_factor": None},
        {"use_array_stacked_blocks": False},
        {"ce_implementation": "batched_xla"},
        {"remat_mode": "save_moe"},
        {"scan_unroll": 2},
        {"head_dim": 32},
        {"hidden_dim": 192, "head_dim": 64},
    ],
)
def test_amd_model_rejects_june_configs_it_does_not_implement(change):
    # The copy shares June's GrugModelConfig, so a field it silently ignored would break that contract: it must raise.
    with pytest.raises(ValueError):
        amd.Transformer.init(dataclasses.replace(CONFIG, **change), key=jax.random.key(0))


@pytest.mark.parametrize(
    ("device_count", "expert_axis_size"),
    [(1, 1), pytest.param(4, 2, marks=pytest.mark.multidevice)],
    ids=["local", "expert_parallel"],
)
def test_remat_backward_keeps_the_forward_expert_choice(device_count, expert_axis_size):
    """Levanter's test_save_moe_remat_backward_keeps_the_forward_expert_choice (#12475) on the copy's MoEMLP and remat
    policy: with the selected experts saved, the gradient matches recompute_all's when the recompute rounds
    differently.

    CPU recomputes the router scores exactly, so a callback adds 1e-6 to the odd experts' router weights in the
    backward only. Every expert ties with its neighbour, so this flips the top-k choice of each token whose activations
    sum to a positive value, and a backward that recomputed the choice would combine it with dispatch rows saved under
    the forward's choice.
    """
    cfg = dataclasses.replace(
        CONFIG,
        hidden_dim=16,
        intermediate_dim=8,
        num_experts=16,
        num_experts_per_token=3,
        initializer_std=0.5,
        capacity_factor=8.0,  # No capacity drops.
        pooled_transport_capacity_factor=8.0,
    )
    batch, seq = 4, 16
    tolerance = 1e-5
    with use_test_devices(device_count), jax.set_mesh(compact_grug_mesh(expert_axis_size=expert_axis_size)):
        x_key, router_key, mlp_key = jax.random.split(jax.random.key(0), 3)
        x = jax.random.normal(x_key, (batch, seq, cfg.hidden_dim))
        router = jnp.repeat(jax.random.normal(router_key, (cfg.hidden_dim, cfg.num_experts // 2)), 2, axis=1)
        mlp = eqx.tree_at(lambda m: m.router, amd.MoEMLP.init(cfg, key=mlp_key), router)
        valid = jnp.ones((batch, seq), jnp.bool_)
        no_shift = np.zeros(router.shape, np.float32)
        backward_shift = [no_shift]

        @jax.custom_jvp
        def shifted_in_backward(router):
            return jax.pure_callback(
                lambda r: np.asarray(r) + backward_shift[0], jax.ShapeDtypeStruct(router.shape, router.dtype), router
            )

        shifted_in_backward.defjvp(lambda primals, tangents: (shifted_in_backward(*primals), tangents[0]))

        def block(x, mlp):
            routed, _ = eqx.tree_at(lambda m: m.router, mlp, shifted_in_backward(mlp.router))(x, valid)
            return routed

        def gradients(policy, shift):
            backward_shift[0] = no_shift
            routed, vjp = jax.vjp(jax.jit(jax.checkpoint(block, policy=policy)), x, mlp)
            # Callbacks run asynchronously; the forward's must finish before the shift applies.
            jax.block_until_ready((routed, vjp))
            backward_shift[0] = shift
            return vjp(jnp.cos(routed))

        odd_experts_up = no_shift.copy()
        odd_experts_up[:, 1::2] = 1e-6
        recompute_all = gradients(None, no_shift)
        saved = gradients(jax.checkpoint_policies.save_only_these_names(*amd.REMAT_SAVE_NAMES), odd_experts_up)

    for expected, actual in zip(jax.tree.leaves(recompute_all), jax.tree.leaves(saved), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance * float(jnp.max(jnp.abs(expected))))
