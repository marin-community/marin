# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""``scan_layers``: the AttnRes layer stack as a ``jax.lax.scan`` over layer units computes the unrolled loop's
loss, gradients and AttnRes gate logs."""

from functools import cache

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import experiments.grug.fast_track.test_kda_local as t
from experiments.grug.fast_track.testing import cpu_case_pool, fast_cpu_compile


@eqx.filter_value_and_grad(has_aux=True)
def _loss_and_grad(model, tokens, dtype):
    loss, metrics = model.next_token_loss(tokens, jnp.ones(tokens.shape, dtype), return_router_metrics=True)
    # Only the AttnRes gate weights enter the comparisons.
    return loss, {k: v for k, v in metrics.items() if k.startswith("train/attn_res/w_g")}


# Compile the full scan and its gradient together. The CPU reference loop
# reuses the compiled attention and MLP branches across layers.
_compiled_loss_and_grad = eqx.filter_jit(_loss_and_grad)


def _loss_grads_metrics(dtype=jnp.float32, **overrides):
    with jax.enable_x64(dtype == jnp.float64):
        mesh, model = t._model(**overrides)
        model = jax.tree.map(lambda x: x.astype(dtype) if eqx.is_inexact_array(x) else x, model)
        tokens = jax.random.randint(jax.random.PRNGKey(1), (2, t._SEQ), 0, t._VOCAB)

        with jax.set_mesh(mesh), fast_cpu_compile():
            unrolled_cpu = jax.default_backend() == "cpu" and not model.config.scan_layers
            compute = _loss_and_grad if unrolled_cpu else _compiled_loss_and_grad
            (loss, metrics), grads = compute(model, tokens, dtype)
        return float(loss), [np.asarray(g) for g in _per_layer_leaves(grads)], jax.tree.map(np.asarray, metrics)


def _per_layer_leaves(grads):
    """Gradient leaves layer by layer, then the non-layer leaves: independent of how layers are grouped into
    stacks (``scan_layers`` splits off ``*_blocks_rest``)."""
    # Split the leading layer axes on the host to avoid compiling a separate jax.lax.split for each leaf shape.
    by_layer = {}
    for stack, indices in zip(grads.layer_stacks(), grads.stack_layer_indices(), strict=True):
        leaves = [np.asarray(g) for g in jax.tree.leaves(eqx.filter(stack.stacked, eqx.is_inexact_array))]
        by_layer.update(zip(indices, zip(*leaves, strict=True), strict=True))
    layers = [g for i in range(grads.config.num_layers) for g in by_layer[i]]
    stack_fields = [f for f in vars(grads) if f.endswith(("blocks", "blocks_tail", "blocks_rest"))]
    rest = eqx.tree_at(
        lambda m: [getattr(m, f) for f in stack_fields],
        grads,
        replace=[None] * len(stack_fields),
        is_leaf=lambda x: x is None,
    )
    return layers + jax.tree.leaves(eqx.filter(rest, eqx.is_inexact_array))


@pytest.fixture(scope="session")
def loss_grads_metrics(request):
    """Keep the one-device mesh and share the CPU runtime with the expert-parallel tests."""
    if jax.default_backend() != "cpu":
        return _loss_grads_metrics

    worker = cpu_case_pool(request.session)

    def compute(dtype, **overrides):
        return worker.submit(_loss_grads_metrics, dtype, **overrides).result()

    # The two phases use identical unrolled references. The 24-layer
    # variants also share a float64 reference. Each scan under test still
    # runs on every call, and the references live only for this session.
    reference = cache(compute)

    def evaluate(dtype=jnp.float32, **overrides):
        if dtype == jnp.float64 or not overrides.get("scan_layers", False):
            return reference(dtype, **overrides)
        return compute(dtype, **overrides)

    return evaluate


# Keep the two phases adjacent so the same worker can reuse both unrolled references.
@pytest.mark.parametrize("two_phase", [False, True])
@pytest.mark.parametrize(
    "overrides",
    [
        # Every layer scanned, two layers per AttnRes block (the boundary falls mid-unit).
        dict(num_layers=8, attn_res_num_blocks=4),
        # The d512 layout: one scanned unit, then the latent_out_full tail layers unrolled.
        dict(num_layers=6, latent_out_full_layers=(4, 5)),
        # Two scanned units, then one layer in the rest stack ahead of the tail.
        dict(num_layers=10, attn_res_num_blocks=3, latent_out_full_layers=(9,)),
        # Three scanned units with an extra AttnRes source and the per-layer AttnRes knobs.
        dict(
            num_layers=14,
            attn_res_num_blocks=4,
            latent_out_full_layers=(12, 13),
            second_embed=True,
            second_embed_bigram=True,
            embed2_rows=64,
            attn_res_shared_query=True,
            attn_res_partial_scale=True,
        ),
    ],
)
@pytest.mark.timeout(240)
def test_scanned_layers_match_the_unrolled_loop(overrides, two_phase, loss_grads_metrics):
    loss, grads, metrics = loss_grads_metrics(**overrides)
    scan_loss, scan_grads, scan_metrics = loss_grads_metrics(scan_layers=True, attn_res_two_phase=two_phase, **overrides)
    _, exact_grads, _ = loss_grads_metrics(jnp.float64, **overrides)
    np.testing.assert_allclose(scan_loss, loss, rtol=1e-6)
    # The scan accumulates the source cotangents in a different order, so its float32 gradients are not the
    # unrolled loop's bit for bit; they must be as close to the float64 gradients as the unrolled loop's are.
    for unrolled, scanned, exact in zip(grads, scan_grads, exact_grads, strict=True):
        unrolled_err = np.max(np.abs(unrolled - exact))
        assert np.max(np.abs(scanned - exact)) <= 2 * unrolled_err + 1e-6 * np.max(np.abs(exact)) + 1e-12
    gate_logs = sorted(k for k in metrics if k.startswith("train/attn_res/w_g"))
    assert gate_logs and gate_logs == sorted(k for k in scan_metrics if k.startswith("train/attn_res/w_g"))
    for key in gate_logs:
        np.testing.assert_allclose(np.asarray(scan_metrics[key]), np.asarray(metrics[key]), rtol=1e-5, atol=1e-7)


@pytest.mark.timeout(240)
def test_released_weight_grads_match_the_barriered_scan(loss_grads_metrics):
    overrides = dict(num_layers=10, attn_res_num_blocks=3, latent_out_full_layers=(9,), scan_layers=True)
    loss, grads, _ = loss_grads_metrics(**overrides)
    released_loss, released_grads, _ = loss_grads_metrics(scan_release_weight_grads=True, **overrides)
    assert released_loss == loss
    for want, got in zip(grads, released_grads, strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.timeout(240)
def test_prefetched_partials_match_the_unprefetched_scan(loss_grads_metrics):
    overrides = dict(num_layers=10, attn_res_num_blocks=3, latent_out_full_layers=(9,), scan_layers=True)
    loss, grads, _ = loss_grads_metrics(scan_offload_partials=True, **overrides)
    prefetched_loss, prefetched_grads, _ = loss_grads_metrics(
        scan_offload_partials=True, scan_prefetch_partials=True, **overrides
    )
    assert prefetched_loss == loss
    for want, got in zip(grads, prefetched_grads, strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.timeout(240)
def test_device_sources_match_the_offloaded_scan(loss_grads_metrics):
    overrides = dict(num_layers=10, attn_res_num_blocks=3, latent_out_full_layers=(9,), scan_layers=True)
    loss, grads, _ = loss_grads_metrics(scan_offload_partials=True, **overrides)
    device_loss, device_grads, _ = loss_grads_metrics(scan_offload_partials=True, scan_device_sources=True, **overrides)
    assert device_loss == loss
    for want, got in zip(grads, device_grads, strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    "split, extra",
    [
        # The KDA positions split, the softmax-attention layer joint, ahead of an unrolled tail layer.
        ((0, 1, 2), dict(num_layers=10, latent_out_full_layers=(9,))),
        # Every position split, with the fused AttnRes kernels (Pallas interpret mode on CPU) and the saved routed
        # output as on the GB200 stack (every layer scanned).
        (
            (0, 1, 2, 3),
            dict(
                num_layers=8,
                attn_res_fused_block_mix=True,
                attn_res_fused_source_grads=True,
                scan_save_routed_output=True,
            ),
        ),
    ],
)
def test_split_backward_matches_the_joint_scan(split, extra, loss_grads_metrics):
    overrides = dict(attn_res_num_blocks=3, scan_layers=True, **extra)
    loss, grads, _ = loss_grads_metrics(scan_offload_partials=True, **overrides)
    split_loss, split_grads, _ = loss_grads_metrics(
        scan_offload_partials=True, scan_split_backward_layers=split, **overrides
    )
    # The forward is the joint scan's, op for op.
    assert split_loss == loss
    # The split backward sums each layer's cotangents in another order (the MLP phase's, then the attention
    # phase's), so its float32 gradients differ from the joint scan's by rounding only (~1e-6 of each leaf's scale;
    # a dropped cotangent path is O(1)).
    for joint, planned in zip(grads, split_grads, strict=True):
        assert np.max(np.abs(planned - joint)) <= 1e-5 * np.max(np.abs(joint)) + 1e-12


# Keep all three 24-layer cases together. They share the same float64 reference.
@pytest.mark.timeout(400)
@pytest.mark.parametrize("fused_source_grads", [False, True])
def test_static_boundaries_match_the_traced_boundaries(fused_source_grads, loss_grads_metrics):
    # Blocks of 6 layers in units of 4: the traced boundary falls in different unit layers from unit to unit; the
    # static schedule scans 12-layer units instead, so the boundaries sit at unit layers 0 and 6 in every unit.
    overrides = dict(
        num_layers=24, attn_res_num_blocks=4, scan_layers=True, attn_res_fused_source_grads=fused_source_grads
    )
    loss, grads, metrics = loss_grads_metrics(**overrides)
    static_loss, static_grads, static_metrics = loss_grads_metrics(attn_res_static_boundaries=True, **overrides)
    _, exact_grads, _ = loss_grads_metrics(
        jnp.float64, num_layers=24, attn_res_num_blocks=4, scan_layers=True, attn_res_static_boundaries=True
    )
    np.testing.assert_allclose(static_loss, loss, rtol=1e-6)
    # XLA fuses the two programs differently, so float32 gradients are compared by their error against float64.
    for traced, static, exact in zip(grads, static_grads, exact_grads, strict=True):
        traced_err = np.max(np.abs(traced - exact))
        assert np.max(np.abs(static - exact)) <= 2 * traced_err + 1e-6 * np.max(np.abs(exact)) + 1e-12
    gate_logs = sorted(k for k in metrics if k.startswith("train/attn_res/w_g"))
    assert gate_logs
    for key in gate_logs:
        np.testing.assert_allclose(np.asarray(static_metrics[key]), np.asarray(metrics[key]), rtol=1e-5, atol=1e-7)


@pytest.mark.timeout(600)
def test_split_backward_with_static_boundaries_matches_the_joint_scan(loss_grads_metrics):
    # 12-layer units (blocks of 6), every unit position split.
    overrides = dict(
        num_layers=24,
        attn_res_num_blocks=4,
        scan_layers=True,
        attn_res_static_boundaries=True,
        attn_res_fused_source_grads=True,
        scan_save_routed_output=True,
        scan_offload_partials=True,
    )
    loss, grads, _ = loss_grads_metrics(**overrides)
    split_loss, split_grads, _ = loss_grads_metrics(scan_split_backward_layers=tuple(range(12)), **overrides)
    _, exact_grads, _ = loss_grads_metrics(
        jnp.float64, num_layers=24, attn_res_num_blocks=4, scan_layers=True, attn_res_static_boundaries=True
    )
    assert split_loss == loss
    # 24 layers of float32 rounding: compared by their error against float64 (a dropped cotangent path is O(1)).
    for joint, planned, exact in zip(grads, split_grads, exact_grads, strict=True):
        joint_err = np.max(np.abs(joint - exact))
        assert np.max(np.abs(planned - exact)) <= 2 * joint_err + 1e-6 * np.max(np.abs(exact)) + 1e-12
