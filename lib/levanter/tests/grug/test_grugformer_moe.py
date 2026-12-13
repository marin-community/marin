# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import functools
import importlib.util
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from haliax.nn.ragged_dot import ragged_dot
from jax._src import config as jax_config
from jax.extend import core as jax_core
from jax.extend.backend import get_backend
from jax.sharding import AbstractMesh, AxisType, Mesh, NamedSharding, PartitionSpec as P, use_abstract_mesh

import levanter.grug.grug_moe as grug_moe
from levanter.grug._moe import ep_ragged_all_to_all
from levanter.grug._moe.common import (
    CapacityDrops,
    _TRANSPORT_CAPACITY_MOE_IMPLEMENTATIONS,
    _deinterleave_gate_up,
    _interleave_gate_up,
    _interleave_halves,
    _prepare_moe_dispatch,
    _prepare_moe_dispatch_indices_with_assignment_ids,
    _scaled_capacity,
    _swiglu_gate_up_backward,
)
from levanter.grug._moe.ep_common import _aligned_receiver_rows, _combine_gather_sum
from levanter.grug._moe.ep_deepep import _pack_deepep_local_assignments
from levanter.grug._moe.ep_fixed_all_to_all import _moe_mlp_ep_fixed_a2a_local
from levanter.grug._moe.ep_fixed_pooled_wave_all_to_all import (
    _interleaved_receiver_ranks,
    _moe_mlp_ep_fixed_pooled_wave_a2a_local,
    _receiver_ranks,
)
from levanter.grug._moe.ep_ragged_all_to_all import (
    _RaggedDotExpertMlp,
    _RoutingWeightGradient,
    _TransportBufferSite,
    _accepted_assignments,
    _gather_dispatch_rows,
    _transport_buffer,
    _unpermute_from_global_expert,
)
from levanter.grug._moe.ep_ring import _gather_dispatch_combine
from levanter.grug._moe.ep_ring_filtered import _down_project_combine, _slot_weights
from levanter.grug._moe.sonic import sonic_gather_sum, sonic_scatter_rows
from levanter.grug._moe.topk import top_k_indices
from levanter.grug.grug_moe import (
    MOE_REMAT_SAVE_NAMES,
    MoEExpertMlp,
    MoEExpertMlpPspecs,
    MoeImplementation,
    _clip_receiver_group_sizes,
    _expert_granular_a2a_params,
    QBRoutedMoE,
    moe_mlp,
)
from levanter.grug.mxfp8 import ExpertMxfp8
from levanter.testing.devices import use_cpu_devices, use_test_devices
from levanter.utils.activation import ActivationFunctionEnum


_BF16_MOE_RELATIVE_TOLERANCE = 0.02
_FP32_MOE_RELATIVE_TOLERANCE = 1e-4
# Relative Frobenius error. MXFP8 keeps three mantissa bits of every expert GEMM operand, so on
# unit-scale Gaussian operands the MXFP8 expert MLP's output and each of its gradients land at
# 6.6e-2 to 6.9e-2 against a float32 MLP. This is the gate of tests/kernels/test_mxfp8_expert_mlp.py.
# Expert parallelism over 8 B200s measures the same, and at most 7.6e-2 on any one GPU's tokens or
# any one expert's weights.
_MXFP8_MOE_RELATIVE_TOLERANCE = 0.1


@pytest.mark.multidevice
def test_stacked_expert_initialization_preserves_weights_with_sharded_temporaries():
    with use_cpu_devices(8), jax_config.threefry_partitionable(True):
        mesh = Mesh(
            np.asarray(jax.devices()).reshape(2, 2, 2, 1),
            ("data", "context", "expert", "model"),
            axis_types=(AxisType.Explicit,) * 4,
        )
        pspecs = MoEExpertMlpPspecs(expert=("expert", "context"))

        def initialize(key):
            return jax.vmap(
                lambda layer_key: MoEExpertMlp.init(
                    num_experts=16,
                    hidden_dim=128,
                    intermediate_dim=128,
                    initializer_std=0.02,
                    key=layer_key,
                    implementation="ring",
                    pspecs=pspecs,
                )
            )(jax.random.split(key, 4))

        def replicated_reference(key):
            def layer_weights(layer_key):
                gate_key, up_key, down_key = jax.random.split(layer_key, 3)
                return tuple(
                    jax.sharding.reshard(0.02 * jax.random.truncated_normal(k, -3, 3, (16, 128, 128)), spec)
                    for k, spec in (
                        (gate_key, pspecs.w_gate_up),
                        (up_key, pspecs.w_gate_up),
                        (down_key, pspecs.w_down),
                    )
                )

            return jax.vmap(layer_weights)(jax.random.split(key, 4))

        with jax.set_mesh(mesh):
            key = jax.random.key(7)
            initialized = jax.jit(initialize).lower(key).compile()
            reference = jax.jit(replicated_reference).lower(key).compile()
            actual = initialized(key)
            expected = reference(key)
            for weight, previous_weight in zip((actual.w_gate, actual.w_up, actual.w_down), expected, strict=True):
                np.testing.assert_array_equal(weight, previous_weight)
            # The regression replicated all layers' RNG buffers on every chip even though
            # the returned parameters were partitioned. Compare compiler allocation sizes.
            assert (
                initialized.memory_analysis().temp_size_in_bytes < reference.memory_analysis().temp_size_in_bytes / 4
            )


def _make_dense_mesh() -> Mesh:
    devices = jax.devices()
    if not devices:
        raise RuntimeError("No JAX devices available")
    mesh_devices = np.array(devices).reshape(len(devices), 1)
    return Mesh(
        mesh_devices,
        axis_names=("data", "model"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )


def _make_ep_mesh_or_none() -> Mesh | None:
    """An expert-parallel mesh, or None when the runtime has too few devices to build one.

    Callers skip on None. Under CI's single CPU device that silences every test below that runs a
    backend end to end, so those tests assert nothing on a green run. The repository has no marker
    or fixture for declaring a device requirement; #8704 tracks adding one.
    """
    devices = jax.devices()
    if len(devices) < 2 or len(devices) % 2 != 0:
        return None
    mesh_devices = np.array(devices).reshape(len(devices) // 2, 2, 1)
    return Mesh(
        mesh_devices,
        axis_names=("data", "expert", "model"),
        axis_types=(AxisType.Explicit, AxisType.Explicit, AxisType.Explicit),
    )


def _jit_with_rocm_deadlock_workaround(fun: Callable) -> Callable:
    """``jax.jit`` that runs every collective synchronously on AMD GPUs.

    XLA launches some collectives asynchronously on a second stream, so a device can have collectives on two
    communicators in flight, such as the ring backend's psum-scatter over the expert axis and its drop-count psum over
    every device. The GPU does not guarantee that both kernels run at once, and on 8x MI300X the ranks sometimes
    deadlock, each waiting for peers that are in the other collective. Other backends keep XLA's default schedule, as
    in training.
    """
    if "rocm" not in get_backend().platform_version:
        return jax.jit(fun)
    return jax.jit(fun, compiler_options={"xla_gpu_disable_async_collectives": "ALLCOLLECTIVES"})


def _make_abstract_moe_mesh(*, data: int, expert: int, model: int) -> AbstractMesh:
    return AbstractMesh(
        axis_sizes=(data, expert, model),
        axis_names=("data", "expert", "model"),
        axis_types=(AxisType.Explicit, AxisType.Explicit, AxisType.Explicit),
    )


def _make_single_expert_mesh() -> Mesh:
    return Mesh(
        np.asarray([jax.devices()[0]]),
        axis_names=("expert",),
        axis_types=(AxisType.Explicit,),
    )


def _count_jaxpr_primitives(value, primitive_name: str, where=lambda eqn: True) -> int:
    """Count the ``primitive_name`` equations that satisfy ``where``, including in sub-programs."""
    jaxpr = getattr(value, "jaxpr", value)
    if isinstance(jaxpr, jax_core.Jaxpr):
        return sum(eqn.primitive.name == primitive_name and where(eqn) for eqn in jaxpr.eqns) + sum(
            _count_jaxpr_primitives(param, primitive_name, where)
            for eqn in jaxpr.eqns
            for param in eqn.params.values()
        )
    if isinstance(value, dict):
        return sum(_count_jaxpr_primitives(item, primitive_name, where) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_count_jaxpr_primitives(item, primitive_name, where) for item in value)
    return 0


class _reset_abstract_mesh:
    def __enter__(self):
        self._prev = jax_config.abstract_mesh_context_manager.swap_local(jax_config.config_ext.unset)
        return self

    def __exit__(self, exc_type, exc, tb):
        jax_config.abstract_mesh_context_manager.set_local(self._prev)
        return False


def _make_inputs(
    *,
    key: jax.Array,
    tokens: int,
    hidden_dim: int,
    intermediate_dim: int,
    num_experts: int,
    topk: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    k_x, k_sel, k_logits, k_w13, k_w2 = jax.random.split(key, 5)
    x = jax.random.normal(k_x, (tokens, hidden_dim), dtype=jnp.float32)
    selected_experts = jax.random.randint(k_sel, (tokens, topk), 0, num_experts, dtype=jnp.int32)
    combine_logits = jax.random.normal(k_logits, (tokens, topk), dtype=jnp.float32)
    combine_weights = jax.nn.softmax(combine_logits, axis=-1)
    w_up_gate = jax.random.normal(k_w13, (num_experts, hidden_dim, 2 * intermediate_dim), dtype=jnp.float32)
    w_down = jax.random.normal(k_w2, (num_experts, intermediate_dim, hidden_dim), dtype=jnp.float32)
    return x, selected_experts, combine_weights, w_up_gate, w_down


def _dense_moe_output(
    x: jax.Array,
    selected_experts: jax.Array,
    combine_weights: jax.Array,
    w_up_gate: jax.Array,
    w_down: jax.Array,
) -> jax.Array:
    selected_w_up_gate = w_up_gate[selected_experts]
    hidden = jnp.einsum("th,tkhi->tki", x, selected_w_up_gate)
    intermediate_dim = w_down.shape[1]
    gate, up = jnp.split(hidden, [intermediate_dim], axis=-1)
    expert_output = jnp.einsum(
        "tki,tkih->tkh",
        jax.nn.silu(gate) * up,
        w_down[selected_experts],
    )
    return jnp.einsum("tkh,tk->th", expert_output, combine_weights)


def _relative_max_error(actual: jax.Array, expected: jax.Array) -> float:
    actual = np.asarray(actual, dtype=np.float32)
    expected = np.asarray(expected, dtype=np.float32)
    return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))


def _make_unique_topk_experts(*, tokens: int, topk: int, num_experts: int) -> jax.Array:
    if topk > num_experts:
        raise ValueError(f"topk must be <= num_experts, got topk={topk}, num_experts={num_experts}")
    token_ids = jnp.arange(tokens, dtype=jnp.int32)[:, None]
    expert_offsets = jnp.arange(topk, dtype=jnp.int32)[None, :]
    return (token_ids + expert_offsets) % num_experts


def _gather_sum_reference(
    dispatch_output: jax.Array,
    dispatch_positions: jax.Array,
    combine_weights: jax.Array,
) -> jax.Array:
    out = jnp.zeros((dispatch_positions.shape[0], dispatch_output.shape[1]), dtype=dispatch_output.dtype)
    weights = combine_weights.astype(dispatch_output.dtype)
    for topk_index in range(dispatch_positions.shape[1]):
        out = out + dispatch_output[dispatch_positions[:, topk_index]] * weights[:, topk_index, None]
    return out


def _skip_without_sonic_gpu_runtime() -> None:
    optional_modules = ("jax_triton", "triton")
    if not all(importlib.util.find_spec(module) is not None for module in optional_modules):
        pytest.skip("raw Sonic optional dependencies are not installed")
    if not any(device.platform == "gpu" for device in jax.devices()):
        pytest.skip("raw Sonic triton_call tests require a GPU")


def test_interleaved_receiver_ranks_allocate_capacity_round_robin_over_sources():
    """The interleaved receiver ranks must (1) keep the tokens a round-robin-over-sources fill would
    keep, (2) leave the per-expert drop count at `min(count, capacity)`, and (3) keep, within any one
    source, a prefix of pool positions per expert -- so a later token never displaces an earlier one in
    the same sequence (each expert shard holds whole sequences)."""
    expert_shards, pool_capacity, local_experts, receiver_capacity = 4, 5, 2, 3
    send_size = expert_shards * pool_capacity
    rng = np.random.default_rng(0)
    received = rng.integers(-1, local_experts, size=send_size)  # -1 marks an empty slot
    received_experts = jnp.asarray(received, dtype=jnp.int32)

    ranks = _interleaved_receiver_ranks(
        received_experts,
        local_experts=local_experts,
        expert_shards=expert_shards,
        pool_capacity=pool_capacity,
    )
    keep = np.asarray((received_experts >= 0) & (ranks < receiver_capacity))

    # Reference: visit each source's slot `pos` before any source's slot `pos + 1` (round-robin over
    # sources), keeping the first `receiver_capacity` per expert.
    counts = np.zeros(local_experts, dtype=int)
    reference = np.zeros(send_size, dtype=bool)
    for pos in range(pool_capacity):
        for shard in range(expert_shards):
            i = shard * pool_capacity + pos
            e = int(received[i])
            if e >= 0 and counts[e] < receiver_capacity:
                reference[i] = True
                counts[e] += 1
    np.testing.assert_array_equal(keep, reference)

    # Per-expert kept count is exactly min(total, capacity) -- the transpose does not change drop counts.
    for e in range(local_experts):
        total = int((received == e).sum())
        assert int(((received == e) & keep).sum()) == min(total, receiver_capacity)

    # Within a source, kept slots for an expert are the lowest pool positions: causality is preserved.
    for shard in range(expert_shards):
        block = slice(shard * pool_capacity, (shard + 1) * pool_capacity)
        for e in range(local_experts):
            positions = np.where(received[block] == e)[0]
            kept_positions = positions[keep[block][positions]]
            assert list(kept_positions) == list(positions[: len(kept_positions)])


def test_interleaved_receiver_ranks_spread_overflow_evenly_across_sources():
    """When every slot carries one oversubscribed expert, round-robin allocation keeps within one token
    of `capacity / expert_shards` from each source, instead of a source-major prefix that starves the
    last sources (the bias this replaces)."""
    expert_shards, pool_capacity, local_experts, receiver_capacity = 4, 3, 1, 6
    received_experts = jnp.zeros(expert_shards * pool_capacity, dtype=jnp.int32)  # all carry expert 0

    ranks = _interleaved_receiver_ranks(
        received_experts,
        local_experts=local_experts,
        expert_shards=expert_shards,
        pool_capacity=pool_capacity,
    )
    keep = np.asarray(ranks < receiver_capacity).reshape(expert_shards, pool_capacity)
    kept_per_source = keep.sum(axis=1)

    assert int(keep.sum()) == receiver_capacity
    assert kept_per_source.max() - kept_per_source.min() <= 1  # even, not a source prefix

    # The source-major baseline instead keeps a prefix of whole sources (the starvation this fixes).
    plain = np.asarray(_receiver_ranks(received_experts, local_experts=local_experts) < receiver_capacity).reshape(
        expert_shards, pool_capacity
    )
    assert plain.sum(axis=1).max() - plain.sum(axis=1).min() == pool_capacity


def test_moe_mlp_runs_without_ep_axis():
    mesh = _make_dense_mesh()
    tokens = max(8, len(jax.devices()) * 8)
    hidden_dim = 32
    intermediate_dim = 64
    num_experts = 4
    topk = 2

    with jax.set_mesh(mesh):
        x, selected_experts, combine_weights, w_up_gate, w_down = _make_inputs(
            key=jax.random.key(0),
            tokens=tokens,
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            num_experts=num_experts,
            topk=topk,
        )

        out = moe_mlp(
            x,
            selected_experts,
            combine_weights,
            w_up_gate,
            w_down,
            activation=ActivationFunctionEnum.silu,
            mesh=None,
        )
        assert out.shape == (tokens, hidden_dim)
        assert jnp.isfinite(out).all()
        assert getattr(out.sharding, "spec", None) == P("data")

        jit_fn = jax.jit(
            lambda x, sel, cw, up_gate, down: moe_mlp(
                x, sel, cw, up_gate, down, activation=ActivationFunctionEnum.silu, mesh=None
            )
        )
        out_jit = jit_fn(x, selected_experts, combine_weights, w_up_gate, w_down)
        np.testing.assert_allclose(np.asarray(out), np.asarray(out_jit), rtol=1e-5, atol=1e-5)


def test_moe_mlp_default_matches_explicit_ring_without_ep_axis():
    x, selected_experts, combine_weights, w_up_gate, w_down = _make_inputs(
        key=jax.random.key(8),
        tokens=16,
        hidden_dim=16,
        intermediate_dim=24,
        num_experts=8,
        topk=2,
    )

    y_default = moe_mlp(x, selected_experts, combine_weights, w_up_gate, w_down, mesh=None)
    y_ring = moe_mlp(x, selected_experts, combine_weights, w_up_gate, w_down, implementation="ring", mesh=None)
    np.testing.assert_allclose(np.asarray(y_default), np.asarray(y_ring), rtol=1e-5, atol=1e-5)


@pytest.mark.tpu
def test_moe_mlp_padding_matches_compact_value_and_gradients():
    x, selected_experts, combine_weights, w_up_gate, w_down = _make_inputs(
        key=jax.random.key(52),
        tokens=6,
        hidden_dim=8,
        intermediate_dim=12,
        num_experts=4,
        topk=2,
    )
    token_valid = jnp.array([True, False, True, True, False, True])
    valid_indices = jnp.array([0, 2, 3, 5], dtype=jnp.int32)
    cotangent = jax.random.normal(jax.random.key(53), x.shape)

    def padded_output(x, w_up_gate, w_down):
        return moe_mlp(
            x,
            selected_experts,
            combine_weights,
            w_up_gate,
            w_down,
            token_valid=token_valid,
            implementation="scatter",
            report_capacity_overflow=True,
        )

    compact_x = x[valid_indices]
    compact_selected_experts = selected_experts[valid_indices]
    compact_combine_weights = combine_weights[valid_indices]

    def compact_output(x, w_up_gate, w_down):
        return moe_mlp(
            x,
            compact_selected_experts,
            compact_combine_weights,
            w_up_gate,
            w_down,
            implementation="scatter",
        )

    actual, overflow = padded_output(x, w_up_gate, w_down)
    expected_compact = compact_output(compact_x, w_up_gate, w_down)
    expected = jnp.zeros_like(actual).at[valid_indices].set(expected_compact)
    actual_gradients = jax.grad(
        lambda x, w_up_gate, w_down: jnp.sum(padded_output(x, w_up_gate, w_down)[0] * cotangent),
        argnums=(0, 1, 2),
    )(x, w_up_gate, w_down)
    expected_gradients = jax.grad(
        lambda x, w_up_gate, w_down: jnp.sum(compact_output(x, w_up_gate, w_down) * cotangent[valid_indices]),
        argnums=(0, 1, 2),
    )(compact_x, w_up_gate, w_down)

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual_gradients[0][valid_indices], expected_gradients[0], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(actual_gradients[0][~token_valid], jnp.zeros((2, x.shape[1])))
    for actual_gradient, expected_gradient in zip(actual_gradients[1:], expected_gradients[1:], strict=True):
        np.testing.assert_allclose(actual_gradient, expected_gradient, rtol=1e-5, atol=1e-5)
    assert int(overflow.dropped) == 0
    assert int(overflow.padding_skipped) == 4


@pytest.mark.tpu
def test_moe_mlp_all_padding_has_no_expert_output_or_gradients():
    x, selected_experts, combine_weights, w_up_gate, w_down = _make_inputs(
        key=jax.random.key(54),
        tokens=4,
        hidden_dim=8,
        intermediate_dim=12,
        num_experts=4,
        topk=2,
    )
    token_valid = jnp.zeros((x.shape[0],), dtype=jnp.bool_)

    def loss(x, w_up_gate, w_down):
        out, _ = moe_mlp(
            x,
            selected_experts,
            combine_weights,
            w_up_gate,
            w_down,
            token_valid=token_valid,
            implementation="scatter",
            report_capacity_overflow=True,
        )
        return jnp.sum(out), out

    gradients, out = jax.grad(loss, argnums=(0, 1, 2), has_aux=True)(x, w_up_gate, w_down)
    _, overflow = moe_mlp(
        x,
        selected_experts,
        combine_weights,
        w_up_gate,
        w_down,
        token_valid=token_valid,
        implementation="scatter",
        report_capacity_overflow=True,
    )

    np.testing.assert_array_equal(out, jnp.zeros_like(out))
    for gradient in gradients:
        np.testing.assert_array_equal(gradient, jnp.zeros_like(gradient))
    assert int(overflow.dropped) == 0
    assert int(overflow.padding_skipped) == x.shape[0] * selected_experts.shape[1]


@pytest.mark.parametrize(
    "count, factor, divisor, expected",
    [
        (130_967_264, 1.15, 64, 2_353_319),
        (33_554_256, 1.15, 64, 602_929),
        (16_777_217, 1.0, 1, 16_777_217),
        (7680, 4.05, 8, 3888),
        (0, 1.15, 64, 0),
    ],
)
def test_scaled_capacity_preserves_large_assignment_counts(count, factor, divisor, expected):
    def capacity(assignments):
        return _scaled_capacity(
            assignments,
            capacity_factor=factor,
            divisor=divisor,
            minimum=0,
            maximum=max(expected + 1, 1),
        )

    assert int(jax.jit(capacity)(jnp.int32(count))) == expected


def test_scaled_capacity_preserves_buffer_and_empty_demand_bounds():
    capacity = jax.jit(
        lambda count: _scaled_capacity(count, capacity_factor=1.15, divisor=64, minimum=6, maximum=2_000_000)
    )
    assert int(capacity(jnp.int32(0))) == 6
    assert int(capacity(jnp.int32(130_967_264))) == 2_000_000


def test_deepep_local_assignment_packing_uses_local_expert_ids():
    recv_x = jnp.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ],
        dtype=jnp.float32,
    )
    recv_topk_idx = jnp.array(
        [
            [0, 1],
            [1, -1],
            [0, 0],
        ],
        dtype=jnp.int32,
    )
    recv_topk_weights = jnp.array(
        [
            [0.1, 0.2],
            [0.3, 0.0],
            [0.4, 0.5],
        ],
        dtype=jnp.float32,
    )

    local_assignments = _pack_deepep_local_assignments(
        recv_x,
        recv_topk_idx,
        recv_topk_weights,
        local_experts=2,
        num_recv_tokens=jnp.array(2, dtype=jnp.int32),
    )

    np.testing.assert_array_equal(np.asarray(local_assignments.local_group_sizes), np.array([1, 2], dtype=np.int32))
    np.testing.assert_array_equal(
        np.asarray(local_assignments.recv_token_indices[:3]),
        np.array([0, 0, 1], dtype=np.int32),
    )
    np.testing.assert_allclose(
        np.asarray(local_assignments.x_dispatch[:3]),
        np.array([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        rtol=0,
        atol=0,
    )
    np.testing.assert_allclose(
        np.asarray(local_assignments.assignment_weights[:3]),
        np.array([0.1, 0.2, 0.3], dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(np.asarray(local_assignments.x_dispatch[3:]), 0, rtol=0, atol=0)
    np.testing.assert_allclose(np.asarray(local_assignments.assignment_weights[3:]), 0, rtol=0, atol=0)


@pytest.mark.parametrize("topk", [1, 2, 8])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("drop_every", [0, 3], ids=["all-accepted", "some-dropped"])
def test_dispatch_gradient_sums_each_tokens_accepted_assignments(topk, dtype, drop_every):
    tokens, hidden = 7, 3
    indices = np.random.default_rng(1).permutation(tokens * topk).astype(np.int32)
    accepted = np.ones((tokens, topk), dtype=bool)
    if drop_every:
        accepted.reshape(-1)[::drop_every] = False
    positions = np.argsort(indices)
    x = jnp.arange(tokens * hidden, dtype=dtype).reshape(tokens, hidden)
    cotangent = np.arange(tokens * topk * hidden, dtype=np.float32).reshape(tokens * topk, hidden) / 256
    # The transport never writes a dropped slot's cotangent row, so it may hold anything.
    cotangent[positions[~accepted.reshape(-1)]] = np.nan
    cotangent = jnp.asarray(cotangent, dtype=dtype)

    @jax.jit
    def evaluate(x, cotangent):
        output, backward = jax.vjp(
            lambda value: _gather_dispatch_rows(value, jnp.asarray(indices), jnp.asarray(accepted, jnp.float32), topk),
            x,
        )
        return output, backward(cotangent)[0]

    actual_output, actual_gradient = evaluate(x, cotangent)
    expected_gradient = np.zeros((tokens, hidden), dtype=np.float32)
    kept = accepted.reshape(-1)[indices]  # per sorted row
    np.add.at(expected_gradient, indices[kept] // topk, np.asarray(cotangent, dtype=np.float32)[kept])
    # Only the accepted slots are specified; the GPU path never writes the others.
    np.testing.assert_array_equal(np.asarray(actual_output)[kept], np.asarray(x)[indices // topk][kept])
    np.testing.assert_array_equal(np.asarray(actual_gradient), np.asarray(expected_gradient, dtype=dtype))


def test_accepted_assignments_keep_each_groups_accepted_prefix():
    num_experts, tokens, topk = 5, 9, 2
    rng = np.random.default_rng(3)
    selected = rng.integers(0, num_experts, size=tokens * topk).astype(np.int32)
    selected[[4, 11]] = num_experts  # invalid assignments
    group_sizes = np.bincount(selected, minlength=num_experts + 1)[:num_experts].astype(np.int32)
    accepted_sizes = np.minimum(group_sizes, [0, 1, 2, 9, 3]).astype(np.int32)
    sorted_indices = np.argsort(selected, kind="stable").astype(np.int32)

    actual = jax.jit(_accepted_assignments)(
        jnp.asarray(selected), jnp.asarray(sorted_indices), jnp.asarray(group_sizes), jnp.asarray(accepted_sizes)
    )

    expected = np.zeros(tokens * topk, dtype=bool)
    for expert in range(num_experts):
        members = sorted_indices[selected[sorted_indices] == expert]
        expected[members[: accepted_sizes[expert]]] = True
    np.testing.assert_array_equal(np.asarray(actual), expected)


def test_combine_skips_dropped_rows_and_differentiates_accepted_zero_weights():
    tokens, topk, hidden = 6, 3, 4
    rng = np.random.default_rng(4)
    sorted_indices = rng.permutation(tokens * topk).astype(np.int32)
    weights = rng.random((tokens, topk)).astype(np.float32)
    accepted = np.ones((tokens, topk), dtype=bool)
    accepted[[0, 2, 5], [1, 0, 2]] = False
    # Accepted assignments with weight zero still have the weight gradient <dout, y>.
    weights[[1, 4], [2, 0]] = 0
    rows = rng.standard_normal((tokens * topk, hidden)).astype(np.float32)
    cotangent = rng.standard_normal((tokens, hidden)).astype(np.float32)
    # Assignment a's row sits at sorted position positions[a].
    positions = np.argsort(sorted_indices).reshape(tokens, topk)
    expected = np.einsum("tkh,tk->th", rows[positions], np.where(accepted, weights, 0))
    expected_weight_gradient = np.where(accepted, np.einsum("th,tkh->tk", cotangent, rows[positions]), 0)
    # A dropped slot's row is never written, so it may hold anything.
    rows[positions[~accepted]] = np.nan

    def combine(weights):
        # As in the ragged MoE, the `where` zeroes the dropped weights and discards their gradients.
        return _unpermute_from_global_expert(
            jnp.asarray(rows),
            jnp.asarray(sorted_indices),
            jnp.where(accepted, weights, 0),
            jnp.asarray(accepted),
            tokens_per_shard=tokens,
            topk=topk,
        )

    actual, pullback = jax.vjp(jax.jit(combine), jnp.asarray(weights))
    (actual_weight_gradient,) = pullback(jnp.asarray(cotangent))

    np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(actual_weight_gradient), expected_weight_gradient, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("topk", [2, 4])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("pair_capacity", [3, 12], ids=["sender-drops", "spare-rows"])
def test_ring_filtered_slot_weights_gradient_matches_autodiff(topk, dtype, pair_capacity):
    tokens, num_experts, local_experts = 12, 8, 2
    ep_size = num_experts // local_experts
    send_rows = ep_size * pair_capacity
    rng = np.random.default_rng(5)
    selected = np.stack([rng.choice(num_experts, size=topk, replace=False) for _ in range(tokens)]).astype(np.int32)
    token_valid = np.ones(tokens, dtype=bool)
    token_valid[[2, 7]] = False

    # Each destination shard owns a block of pair_capacity rows, filled first come, first served by token.
    source = np.full(send_rows, tokens, dtype=np.int32)
    on_destination = np.zeros((send_rows, topk), dtype=bool)
    assignment_slot = np.full((tokens, topk), send_rows, dtype=np.int32)
    filled = np.zeros(ep_size, dtype=np.int32)
    for t in np.flatnonzero(token_valid):
        for shard in np.unique(selected[t] // local_experts):
            if filled[shard] == pair_capacity:
                continue
            row = shard * pair_capacity + filled[shard]
            filled[shard] += 1
            source[row] = t
            ks = selected[t] // local_experts == shard
            on_destination[row, ks] = True
            assignment_slot[t, ks] = row
    dropped = (assignment_slot == send_rows) & token_valid[:, None]
    # Each case exercises its layout: some assignments dropped, or some rows left empty.
    assert dropped.any() if pair_capacity == 3 else (source == tokens).any()

    safe_source = jnp.asarray(np.minimum(source, tokens - 1))
    on_destination = jnp.asarray(on_destination)
    assignment_slot = jnp.asarray(assignment_slot)
    weights = jnp.asarray(rng.random((tokens, topk)), dtype=dtype)
    # Nonzero everywhere, so a gradient read from a masked cell would show up.
    cotangent = jnp.asarray(rng.standard_normal((send_rows, topk)), dtype=jnp.float32)

    def gradient(fn):
        _, pullback = jax.vjp(lambda w: fn(w, safe_source, on_destination, assignment_slot), weights)
        return pullback(cotangent)[0]

    actual = jax.jit(lambda: gradient(_slot_weights))()
    expected = jax.jit(lambda: gradient(_slot_weights.__wrapped__))()

    assert actual.dtype == dtype
    np.testing.assert_array_equal(np.asarray(actual, np.float32), np.asarray(expected, np.float32))
    np.testing.assert_array_equal(np.asarray(actual, np.float32)[dropped | ~token_valid[:, None]], 0)


def test_portable_expert_mlp_backward_ignores_rows_past_the_active_count():
    capacity, hidden, inter, experts = 10, 4, 6, 2
    active_group_sizes = jnp.asarray([3, 4], dtype=jnp.int32)
    physical_group_sizes = jnp.asarray([3, 7], dtype=jnp.int32)
    k_x, k_w13, k_w2, k_ct = jax.random.split(jax.random.key(5), 4)
    x = jax.random.normal(k_x, (capacity, hidden))
    w13 = jax.random.normal(k_w13, (experts, hidden, 2 * inter))
    w2 = jax.random.normal(k_w2, (experts, inter, hidden))
    cotangent = jax.random.normal(k_ct, (capacity, hidden))
    # Rows 7.. are past the active count: their input rows and output cotangent rows are unspecified.
    x_unspecified = x.at[7:].set(jnp.nan)
    cotangent_unspecified = cotangent.at[7:].set(jnp.nan)

    expert_mlp = _RaggedDotExpertMlp(jax.nn.silu, routing_weight_gradient=_RoutingWeightGradient.EXACT)

    def run(x, cotangent):
        out, residuals = expert_mlp.forward(x, w13, w2, physical_group_sizes, active_group_sizes)
        return out, expert_mlp.backward(residuals, cotangent)

    clean_out, (clean_dx, clean_dw13, clean_dw2, clean_output_dot) = run(x.at[7:].set(0), cotangent.at[7:].set(0))
    out, (dx, dw13, dw2, output_dot) = run(x_unspecified, cotangent_unspecified)

    np.testing.assert_array_equal(np.asarray(out[:7]), np.asarray(clean_out[:7]))
    np.testing.assert_array_equal(np.asarray(dx[:7]), np.asarray(clean_dx[:7]))
    np.testing.assert_array_equal(np.asarray(dw13), np.asarray(clean_dw13))
    np.testing.assert_array_equal(np.asarray(dw2), np.asarray(clean_dw2))
    np.testing.assert_array_equal(np.asarray(output_dot[:7]), np.asarray(clean_output_dot[:7]))
    # The row dot is the gradient of a per-row output scale, <y, dy>.
    np.testing.assert_allclose(
        np.asarray(clean_output_dot[:7]),
        np.sum(np.asarray(clean_out[:7]) * np.asarray(cotangent[:7]), axis=-1),
        rtol=1e-5,
        atol=1e-5,
    )


def test_prepare_moe_dispatch_indices_match_materialized_dispatch():
    x, selected_experts, combine_weights, _w_up_gate, _w_down = _make_inputs(
        key=jax.random.key(28),
        tokens=20,
        hidden_dim=16,
        intermediate_dim=24,
        num_experts=5,
        topk=2,
    )

    token_valid = jnp.ones((x.shape[0],), dtype=jnp.bool_)
    x_sort, w_sort, token_ids_sort, group_sizes = _prepare_moe_dispatch(
        x,
        selected_experts,
        combine_weights,
        token_valid,
        num_experts=5,
    )
    token_ids_from_indices, dispatch_positions, index_group_sizes, sorted_assignment_ids = (
        _prepare_moe_dispatch_indices_with_assignment_ids(
            selected_experts,
            token_valid,
            num_experts=5,
        )
    )

    np.testing.assert_array_equal(np.asarray(token_ids_from_indices), np.asarray(token_ids_sort))
    np.testing.assert_array_equal(np.asarray(index_group_sizes), np.asarray(group_sizes))
    np.testing.assert_allclose(np.asarray(x[token_ids_from_indices]), np.asarray(x_sort), rtol=0, atol=0)

    dispatch_weights = combine_weights.reshape(-1)
    np.testing.assert_allclose(
        np.asarray(dispatch_weights[sorted_assignment_ids].astype(x.dtype)),
        np.asarray(w_sort),
        rtol=0,
        atol=0,
    )

    expected_sorted_positions = np.arange(selected_experts.size, dtype=np.int32)
    flat_dispatch_positions = np.asarray(dispatch_positions).reshape(-1)
    np.testing.assert_array_equal(
        flat_dispatch_positions[np.asarray(sorted_assignment_ids)], expected_sorted_positions
    )


def _arange_w13(dtype, *, experts: int = 2, hidden: int = 3, moe_dim: int = 4) -> jax.Array:
    values = jnp.arange(experts * hidden * 2 * moe_dim, dtype=jnp.float32)
    return values.reshape(experts, hidden, 2 * moe_dim).astype(dtype)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_interleave_places_gate_and_up_in_alternating_columns(dtype):
    moe_dim = 4
    w13 = _arange_w13(dtype, moe_dim=moe_dim)

    interleaved = _interleave_gate_up(w13, moe_dim)

    assert interleaved.shape == w13.shape
    assert interleaved.dtype == w13.dtype
    np.testing.assert_array_equal(np.asarray(interleaved[..., 0::2]), np.asarray(w13[..., :moe_dim]))
    np.testing.assert_array_equal(np.asarray(interleaved[..., 1::2]), np.asarray(w13[..., moe_dim:]))


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_deinterleave_matches_the_interleave_transpose(dtype):
    moe_dim = 4
    w13 = _arange_w13(dtype, moe_dim=moe_dim)
    cotangent = (jnp.arange(w13.size, dtype=jnp.float32).reshape(w13.shape) / 7).astype(dtype)

    _, transpose = jax.vjp(lambda w: _interleave_gate_up(w, moe_dim), w13)
    (expected,) = transpose(cotangent)

    np.testing.assert_array_equal(np.asarray(_deinterleave_gate_up(cotangent)), np.asarray(expected))
    np.testing.assert_array_equal(
        np.asarray(_deinterleave_gate_up(_interleave_gate_up(w13, moe_dim))), np.asarray(w13)
    )


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_the_interleave_transpose_de_interleaves_the_cotangent(dtype):
    # `bitcast_convert_type` has no AD rule, so the pack carries a hand-written VJP. Its
    # correctness is what keeps `dw13` pointing at the right half of the fused weight.
    gate = _arange_w13(dtype, moe_dim=4)[..., :4]
    up = -gate
    # The cotangent carries the interleaved layout, one value per output element.
    cotangent = _arange_w13(dtype, moe_dim=4)

    _, vjp = jax.vjp(_interleave_halves, gate, up)
    gate_ct, up_ct = vjp(cotangent)

    np.testing.assert_array_equal(np.asarray(gate_ct), np.asarray(cotangent[..., 0::2]))
    np.testing.assert_array_equal(np.asarray(up_ct), np.asarray(cotangent[..., 1::2]))


@pytest.mark.parametrize(
    ("dtype", "max_abs_error", "mean_abs_error"),
    [(jnp.bfloat16, 8e-3, 5e-4), (jnp.float32, 2e-7, 2e-8)],
)
def test_swiglu_backward_matches_autodiff_of_the_forward(dtype, max_abs_error, mean_abs_error):
    tokens, moe_dim = 5, 4
    gu = jnp.linspace(-2.0, 2.0, tokens * 2 * moe_dim, dtype=jnp.float32).reshape(tokens, 2 * moe_dim).astype(dtype)
    dh = jnp.linspace(1.0, -1.0, tokens * moe_dim, dtype=jnp.float32).reshape(tokens, moe_dim).astype(dtype)

    def swiglu(x):
        gate, up = x[:, 0::2], x[:, 1::2]
        return jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)

    expected = jax.vjp(swiglu, gu)[1](dh.astype(jnp.float32))[0]

    actual = _swiglu_gate_up_backward(gu, dh)

    assert actual.dtype == gu.dtype
    error = np.abs(np.asarray(actual, dtype=np.float32) - np.asarray(expected, dtype=np.float32))
    assert np.max(error) <= max_abs_error
    assert np.mean(error) <= mean_abs_error


def test_moe_expert_mlp_init_matches_across_backends():
    k_mlp = jax.random.key(26)
    hidden_dim = 16
    intermediate_dim = 24
    num_experts = 4

    scatter_mlp = MoEExpertMlp.init(
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        initializer_std=0.02,
        key=k_mlp,
        implementation="scatter",
    )
    sonic_mlp = MoEExpertMlp.init(
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        initializer_std=0.02,
        key=k_mlp,
        implementation="sonic",
    )

    np.testing.assert_allclose(
        np.asarray(sonic_mlp.w_gate),
        np.asarray(scatter_mlp.w_gate),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(sonic_mlp.w_up),
        np.asarray(scatter_mlp.w_up),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(np.asarray(sonic_mlp.w_down), np.asarray(scatter_mlp.w_down), rtol=1e-5, atol=1e-5)


def test_moe_mlp_sonic_backend_reports_missing_optional_dependencies():
    optional_modules = ("jax_triton", "triton")
    if all(importlib.util.find_spec(module) is not None for module in optional_modules):
        pytest.skip("raw Sonic optional dependencies are installed in this environment")

    x, selected_experts, combine_weights, w_up_gate, w_down = _make_inputs(
        key=jax.random.key(20),
        tokens=8,
        hidden_dim=8,
        intermediate_dim=12,
        num_experts=4,
        topk=2,
    )

    with pytest.raises(ImportError, match="implementation='sonic' requires jax-triton and triton"):
        moe_mlp(
            x,
            selected_experts,
            combine_weights,
            w_up_gate,
            w_down,
            mesh=None,
            implementation="sonic",
        )


def test_sonic_gather_sum_matches_jax_reference_on_gpu():
    _skip_without_sonic_gpu_runtime()
    tokens = 32
    topk = 2
    hidden_dim = 64
    num_experts = 8
    selected_experts = _make_unique_topk_experts(tokens=tokens, topk=topk, num_experts=num_experts)
    combine_weights = jax.nn.softmax(
        jax.random.normal(jax.random.key(29), (tokens, topk), dtype=jnp.float32),
        axis=-1,
    )
    dispatch_output = jax.random.normal(jax.random.key(30), (tokens * topk, hidden_dim), dtype=jnp.float32)
    _token_ids, dispatch_positions, _group_sizes, _assignment_ids = _prepare_moe_dispatch_indices_with_assignment_ids(
        selected_experts,
        jnp.ones((tokens,), dtype=jnp.bool_),
        num_experts=num_experts,
    )

    @jax.jit
    def gather_sum(dispatch_output, dispatch_positions, combine_weights):
        return (
            sonic_gather_sum(dispatch_output, dispatch_positions, combine_weights),
            _gather_sum_reference(dispatch_output, dispatch_positions, combine_weights),
        )

    sonic_out, reference_out = gather_sum(dispatch_output, dispatch_positions, combine_weights)
    sonic_out.block_until_ready()
    reference_out.block_until_ready()
    np.testing.assert_allclose(np.asarray(sonic_out), np.asarray(reference_out), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("weighted", [False, True], ids=["copy", "weighted"])
def test_sonic_scatter_rows_matches_gather_on_kept_rows_on_gpu(weighted):
    _skip_without_sonic_gpu_runtime()
    tokens, topk, hidden = 64, 8, 320
    rng = np.random.default_rng(5)
    x = jnp.asarray(rng.standard_normal((tokens, hidden), dtype=np.float32), jnp.bfloat16)
    sorted_indices = rng.permutation(tokens * topk).astype(np.int32)
    positions = np.argsort(sorted_indices).astype(np.int32).reshape(tokens, topk)
    keep = rng.random((tokens, topk)) < 0.8
    weights = np.where(rng.random((tokens, topk)) < 0.1, 0.0, rng.random((tokens, topk))).astype(np.float32)

    actual = jax.jit(
        lambda x, positions, keep, weights: sonic_scatter_rows(
            x, positions, keep, rows=tokens * topk, weights=weights if weighted else None
        )
    )(x, jnp.asarray(positions), jnp.asarray(keep), jnp.asarray(weights))

    sorted_rows = np.asarray(x, np.float32)[sorted_indices // topk]
    if weighted:
        sorted_rows = sorted_rows * weights.reshape(-1)[sorted_indices][:, None]
    expected = np.asarray(jnp.asarray(sorted_rows, jnp.bfloat16))
    kept = keep.reshape(-1)[sorted_indices]
    np.testing.assert_array_equal(np.asarray(actual)[kept].view(np.uint16), expected[kept].view(np.uint16))


# 0xFFFFFFFF is the negative NaN whose total-order key is the smallest int32.
_TOP_K_SPECIAL_VALUES = np.array(
    [0x00000000, 0x80000000, 0x7F800000, 0xFF800000]  # signed zeros and infinities
    + [0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF800001, 0x7FFFFFFF, 0xFFFFFFFF],  # NaNs of either sign
    np.uint32,
).view(np.float32)


def _top_k_adversarial_rows(rows: int, width: int, seed: int) -> jax.Array:
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((rows, width)).astype(np.float32)
    values[0::5] = rng.integers(0, 3, size=values[0::5].shape)  # heavy ties
    values[1::5] = np.where(rng.random(values[1::5].shape) < 0.5, -0.0, 0.0)  # signed zeros
    values[2::5] = np.where(
        rng.random(values[2::5].shape) < 0.3, rng.choice(_TOP_K_SPECIAL_VALUES, values[2::5].shape), values[2::5]
    )
    values[3::5] = rng.choice(_TOP_K_SPECIAL_VALUES, values[3::5].shape)
    values[4] = _TOP_K_SPECIAL_VALUES[-1]  # every key ties with the smallest int32
    return jnp.asarray(values)


# Widths cover one tile, exact or padded, and three tiles, exact (384) or padded (37). k = 37 runs the
# steps in a loop rather than unrolled.
_TOP_K_CASES = [
    (61, 1, 1),
    (61, 7, 7),
    (97, 37, 9),
    (61, 37, 37),
    (61, 100, 9),
    (61, 128, 9),
    (61, 256, 9),
    (97, 384, 9),
    (64, 384, 8),
    (61, 1000, 9),
    (61, 1023, 9),
]


def test_top_k_indices_run_inside_a_checking_shard_map_on_gpu():
    # The hero calls the kernel per token shard, inside a shard_map that checks varying axes.
    _skip_without_sonic_gpu_runtime()
    devices = jax.devices()
    mesh = Mesh(np.asarray(devices), ("data",), axis_types=(AxisType.Explicit,))
    values = _top_k_adversarial_rows(16 * len(devices), 384, seed=11)

    with jax.set_mesh(mesh):
        actual = jax.jit(
            jax.shard_map(
                lambda local: top_k_indices(local, 9),
                mesh=mesh,
                in_specs=P("data", None),
                out_specs=P("data", None),
            )
        )(jax.sharding.reshard(values, P("data", None)))

    expected = jax.jit(lambda v: jax.lax.top_k(v, 9)[1])(values)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.parametrize(("rows", "width", "k"), _TOP_K_CASES)
def test_top_k_indices_match_lax_top_k_on_gpu(rows, width, k):
    _skip_without_sonic_gpu_runtime()
    values = _top_k_adversarial_rows(rows, width, seed=width)

    actual = jax.jit(lambda v: top_k_indices(v, k))(values)

    expected = jax.jit(lambda v: jax.lax.top_k(v, k)[1])(values)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_moe_mlp_sonic_matches_jax_gather_reference_on_gpu():
    _skip_without_sonic_gpu_runtime()
    tokens = 512
    hidden_dim = 128
    intermediate_dim = 256
    num_experts = 8
    topk = 2
    k_x, k_logits, k_w13, k_w2 = jax.random.split(jax.random.key(31), 4)
    dtype = jnp.bfloat16
    x = jax.random.normal(k_x, (tokens, hidden_dim), dtype=dtype)
    selected_experts = _make_unique_topk_experts(tokens=tokens, topk=topk, num_experts=num_experts)
    combine_weights = jax.nn.softmax(
        jax.random.normal(k_logits, (tokens, topk), dtype=jnp.float32),
        axis=-1,
    )
    w_up_gate = jax.random.normal(k_w13, (num_experts, hidden_dim, 2 * intermediate_dim), dtype=dtype)
    w_down = jax.random.normal(k_w2, (num_experts, intermediate_dim, hidden_dim), dtype=dtype)

    @jax.jit
    def run_moe_with_reference(x, selected_experts, combine_weights, w_up_gate, w_down):
        token_ids, dispatch_positions, group_sizes, _assignment_ids = (
            _prepare_moe_dispatch_indices_with_assignment_ids(
                selected_experts,
                jnp.ones((tokens,), dtype=jnp.bool_),
                num_experts=num_experts,
            )
        )
        x_dispatch = x[token_ids]
        w13_dispatch = ragged_dot(x_dispatch, w_up_gate, group_sizes)
        gate_dispatch, up_dispatch = grug_moe.split_moe_w13_output(
            w13_dispatch,
            intermediate_dim=intermediate_dim,
            interleaved=False,
        )
        dispatch_out = ragged_dot(jax.nn.silu(gate_dispatch) * up_dispatch, w_down, group_sizes)
        reference_out = _gather_sum_reference(dispatch_out, dispatch_positions, combine_weights)
        sonic_out = moe_mlp(
            x,
            selected_experts,
            combine_weights,
            w_up_gate,
            w_down,
            activation=ActivationFunctionEnum.silu,
            implementation="sonic",
            mesh=None,
        )
        return sonic_out, reference_out

    sonic_out, reference_out = run_moe_with_reference(x, selected_experts, combine_weights, w_up_gate, w_down)
    sonic_out.block_until_ready()
    reference_out.block_until_ready()
    max_abs = jnp.max(jnp.abs(sonic_out.astype(jnp.float32) - reference_out.astype(jnp.float32)))
    assert float(max_abs) <= 64.0


def test_moe_expert_mlp_init_uses_logical_weight_pspecs():
    mesh = _make_dense_mesh()
    pspecs = MoEExpertMlpPspecs(expert=None, hidden="data", intermediate="model")

    with jax.set_mesh(mesh):
        mlp = MoEExpertMlp.init(
            num_experts=4,
            hidden_dim=16,
            intermediate_dim=24,
            initializer_std=0.02,
            key=jax.random.key(27),
            implementation="sonic",
            pspecs=pspecs,
        )

    assert mlp.w_gate.sharding.spec == P(None, "data", "model")
    assert mlp.w_up.sharding.spec == P(None, "data", "model")
    assert mlp.w_down.sharding.spec == P(None, "model", "data")


@pytest.mark.parametrize(
    "implementation",
    [
        "ring",
        "ring_gather_combine",
        "ring_filtered",
        "ragged_all_to_all",
        "fixed_all_to_all",
        "fixed_pooled_wave_all_to_all",
    ],
)
def test_moe_ep_path_lowers_on_abstract_mesh(implementation: MoeImplementation):
    mesh = _make_abstract_moe_mesh(data=2, expert=2, model=1)

    tokens = 16
    hidden_dim = 32
    intermediate_dim = 64
    num_experts = 4
    topk = 2

    with _reset_abstract_mesh(), use_abstract_mesh(mesh):
        x = jax.ShapeDtypeStruct(
            shape=(tokens, hidden_dim),
            dtype=jnp.float32,
            sharding=NamedSharding(mesh, P(("data", "expert"), None)),
        )
        selected_experts = jax.ShapeDtypeStruct(
            shape=(tokens, topk),
            dtype=jnp.int32,
            sharding=NamedSharding(mesh, P(("data", "expert"), None)),
        )
        combine_weights = jax.ShapeDtypeStruct(
            shape=(tokens, topk),
            dtype=jnp.float32,
            sharding=NamedSharding(mesh, P(("data", "expert"), None)),
        )
        token_valid = jax.ShapeDtypeStruct(
            shape=(tokens,),
            dtype=jnp.bool_,
            sharding=NamedSharding(mesh, P(("data", "expert"))),
        )
        w_up_gate = jax.ShapeDtypeStruct(
            shape=(num_experts, hidden_dim, 2 * intermediate_dim),
            dtype=jnp.float32,
            sharding=NamedSharding(mesh, P("expert", None, None)),
        )
        w_down = jax.ShapeDtypeStruct(
            shape=(num_experts, intermediate_dim, hidden_dim),
            dtype=jnp.float32,
            sharding=NamedSharding(mesh, P("expert", None, None)),
        )

        def f(x, sel, cw, valid, up_gate, down):
            return moe_mlp(
                x,
                sel,
                cw,
                up_gate,
                down,
                token_valid=valid,
                activation=ActivationFunctionEnum.silu,
                implementation=implementation,
                mesh=mesh,
                pooled_transport_capacity_factor=(
                    1.05 if implementation in _TRANSPORT_CAPACITY_MOE_IMPLEMENTATIONS else None
                ),
                num_expert_waves=1,
            )

        platform = jax.devices()[0].platform if jax.devices() else jax.default_backend()
        lowered = (
            jax.jit(f)
            .trace(x, selected_experts, combine_weights, token_valid, w_up_gate, w_down)
            .lower(lowering_platforms=(platform,))
        )
        assert lowered is not None


@pytest.mark.tpu
def test_fixed_all_to_all_drops_assignments_over_capacity():
    mesh = Mesh(
        np.asarray([jax.devices()[0]]),
        axis_names=("expert",),
        axis_types=(AxisType.Explicit,),
    )
    tokens = 4
    hidden_dim = 4
    intermediate_dim = 6
    num_experts = 2
    topk = 2
    x, _, combine_weights, w_up_gate, w_down = _make_inputs(
        key=jax.random.key(41),
        tokens=tokens,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        topk=topk,
    )
    selected_experts = jnp.tile(jnp.arange(topk, dtype=jnp.int32), (tokens, 1))

    def fixed_a2a(x, selected_experts, combine_weights, w_up_gate, w_down):
        return _moe_mlp_ep_fixed_a2a_local(
            x,
            selected_experts,
            combine_weights,
            jnp.ones((tokens,), dtype=jnp.bool_),
            w_up_gate,
            w_down,
            activation_fn=jax.nn.silu,
            num_experts=num_experts,
            capacity_factor=0.5,
            token_sharding_axes=("expert",),
        )

    sharded_fixed_a2a = jax.shard_map(
        fixed_a2a,
        mesh=mesh,
        in_specs=(P(), P(), P(), P(), P()),
        out_specs=(P(), CapacityDrops(sender_dropped=P(), receiver_dropped=P())),
        check_vma=False,
    )
    with jax.set_mesh(mesh), jax.default_matmul_precision("highest"):
        actual, overflow = jax.jit(sharded_fixed_a2a)(x, selected_experts, combine_weights, w_up_gate, w_down)

    keep = jnp.asarray([[True, True], [True, True], [False, False], [False, False]])

    def dense_output(x, w_up_gate, w_down):
        return _dense_moe_output(x, selected_experts, combine_weights * keep, w_up_gate, w_down)

    cotangent = jax.random.normal(jax.random.key(42), x.shape)
    with jax.set_mesh(mesh), jax.default_matmul_precision("highest"):
        actual_gradients = jax.jit(
            jax.grad(
                lambda x, w_up_gate, w_down: jnp.sum(
                    sharded_fixed_a2a(x, selected_experts, combine_weights, w_up_gate, w_down)[0] * cotangent
                ),
                argnums=(0, 1, 2),
            )
        )(x, w_up_gate, w_down)

        expected = jax.jit(dense_output)(x, w_up_gate, w_down)
        expected_gradients = jax.jit(
            jax.grad(
                lambda x, w_up_gate, w_down: jnp.sum(dense_output(x, w_up_gate, w_down) * cotangent),
                argnums=(0, 1, 2),
            )
        )(x, w_up_gate, w_down)

    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-5)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        np.testing.assert_allclose(
            np.asarray(actual_gradient),
            np.asarray(expected_gradient),
            rtol=1e-5,
            atol=1e-5,
        )
    assert int(overflow.sender_dropped) == 4
    assert int(overflow.receiver_dropped) == 0


@pytest.mark.tpu
def test_fixed_all_to_all_padding_does_not_change_capacity_acceptance():
    mesh = _make_single_expert_mesh()
    x, _, combine_weights, w_up_gate, w_down = _make_inputs(
        key=jax.random.key(55),
        tokens=6,
        hidden_dim=4,
        intermediate_dim=6,
        num_experts=2,
        topk=2,
    )
    selected_experts = jnp.tile(jnp.arange(2, dtype=jnp.int32), (x.shape[0], 1))
    token_valid = jnp.array([True, False, True, True, False, True])
    valid_indices = jnp.array([0, 2, 3, 5], dtype=jnp.int32)
    cotangent = jax.random.normal(jax.random.key(56), x.shape)

    def fixed_a2a(x, selected_experts, combine_weights, token_valid, w_up_gate, w_down):
        return _moe_mlp_ep_fixed_a2a_local(
            x,
            selected_experts,
            combine_weights,
            token_valid,
            w_up_gate,
            w_down,
            activation_fn=jax.nn.silu,
            num_experts=2,
            capacity_factor=0.5,
            token_sharding_axes=("expert",),
        )

    sharded_fixed_a2a = jax.shard_map(
        fixed_a2a,
        mesh=mesh,
        in_specs=(P(), P(), P(), P(), P(), P()),
        out_specs=(P(), CapacityDrops(sender_dropped=P(), receiver_dropped=P())),
        check_vma=False,
    )

    def padded_output(x, w_up_gate, w_down):
        return sharded_fixed_a2a(
            x,
            selected_experts,
            combine_weights,
            token_valid,
            w_up_gate,
            w_down,
        )

    compact_x = x[valid_indices]
    compact_selected_experts = selected_experts[valid_indices]
    compact_combine_weights = combine_weights[valid_indices]
    compact_valid = jnp.ones((valid_indices.shape[0],), dtype=jnp.bool_)

    def compact_output(x, w_up_gate, w_down):
        return sharded_fixed_a2a(
            x,
            compact_selected_experts,
            compact_combine_weights,
            compact_valid,
            w_up_gate,
            w_down,
        )

    with jax.set_mesh(mesh), jax.default_matmul_precision("highest"):
        actual, padded_overflow = jax.jit(padded_output)(x, w_up_gate, w_down)
        expected_compact, compact_overflow = jax.jit(compact_output)(compact_x, w_up_gate, w_down)
        actual_gradients = jax.jit(
            jax.grad(
                lambda x, w_up_gate, w_down: jnp.sum(padded_output(x, w_up_gate, w_down)[0] * cotangent),
                argnums=(0, 1, 2),
            )
        )(x, w_up_gate, w_down)
        expected_gradients = jax.jit(
            jax.grad(
                lambda x, w_up_gate, w_down: jnp.sum(
                    compact_output(x, w_up_gate, w_down)[0] * cotangent[valid_indices]
                ),
                argnums=(0, 1, 2),
            )
        )(compact_x, w_up_gate, w_down)

    np.testing.assert_allclose(actual[valid_indices], expected_compact, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(actual[~token_valid], jnp.zeros((2, x.shape[1])))
    np.testing.assert_allclose(actual_gradients[0][valid_indices], expected_gradients[0], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(actual_gradients[0][~token_valid], jnp.zeros((2, x.shape[1])))
    for actual_gradient, expected_gradient in zip(actual_gradients[1:], expected_gradients[1:], strict=True):
        np.testing.assert_allclose(actual_gradient, expected_gradient, rtol=1e-5, atol=1e-5)
    assert padded_overflow.dropped == compact_overflow.dropped == 4


@pytest.mark.tpu
@pytest.mark.timeout(180)
def test_fixed_pooled_wave_all_to_all_matches_dense_value_and_gradients():
    mesh = _make_single_expert_mesh()
    tokens = 6
    hidden_dim = 4
    intermediate_dim = 3
    num_experts = 6
    topk = 2
    num_expert_waves = 3
    x, _, combine_weights, w_up_gate, w_down = _make_inputs(
        key=jax.random.key(49),
        tokens=tokens,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        topk=topk,
    )
    selected_experts = jnp.asarray(
        [[0, 1], [2, 3], [4, 5], [0, 2], [1, 3], [4, 5]],
        dtype=jnp.int32,
    )
    cotangent = jax.random.normal(jax.random.key(50), x.shape)

    def pooled_output(x, combine_weights, w_up_gate, w_down):
        return _moe_mlp_ep_fixed_pooled_wave_a2a_local(
            x,
            selected_experts,
            combine_weights,
            jnp.ones((tokens,), dtype=jnp.bool_),
            w_up_gate,
            w_down,
            activation_fn=jax.nn.silu,
            num_experts=num_experts,
            capacity_factor=4.0,
            token_sharding_axes=("expert",),
            transport_capacity_factor=4.0,
            num_expert_waves=num_expert_waves,
        )[0]

    sharded_pooled_output = jax.shard_map(
        pooled_output,
        mesh=mesh,
        in_specs=(P(), P(), P(), P()),
        out_specs=P(),
        check_vma=False,
    )
    rematerialized_pooled_output = jax.checkpoint(sharded_pooled_output)

    def dense_output(x, combine_weights, w_up_gate, w_down):
        return _dense_moe_output(x, selected_experts, combine_weights, w_up_gate, w_down)

    with jax.set_mesh(mesh), jax.default_matmul_precision("highest"):
        actual = jax.jit(sharded_pooled_output)(x, combine_weights, w_up_gate, w_down)
        actual_gradient_fn = jax.grad(
            lambda x, combine_weights, w_up_gate, w_down: jnp.sum(
                sharded_pooled_output(x, combine_weights, w_up_gate, w_down) * cotangent
            ),
            argnums=(0, 1, 2, 3),
        )
        actual_gradients = jax.jit(actual_gradient_fn)(x, combine_weights, w_up_gate, w_down)
        rematerialized_gradient_fn = jax.grad(
            lambda x, combine_weights, w_up_gate, w_down: jnp.sum(
                rematerialized_pooled_output(x, combine_weights, w_up_gate, w_down) * cotangent
            ),
            argnums=(0, 1, 2, 3),
        )
        gradient_jaxpr = jax.make_jaxpr(rematerialized_gradient_fn)(x, combine_weights, w_up_gate, w_down)
        expected = jax.jit(dense_output)(x, combine_weights, w_up_gate, w_down)
        expected_gradients = jax.jit(
            jax.grad(
                lambda x, combine_weights, w_up_gate, w_down: jnp.sum(
                    dense_output(x, combine_weights, w_up_gate, w_down) * cotangent
                ),
                argnums=(0, 1, 2, 3),
            )
        )(x, combine_weights, w_up_gate, w_down)

    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-5)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        np.testing.assert_allclose(
            np.asarray(actual_gradient),
            np.asarray(expected_gradient),
            rtol=1e-5,
            atol=1e-5,
        )
    assert _count_jaxpr_primitives(gradient_jaxpr, "all_to_all") == 6 * num_expert_waves


@pytest.mark.tpu
def test_fixed_pooled_wave_all_to_all_reports_sender_and_receiver_drops():
    mesh = _make_single_expert_mesh()
    tokens = 6
    hidden_dim = 4
    intermediate_dim = 3
    num_experts = 6
    topk = 2
    x, _, combine_weights, w_up_gate, w_down = _make_inputs(
        key=jax.random.key(51),
        tokens=tokens,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        topk=topk,
    )
    selected_experts = jnp.tile(jnp.arange(topk, dtype=jnp.int32), (tokens, 1))

    def pooled_output(x, combine_weights, w_up_gate, w_down):
        return _moe_mlp_ep_fixed_pooled_wave_a2a_local(
            x,
            selected_experts,
            combine_weights,
            jnp.ones((tokens,), dtype=jnp.bool_),
            w_up_gate,
            w_down,
            activation_fn=jax.nn.silu,
            num_experts=num_experts,
            capacity_factor=1.33,
            token_sharding_axes=("expert",),
            transport_capacity_factor=0.75,
            num_expert_waves=3,
        )

    sharded_pooled_output = jax.shard_map(
        pooled_output,
        mesh=mesh,
        in_specs=(P(), P(), P(), P()),
        out_specs=(P(), CapacityDrops(sender_dropped=P(), receiver_dropped=P())),
        check_vma=False,
    )
    with jax.set_mesh(mesh):
        actual, overflow = jax.jit(sharded_pooled_output)(x, combine_weights, w_up_gate, w_down)

    keep = jnp.arange(tokens)[:, None] < 3
    expected = _dense_moe_output(x, selected_experts, combine_weights * keep, w_up_gate, w_down)

    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-5)
    assert int(overflow.sender_dropped) == 3
    assert int(overflow.receiver_dropped) == 3


def test_ring_gather_combine_rounds_each_bf16_token_sum_once():
    """In bf16 the gather combine and the dispatch gradient sum each token's rows in float32, then round once."""
    tokens, topk, hidden, slots = 6, 4, 32, 16
    rng = np.random.default_rng(0)
    # The slots hold the first four tokens' assignments in random order, and the last two slots are padding.
    picked = rng.permutation(slots).astype(np.int32)
    valid = np.arange(slots) < 14
    token = picked // topk
    # Integers below 256, and their products with powers of two, are exact in bf16, and float32 sums of four of
    # them are exact. Each token sum's final rounding is then the only one, whatever order the adds run in.
    # Summing in bf16 in k order instead would change 26 of the combined values and 16 of the gradient values.
    rows = rng.integers(-255, 256, (slots, hidden)).astype(np.float32)
    weights = np.exp2(rng.integers(-2, 2, slots)).astype(np.float32)
    rows_cotangent = rng.integers(-255, 256, (slots, hidden)).astype(np.float32)

    @jax.jit
    def evaluate(x, rows, weights, rows_cotangent):
        dispatch_combine = _gather_dispatch_combine(jnp.asarray(picked), jnp.asarray(valid), tokens, topk)
        _, dispatch_vjp = jax.vjp(dispatch_combine.dispatch, x)
        return dispatch_combine.combine(rows, weights), dispatch_vjp(rows_cotangent)[0]

    x = jnp.zeros((tokens, hidden), jnp.bfloat16)
    combined, x_gradient = evaluate(x, *(jnp.asarray(a, jnp.bfloat16) for a in (rows, weights, rows_cotangent)))

    expected_combined = np.zeros((tokens, hidden), np.float32)
    np.add.at(expected_combined, token[valid], (rows * weights[:, None])[valid])
    expected_x_gradient = np.zeros((tokens, hidden), np.float32)
    np.add.at(expected_x_gradient, token[valid], rows_cotangent[valid])
    np.testing.assert_array_equal(np.asarray(combined), np.asarray(expected_combined, jnp.bfloat16))
    np.testing.assert_array_equal(np.asarray(x_gradient), np.asarray(expected_x_gradient, jnp.bfloat16))


def test_combine_gather_sum_keeps_bf16_sums_in_float32():
    """The weighted gather combine sums each output row's bf16 inputs in float32 and rounds once. Its backward
    rounds each input-row gradient once and returns the float32 routing-weight gradient unrounded."""
    received_rows, topk, dispatch_rows, hidden = 6, 4, 16, 32
    rng = np.random.default_rng(0)
    # Dispatch rows hold 14 of the 24 (received row, k) assignments in random order; the last two are padding.
    flat_idx = rng.permutation(received_rows * topk)[:dispatch_rows].astype(np.int32)
    flat_idx[14:] = received_rows * topk
    inv = np.full(received_rows * topk, dispatch_rows, np.int32)
    inv[flat_idx[:14]] = np.arange(14)
    inv = inv.reshape(received_rows, topk)
    # Integers below 256, and their products with powers of two, are exact in bf16, and the float32 sums below
    # are exact, so each value's final rounding to bf16 is its only one.
    src = rng.integers(-255, 256, (dispatch_rows, hidden)).astype(np.float32)
    weights = np.exp2(rng.integers(-2, 2, (received_rows, topk))).astype(np.float32)
    cotangent = rng.integers(-255, 256, (received_rows, hidden)).astype(np.float32)

    @jax.jit
    def evaluate(src, weights, cotangent):
        out, vjp = jax.vjp(
            lambda src, weights: _combine_gather_sum(
                src,
                jnp.asarray(inv).reshape(-1),
                jnp.asarray(flat_idx),
                weights,
                src.dtype,
            ),
            src,
            weights,
        )
        return out, *vjp(cotangent)

    out, src_gradient, weights_gradient = evaluate(
        jnp.asarray(src, jnp.bfloat16), jnp.asarray(weights), jnp.asarray(cotangent, jnp.bfloat16)
    )

    gathered = np.concatenate([src, np.zeros((1, hidden), np.float32)])[inv]
    expected_out = np.einsum("njh,nj->nh", gathered, weights)
    expected_weights_gradient = np.einsum("njh,nh->nj", gathered, cotangent)
    flat_weights = np.append(weights.reshape(-1), 0.0)
    padded_cotangent = np.concatenate([cotangent, np.zeros((1, hidden), np.float32)])
    expected_src_gradient = padded_cotangent[flat_idx // topk] * flat_weights[flat_idx][:, None]
    np.testing.assert_array_equal(np.asarray(out), np.asarray(expected_out, jnp.bfloat16))
    np.testing.assert_array_equal(np.asarray(src_gradient), np.asarray(expected_src_gradient, jnp.bfloat16))
    np.testing.assert_array_equal(np.asarray(weights_gradient), expected_weights_gradient)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16], ids=["float32", "bfloat16"])
def test_ring_filtered_down_project_combine_matches_autodiff(dtype, monkeypatch):
    """The expert-side down projection and combine match autodiff through ``ragged_dot`` and the weighted
    sum, although its routing-weight gradient comes from ``<hidden, dhidden> / weight`` instead of the expert
    outputs. In float32 everything agrees to rounding. In bfloat16 the routing-weight gradient carries two
    roundings (``dy`` and ``dhidden``) where autodiff's ``<cotangent, y>`` carries one, so its error against a
    float32 reference stays within 1.5x of autodiff's. Padding dispatch rows and empty slots get no gradient."""
    # Both sides use XLA's ragged_dot, so the comparison isolates the custom VJP from backend kernels.
    monkeypatch.setenv("RAGGED_DOT_IMPL", "xla")
    received_rows, topk, dispatch_rows, inter, hidden = 24, 4, 64, 16, 32
    group_sizes = np.array([20, 0, 26, 10], np.int32)
    kept = int(group_sizes.sum())
    rng = np.random.default_rng(0)
    # Dispatch rows hold `kept` of the (received row, k) assignments in random order; the rest are padding.
    flat_idx = rng.permutation(received_rows * topk)[:dispatch_rows].astype(np.int32)
    flat_idx[kept:] = received_rows * topk
    inv = np.full(received_rows * topk, dispatch_rows, np.int32)
    inv[flat_idx[:kept]] = np.arange(kept)
    inv = inv.reshape(received_rows, topk)
    activations = rng.normal(size=(dispatch_rows, inter)).astype(np.float32)
    w2 = (rng.normal(size=(len(group_sizes), inter, hidden)) / np.sqrt(inter)).astype(np.float32)
    # Positive weights, like the sigmoid or softmax routing weights the backend receives.
    weights = rng.uniform(0.05, 1.0, (received_rows, topk)).astype(np.float32)
    cotangent = rng.normal(size=(received_rows, hidden)).astype(np.float32)

    def reference(activations, w2, weights):
        y = ragged_dot(activations, w2, jnp.asarray(group_sizes), implementation="xla")
        y = jnp.concatenate([y, jnp.zeros((1, hidden), y.dtype)])[jnp.asarray(inv)]
        return jnp.einsum("njh,nj->nh", y.astype(jnp.float32), weights).astype(activations.dtype)

    def expert_side(activations, w2, weights):
        return _down_project_combine(
            activations, w2, jnp.asarray(group_sizes), weights, jnp.asarray(inv), jnp.asarray(flat_idx)
        )

    def value_and_grads(fn, *args):
        out, vjp = jax.vjp(fn, *args)
        return out, vjp(jnp.asarray(cotangent, out.dtype))

    args = (jnp.asarray(activations, dtype), jnp.asarray(w2, dtype), jnp.asarray(weights))
    # TPU's ragged_dot rejects bfloat16 operands at the highest matmul precision, which only float32 needs.
    with jax.default_matmul_precision("highest" if dtype == jnp.float32 else "default"):
        out, grads = jax.jit(functools.partial(value_and_grads, expert_side))(*args)
        expected_out, expected_grads = jax.jit(functools.partial(value_and_grads, reference))(*args)
    with jax.default_matmul_precision("highest"):
        f32_args = tuple(a.astype(jnp.float32) for a in args)
        _, f32_grads = jax.jit(functools.partial(value_and_grads, reference))(*f32_args)

    weights_grad = np.asarray(grads[2])
    assert np.all(weights_grad[inv == dispatch_rows] == 0)
    assert np.all(np.asarray(grads[0])[kept:] == 0)
    # ragged_dot leaves rows past the last group unspecified, and its transpose on TPU writes them, so compare the
    # activation gradient on the grouped rows only.
    grads = (grads[0][:kept], *grads[1:])
    expected_grads = (expected_grads[0][:kept], *expected_grads[1:])
    f32_grads = (f32_grads[0][:kept], *f32_grads[1:])
    if dtype == jnp.float32:
        np.testing.assert_allclose(np.asarray(out), np.asarray(expected_out), rtol=1e-5, atol=1e-5)
        for actual, expected in zip(grads, expected_grads, strict=True):
            np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-5)
        return

    def relative_error(a, b):
        a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
        return np.linalg.norm(a - b) / np.linalg.norm(b)

    np.testing.assert_array_equal(np.asarray(out), np.asarray(expected_out))
    autodiff_error = relative_error(expected_grads[2], f32_grads[2])
    assert relative_error(weights_grad, f32_grads[2]) <= 1.5 * autodiff_error
    for actual, expected in zip(grads[:2], f32_grads[:2], strict=True):
        assert relative_error(actual, expected) < 1e-2


def _simulate_ragged_a2a(operands, outputs, params):
    """Reference semantics of ``ragged_all_to_all``: slice i of sender s goes to shard i // spd.

    Checks the receiver's ``recv_sizes`` against what each sender actually writes. The real
    collective sizes incoming transfers from that vector, so building it from the wrong direction
    -- the easiest mistake in this arithmetic, since the two are transposes of one another -- moves
    the right bytes here but mis-sizes the receive on a real multi-shard run.
    """
    num_shards = len(operands)
    for sender in range(num_shards):
        in_off, send, out_off, _ = (np.asarray(a) for a in params[sender])
        slices_per_device = len(in_off) // num_shards
        for i in range(len(in_off)):
            dst = i // slices_per_device
            n = send[i]
            recv = np.asarray(params[dst].recv_sizes)[sender * slices_per_device + i % slices_per_device]
            assert recv == n, f"recv_sizes {recv} != send_sizes {n} for update {i} from {sender} to {dst}"
            assert out_off[i] + n <= len(outputs[dst]), f"update {i} from {sender} overruns shard {dst}'s buffer"
            outputs[dst][out_off[i] : out_off[i] + n] = operands[sender][in_off[i] : in_off[i] + n]


# The packed receiver layout, and an alignment that most expert groups here do not fill, so the
# receiver buffer has gaps between experts.
_RECEIVER_ALIGNMENTS = [pytest.param(1, id="packed"), pytest.param(4, id="aligned")]


def _expected_receiver_buffer(sorted_payload, starts, clipped, *, receiver, local_experts, rows, alignment):
    """A receiver buffer as dispatch must leave it: each local expert's arrivals, sender-major, from
    the next multiple of ``alignment``; NaN in every row no arrival writes."""
    shards, _, hidden = sorted_payload.shape
    expected = np.full((rows, hidden), np.nan, np.float32)
    start = 0
    for e in range(local_experts):
        g = receiver * local_experts + e
        arrivals = np.concatenate(
            [sorted_payload[s][starts[s, g] : starts[s, g] + clipped[s, g]] for s in range(shards)]
        )
        expected[start : start + len(arrivals)] = arrivals
        start = -(-(start + len(arrivals)) // alignment) * alignment  # the next multiple of the alignment
    return expected


def _dispatch_and_check_receivers(
    sorted_payload, starts, clipped, dispatch_params, *, local_experts, capacity, alignment
):
    """Each shard's receiver buffer after a simulated dispatch, checked row for row against
    `_expected_receiver_buffer`."""
    shards, _, hidden = sorted_payload.shape
    rows = _aligned_receiver_rows(capacity, local_experts, alignment)
    received = [np.full((rows, hidden), np.nan, np.float32) for _ in range(shards)]
    _simulate_ragged_a2a(sorted_payload, received, dispatch_params)
    for receiver in range(shards):
        expected = _expected_receiver_buffer(
            sorted_payload,
            starts,
            clipped,
            receiver=receiver,
            local_experts=local_experts,
            rows=rows,
            alignment=alignment,
        )
        np.testing.assert_array_equal(received[receiver], expected)
    return received


@pytest.mark.parametrize("alignment", _RECEIVER_ALIGNMENTS)
def test_expert_granular_a2a_params_roundtrip_with_drops(alignment):
    """Dispatch lays receivers out expert-major with sender order inside each expert, each expert
    from a multiple of the receiver alignment, and the return direction restores each accepted
    row to its unclipped sorted position, leaving dropped rows at the output operand's values --
    all under forced capacity clipping. The expert MLP leaves the alignment gaps and unused
    receiver rows unspecified, so they start as NaN here and must never reach the return."""
    shards, local_experts, tokens, topk, hidden = 4, 3, 10, 2, 5
    num_experts = shards * local_experts
    assignments = tokens * topk
    capacity = int(0.7 * assignments)  # force drops

    rng = np.random.default_rng(0)
    selected = rng.integers(0, num_experts, size=(shards, tokens, topk))
    payload = rng.normal(size=(shards, assignments, hidden)).astype(np.float32)
    sorted_payload = np.stack([payload[s][np.argsort(selected[s].reshape(-1), kind="stable")] for s in range(shards)])
    group_sizes = np.stack(
        [np.bincount(selected[s].reshape(-1), minlength=num_experts) for s in range(shards)]
    ).astype(np.int32)
    starts = np.cumsum(group_sizes, axis=1) - group_sizes

    clipped = np.asarray(
        _clip_receiver_group_sizes(
            jnp.asarray(group_sizes), local_expert_size=local_experts, receiver_capacity=capacity
        )
    )
    assert clipped.sum() < group_sizes.sum()  # drops actually happen
    receiver_totals = clipped.sum(axis=0)
    # An alignment above 1 must leave gaps between experts, or the aligned case tests nothing new.
    assert alignment == 1 or (receiver_totals % alignment != 0).any()

    params = [
        _expert_granular_a2a_params(
            jnp.asarray(group_sizes),
            jnp.asarray(clipped),
            jnp.asarray(s),
            local_expert_size=local_experts,
            receiver_alignment=alignment,
        )
        for s in range(shards)
    ]

    received = _dispatch_and_check_receivers(
        sorted_payload,
        starts,
        clipped,
        [p[0] for p in params],
        local_experts=local_experts,
        capacity=capacity,
        alignment=alignment,
    )

    returned = [np.zeros((assignments, hidden), np.float32) for _ in range(shards)]
    _simulate_ragged_a2a(received, returned, [p[1] for p in params])
    for s in range(shards):
        expected = np.zeros_like(sorted_payload[s])
        for g in range(num_experts):
            expected[starts[s, g] : starts[s, g] + clipped[s, g]] = sorted_payload[s][
                starts[s, g] : starts[s, g] + clipped[s, g]
            ]
        np.testing.assert_array_equal(returned[s], expected)


def test_expert_granular_a2a_params_stay_inside_the_aligned_receiver_at_worst_case_rounding():
    """Full receivers whose experts' arrivals each end one row past an alignment boundary: the
    split whose aligned starts reach furthest. The gaps push the writes past a buffer of capacity
    rows, but they must stay inside the aligned receiver rows and round-trip every row."""
    shards, local_experts, hidden, alignment = 2, 3, 3, 4
    # Each receiver gets 1, 1 and 21 rows: all three are 1 mod 4, and 23 is its capacity.
    capacity = 23
    group_sizes = np.array([[1, 0, 11, 0, 1, 10], [0, 1, 10, 1, 0, 11]], np.int32)
    clipped = np.asarray(
        _clip_receiver_group_sizes(
            jnp.asarray(group_sizes), local_expert_size=local_experts, receiver_capacity=capacity
        )
    )
    np.testing.assert_array_equal(clipped, group_sizes)  # nothing drops
    starts = np.cumsum(group_sizes, axis=1) - group_sizes
    rng = np.random.default_rng(2)
    sorted_payload = rng.normal(size=(shards, int(group_sizes.sum(axis=1).max()), hidden)).astype(np.float32)
    params = [
        _expert_granular_a2a_params(
            jnp.asarray(group_sizes),
            jnp.asarray(clipped),
            jnp.asarray(s),
            local_expert_size=local_experts,
            receiver_alignment=alignment,
        )
        for s in range(shards)
    ]

    received = _dispatch_and_check_receivers(
        sorted_payload,
        starts,
        clipped,
        [p[0] for p in params],
        local_experts=local_experts,
        capacity=capacity,
        alignment=alignment,
    )
    for receiver in range(shards):
        # The last expert starts after two 4-row spans, so its 21 rows end past the capacity.
        assert np.flatnonzero(~np.isnan(received[receiver][:, 0])).max() + 1 == 29

    returned = [np.zeros_like(sorted_payload[s]) for s in range(shards)]
    _simulate_ragged_a2a(received, returned, [p[1] for p in params])
    np.testing.assert_array_equal(np.stack(returned), sorted_payload)


@pytest.mark.parametrize("alignment", _RECEIVER_ALIGNMENTS)
def test_expert_granular_a2a_params_are_each_others_transpose(alignment):
    """The return parameters equal what JAX's ragged_all_to_all transpose rule derives from the
    dispatch parameters with its two offset all-to-alls, and vice versa, so the backend's backward
    can use them directly. Checked under forced capacity clipping."""
    shards, local_experts, tokens, topk = 4, 3, 10, 2
    num_experts = shards * local_experts
    rng = np.random.default_rng(1)
    selected = rng.integers(0, num_experts, size=(shards, tokens * topk))
    group_sizes = np.stack([np.bincount(selected[s], minlength=num_experts) for s in range(shards)]).astype(np.int32)
    clipped = _clip_receiver_group_sizes(
        jnp.asarray(group_sizes), local_expert_size=local_experts, receiver_capacity=int(0.7 * tokens * topk)
    )
    assert int(jnp.sum(clipped)) < group_sizes.sum()  # drops actually happen
    params = [
        _expert_granular_a2a_params(
            jnp.asarray(group_sizes),
            clipped,
            jnp.asarray(s),
            local_expert_size=local_experts,
            receiver_alignment=alignment,
        )
        for s in range(shards)
    ]

    def exchanged(field, direction, shard):
        # A tiled all_to_all over the expert axis: chunk ``shard`` of every peer's vector.
        return np.concatenate(
            [
                np.asarray(getattr(params[peer][direction], field)).reshape(shards, local_experts)[shard]
                for peer in range(shards)
            ]
        )

    for direction, mirror in ((0, 1), (1, 0)):
        for s in range(shards):
            forward, transpose = params[s][direction], params[s][mirror]
            np.testing.assert_array_equal(exchanged("output_offsets", direction, s), transpose.input_offsets)
            np.testing.assert_array_equal(exchanged("input_offsets", direction, s), transpose.output_offsets)
            np.testing.assert_array_equal(forward.recv_sizes, transpose.send_sizes)
            np.testing.assert_array_equal(forward.send_sizes, transpose.recv_sizes)


@pytest.mark.parametrize("alignment", _RECEIVER_ALIGNMENTS)
def test_expert_granular_a2a_params_chunked_masking_composes(alignment):
    """Masking the clip to one expert chunk at a time (full sender starts, chained returns)
    reproduces the whole layer: each chunk's receiver lays out only its experts from offset zero,
    in a buffer sized for the chunk's experts alone, and the chained returns cover exactly the
    per-chunk accepted prefixes, never a chunk's alignment gaps or unused capacity."""
    shards, local_experts, tokens, topk, hidden = 4, 3, 10, 2, 5
    num_experts = shards * local_experts
    assignments = tokens * topk
    capacity = int(0.7 * assignments)
    chunks = 3
    chunk_capacity = -(-capacity // chunks)
    chunk_rows = _aligned_receiver_rows(chunk_capacity, local_experts // chunks, alignment)
    chunk_of_expert = (np.arange(num_experts) % local_experts) // (local_experts // chunks)

    rng = np.random.default_rng(0)
    selected = rng.integers(0, num_experts, size=(shards, tokens, topk))
    payload = rng.normal(size=(shards, assignments, hidden)).astype(np.float32)
    sorted_payload = np.stack([payload[s][np.argsort(selected[s].reshape(-1), kind="stable")] for s in range(shards)])
    group_sizes = np.stack(
        [np.bincount(selected[s].reshape(-1), minlength=num_experts) for s in range(shards)]
    ).astype(np.int32)
    starts = np.cumsum(group_sizes, axis=1) - group_sizes

    returned = [np.zeros((assignments, hidden), np.float32) for _ in range(shards)]
    accepted = np.zeros((shards, num_experts), np.int32)
    for chunk in range(chunks):
        masked = np.where(chunk_of_expert[None, :] == chunk, group_sizes, 0)
        clipped = np.asarray(
            _clip_receiver_group_sizes(
                jnp.asarray(masked), local_expert_size=local_experts, receiver_capacity=chunk_capacity
            )
        )
        accepted += clipped
        params = [
            _expert_granular_a2a_params(
                jnp.asarray(group_sizes),
                jnp.asarray(clipped),
                jnp.asarray(s),
                local_expert_size=local_experts,
                receiver_alignment=alignment,
            )
            for s in range(shards)
        ]
        received = [np.full((chunk_rows, hidden), np.nan, np.float32) for _ in range(shards)]
        _simulate_ragged_a2a(sorted_payload, received, [p[0] for p in params])
        _simulate_ragged_a2a(received, returned, [p[1] for p in params])

    for s in range(shards):
        expected = np.zeros_like(sorted_payload[s])
        for g in range(num_experts):
            expected[starts[s, g] : starts[s, g] + accepted[s, g]] = sorted_payload[s][
                starts[s, g] : starts[s, g] + accepted[s, g]
            ]
        np.testing.assert_array_equal(returned[s], expected)


def _emulated_ragged_all_to_all(
    operand, output, input_offsets, send_sizes, output_offsets, recv_sizes, *, axis_name, axis_index_groups=None
):
    """``jax.lax.ragged_all_to_all`` from gathers, for XLA:CPU, which does not implement it.

    Slice ``i`` of each sender goes to shard ``i // (slices per shard)``, as in `_simulate_ragged_a2a`.
    """
    del recv_sizes, axis_index_groups
    me = jax.lax.axis_index(axis_name)
    operands = jax.lax.all_gather(operand, axis_name)  # [S, R, H]
    input_offsets = jax.lax.all_gather(input_offsets, axis_name)  # [S, U]
    send_sizes = jax.lax.all_gather(send_sizes, axis_name)
    output_offsets = jax.lax.all_gather(output_offsets, axis_name)
    num_senders, updates = input_offsets.shape
    destination = jnp.arange(updates) // (updates // num_senders)
    rows = jnp.arange(output.shape[0])[:, None, None]
    hit = (destination == me) & (rows >= output_offsets) & (rows < output_offsets + send_sizes)  # [O, S, U]
    source_rows = (input_offsets + rows - output_offsets).reshape(output.shape[0], -1)
    update = jnp.argmax(hit.reshape(output.shape[0], -1), axis=1)
    source_row = jnp.take_along_axis(source_rows, update[:, None], axis=1)[:, 0]
    values = operands[update // updates, jnp.clip(source_row, 0, operand.shape[0] - 1)]
    return jnp.where(hit.any(axis=(1, 2))[:, None], values.astype(output.dtype), output)


@dataclasses.dataclass(frozen=True)
class _AlignedRaggedDotExpertMlp(ep_ragged_all_to_all._RaggedDotExpertMlp):
    """The portable expert MLP over a receiver buffer whose experts start on 4-row boundaries.

    Every row that was not received, a gap or the unused tail, is masked on the way in and on the
    way out.
    """

    @property
    def receiver_alignment(self) -> int:
        return 4

    def _apply(self, x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes):
        ends = jnp.cumsum(physical_group_sizes)
        row = jnp.arange(x_dispatch.shape[0])
        expert = jnp.searchsorted(ends, row, side="right")
        received = (row - (ends - physical_group_sizes)[expert] < active_group_sizes[expert])[:, None]
        w13_out = ragged_dot(jnp.where(received, x_dispatch, 0), moe_w13_local, physical_group_sizes)
        gate, up = jnp.split(w13_out, [moe_w2_local.shape[1]], axis=-1)
        out = ragged_dot(self.activation_fn(gate) * up, moe_w2_local, physical_group_sizes)
        return jnp.where(received, out, 0)


@pytest.mark.parametrize("capacity_factor", [pytest.param(4.0, id="no-drops"), pytest.param(0.5, id="drops")])
@pytest.mark.parametrize("shadow", [None, ep_ragged_all_to_all.ShadowExperts(count=3, rows_per_token=1)])
def test_ragged_all_to_all_with_aligned_receiver_rows_matches_the_packed_layout(
    capacity_factor: float, shadow: ep_ragged_all_to_all.ShadowExperts | None, monkeypatch: pytest.MonkeyPatch
):
    """Ragged EP with an expert MLP that takes each expert's rows from a 4-row boundary of the
    receiver buffer computes what the packed layout computes, value and gradients, under capacity
    drops and over two expert chunks: dispatch writes the aligned starts, the return and the
    backward transports read them, and the rows in the gaps reach nothing. Without drops both also
    match the dense MLP."""
    monkeypatch.setattr(jax.lax, "ragged_all_to_all", _emulated_ragged_all_to_all)

    def select(expert_mlp_class):
        # Both layouts run the portable expert MLP, whatever kernels this host could run.
        def selection(activation_fn, dtype, mxfp8):
            return expert_mlp_class(activation_fn, routing_weight_gradient=_RoutingWeightGradient.EXACT)

        return selection

    tokens, hidden, intermediate, num_experts, topk = 64, 8, 12, 16, 4
    with use_cpu_devices(8):
        mesh = Mesh(
            np.asarray(jax.devices()).reshape(2, 4, 1),
            axis_names=("data", "expert", "model"),
            axis_types=(AxisType.Explicit, AxisType.Explicit, AxisType.Explicit),
        )
        x, selected_experts, combine_weights, w13, w2 = _make_inputs(
            key=jax.random.key(0),
            tokens=tokens,
            hidden_dim=hidden,
            intermediate_dim=intermediate,
            num_experts=num_experts,
            topk=topk,
        )
        w13, w2 = w13 / hidden**0.5, w2 / intermediate**0.5
        cotangent = jax.random.normal(jax.random.key(5), (tokens, hidden))

        def value_and_grads(fn, cotangent, *operands):
            # One compiled forward and backward: the output, fn's auxiliary output and the cotangent's pullback.
            @jax.jit
            def run(cotangent, *operands):
                out, pullback, aux = jax.vjp(fn, *operands, has_aux=True)
                return out, pullback(cotangent), aux

            out, grads, aux = run(cotangent, *operands)
            return [np.asarray(out), *(np.asarray(g) for g in grads)], aux

        def dense(x, w13, w2, weights):
            return _dense_moe_output(x, selected_experts, weights, w13, w2), jnp.zeros((), jnp.int32)

        expected, _ = value_and_grads(dense, cotangent, x, w13, w2, combine_weights)

        batch = NamedSharding(mesh, P(("data", "expert"), None))
        experts = NamedSharding(mesh, P("expert", None, None))
        routing = jax.device_put(selected_experts, batch)
        ep_operands = (
            jax.device_put(x, batch),
            jax.device_put(w13, experts),
            jax.device_put(w2, experts),
            jax.device_put(combine_weights, batch),
        )
        ep_cotangent = jax.device_put(cotangent, batch)

        def ragged(x, w13, w2, weights):
            # Four local experts per shard, which the backend runs as two chunks of two.
            out, counts = moe_mlp(
                x,
                routing,
                weights,
                w13,
                w2,
                implementation="ragged_all_to_all",
                mesh=mesh,
                capacity_factor=capacity_factor,
                report_capacity_overflow=True,
                shadow_experts=shadow,
            )
            return out, counts.dropped

        with jax.set_mesh(mesh):
            packed_mlp = ep_ragged_all_to_all._RaggedDotExpertMlp
            monkeypatch.setattr(ep_ragged_all_to_all, "_select_expert_mlp", select(packed_mlp))
            packed, packed_dropped = value_and_grads(ragged, ep_cotangent, *ep_operands)
            monkeypatch.setattr(ep_ragged_all_to_all, "_select_expert_mlp", select(_AlignedRaggedDotExpertMlp))
            aligned, aligned_dropped = value_and_grads(ragged, ep_cotangent, *ep_operands)

    # Drops depend on the logical capacity alone, never on the receiver layout.
    assert int(packed_dropped) == int(aligned_dropped)
    drops = capacity_factor < 1
    assert (int(packed_dropped) > 0) == drops, packed_dropped

    names = ["out", "dx", "dw13", "dw2", "dcombine_weights"]
    for name, a, p, e in zip(names, aligned, packed, expected, strict=True):
        np.testing.assert_allclose(a, p, rtol=1e-5, atol=1e-5, err_msg=f"aligned vs packed {name}")
        if not drops:
            np.testing.assert_allclose(a, e, rtol=1e-5, atol=1e-5, err_msg=f"aligned vs dense {name}")


def _force_routing_weight_gradient(
    monkeypatch: pytest.MonkeyPatch, routing_weight_gradient: _RoutingWeightGradient
) -> None:
    """Make the ragged backend run the expert MLP it selects with ``routing_weight_gradient``.

    The backend takes the routing-weight gradient from the expert MLP it selects, and off SM100 that
    is always the portable one, whose own gradient is EXACT.
    """
    select_expert_mlp = ep_ragged_all_to_all._select_expert_mlp
    monkeypatch.setattr(
        ep_ragged_all_to_all,
        "_select_expert_mlp",
        lambda activation_fn, dtype, mxfp8: dataclasses.replace(
            select_expert_mlp(activation_fn, dtype, mxfp8), routing_weight_gradient=routing_weight_gradient
        ),
    )


@pytest.mark.tpu
@pytest.mark.parametrize(
    ("implementation", "routing_weight_gradient"),
    [
        ("ring", _RoutingWeightGradient.EXACT),
        ("ragged_all_to_all", _RoutingWeightGradient.EXACT),
        ("ragged_all_to_all", _RoutingWeightGradient.EXPERT_SIDE),
    ],
    ids=["ring", "ragged", "ragged_expert_side"],
)
@pytest.mark.parametrize("padded", [False, True], ids=["all_valid", "padded"])
def test_moe_mlp_ep_backends_match_dense_value_and_gradients_when_available(
    implementation: MoeImplementation,
    routing_weight_gradient: _RoutingWeightGradient,
    padded: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    mesh = _make_ep_mesh_or_none()
    if mesh is None:
        pytest.skip("requires an even number of >=2 devices")

    platform = jax.devices()[0].platform
    if platform == "cpu":
        pytest.skip("ragged_all_to_all is not implemented on XLA:CPU")
    if platform == "tpu":
        monkeypatch.setenv("RAGGED_DOT_IMPL", "megablox")
    # The ring backend differentiates the combine weights exactly and ignores this.
    _force_routing_weight_gradient(monkeypatch, routing_weight_gradient)

    tokens = len(jax.devices()) * 8
    gpu_runtime = platform == "gpu"
    hidden_dim = 16 if gpu_runtime else 128
    # Keep the TPU GMM rectangular so its VJP must swap the K and N dimensions.
    intermediate_dim = 24 if gpu_runtime else 16
    num_experts = 4
    topk = 2
    x, selected_experts, combine_weights, w_up_gate, w_down = _make_inputs(
        key=jax.random.key(23),
        tokens=tokens,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        topk=topk,
    )
    dtype = jnp.bfloat16 if platform in {"gpu", "tpu"} else jnp.float32
    relative_tolerance = _BF16_MOE_RELATIVE_TOLERANCE if dtype == jnp.bfloat16 else _FP32_MOE_RELATIVE_TOLERANCE
    x = x.astype(dtype)
    # Two accepted assignments whose weighted output cotangent w * dout rounds to zero: token 0's
    # first has weight zero, and token 2's first has a normal weight while the product underflows,
    # because token 2's output cotangent is tiny. Their weight gradient is still <dout, y>.
    edge_assignments = (np.array([0, 2]), np.array([0, 0]))
    combine_weights = combine_weights.astype(dtype).at[0, 0].set(0).at[2, 0].set(2.0**-10)
    token_valid = (jnp.arange(tokens) % 4 != 1) if padded else jnp.ones((tokens,), dtype=jnp.bool_)
    w_up_gate = w_up_gate.astype(dtype)
    w_down = w_down.astype(dtype)
    cotangent = jax.random.normal(jax.random.key(24), x.shape, dtype=dtype).at[2].multiply(2.0**-120)

    x_reference = x.astype(jnp.float32)
    combine_weights_reference = combine_weights.astype(jnp.float32) * token_valid[:, None]
    w_up_gate_reference = w_up_gate.astype(jnp.float32)
    w_down_reference = w_down.astype(jnp.float32)
    cotangent_reference = cotangent.astype(jnp.float32)
    expected = _dense_moe_output(
        x_reference,
        selected_experts,
        combine_weights_reference,
        w_up_gate_reference,
        w_down_reference,
    )
    expected_gradients = jax.jit(
        jax.grad(
            lambda x, w_up_gate, w_down, combine_weights: jnp.sum(
                _dense_moe_output(x, selected_experts, combine_weights, w_up_gate, w_down) * cotangent_reference
            ),
            argnums=(0, 1, 2, 3),
        )
    )(x_reference, w_up_gate_reference, w_down_reference, combine_weights_reference)
    # Padding tokens take no part in routing, so their routing weights get no gradient.
    expected_gradients = (*expected_gradients[:3], expected_gradients[3] * token_valid[:, None])

    def assignment_output(token, slot):
        # y for one assignment: the dense output's derivative with respect to its weight.
        one_hot = jnp.zeros_like(combine_weights_reference).at[token, slot].set(1)
        return _dense_moe_output(x_reference, selected_experts, one_hot, w_up_gate_reference, w_down_reference)[token]

    # The edge gradients <dout, y> are far below the gradient's maximum, so check each against the
    # rounding of its own products.
    edge_scales = [
        float(jnp.sum(jnp.abs(cotangent_reference[token] * assignment_output(token, slot))))
        for token, slot in zip(*edge_assignments, strict=True)
    ]

    batch_sharding = NamedSharding(mesh, P(("data", "expert"), None))
    token_sharding = NamedSharding(mesh, P(("data", "expert")))
    expert_sharding = NamedSharding(mesh, P("expert", None, None))
    x = jax.sharding.reshard(x, batch_sharding)
    selected_experts = jax.sharding.reshard(selected_experts, batch_sharding)
    combine_weights = jax.sharding.reshard(combine_weights, batch_sharding)
    token_valid = jax.sharding.reshard(token_valid, token_sharding)
    w_up_gate = jax.sharding.reshard(w_up_gate, expert_sharding)
    w_down = jax.sharding.reshard(w_down, expert_sharding)
    cotangent = jax.sharding.reshard(cotangent, batch_sharding)

    def backend_output(x, w_up_gate, w_down, combine_weights):
        return moe_mlp(
            x,
            selected_experts,
            combine_weights,
            w_up_gate,
            w_down,
            token_valid=token_valid,
            implementation=implementation,
            mesh=mesh,
            report_capacity_overflow=True,
            capacity_factor=2.0,
        )

    with jax.set_mesh(mesh):
        actual, overflow = _jit_with_rocm_deadlock_workaround(backend_output)(x, w_up_gate, w_down, combine_weights)
        actual_gradients = _jit_with_rocm_deadlock_workaround(
            jax.grad(
                lambda x, w_up_gate, w_down, combine_weights: jnp.sum(
                    backend_output(x, w_up_gate, w_down, combine_weights)[0] * cotangent
                ),
                argnums=(0, 1, 2, 3),
            )
        )(x, w_up_gate, w_down, combine_weights)

    assert _relative_max_error(actual, expected) < relative_tolerance
    for actual_gradient in actual_gradients:
        assert np.isfinite(np.asarray(actual_gradient)).all()
    for actual_gradient, expected_gradient in zip(actual_gradients[:3], expected_gradients[:3], strict=True):
        assert _relative_max_error(actual_gradient, expected_gradient) < relative_tolerance
    actual_weight_gradient = np.asarray(actual_gradients[3], dtype=np.float32)
    expected_weight_gradient = np.asarray(expected_gradients[3])
    if routing_weight_gradient == _RoutingWeightGradient.EXPERT_SIDE:
        # The edge assignments are outside EXPERT_SIDE's contract; compare every other weight.
        inside = np.ones(expected_weight_gradient.shape, dtype=bool)
        inside[edge_assignments] = False
        assert (
            _relative_max_error(actual_weight_gradient[inside], expected_weight_gradient[inside]) < relative_tolerance
        )
    else:
        assert _relative_max_error(actual_weight_gradient, expected_weight_gradient) < relative_tolerance
        edge_errors = np.abs(actual_weight_gradient[edge_assignments] - expected_weight_gradient[edge_assignments])
        np.testing.assert_array_less(edge_errors, relative_tolerance * np.asarray(edge_scales))
    assert int(overflow.dropped) == 0
    assert int(overflow.padding_skipped) == int(jnp.sum(~token_valid)) * topk


@pytest.mark.parametrize(
    ("routing_weight_gradient", "row_dot_transports"),
    [(_RoutingWeightGradient.EXACT, 0), (_RoutingWeightGradient.EXPERT_SIDE, 2)],
)
def test_ragged_backward_takes_the_routing_weight_gradient_of_its_expert_mlp(
    routing_weight_gradient: _RoutingWeightGradient, row_dot_transports: int, monkeypatch: pytest.MonkeyPatch
):
    # EXPERT_SIDE sends each expert row's <h, dh> back in a [rows, 1] float32 transport, one per expert
    # chunk (two here); EXACT differentiates the combine over the kept expert outputs instead.
    _force_routing_weight_gradient(monkeypatch, routing_weight_gradient)
    mesh = _make_abstract_moe_mesh(data=2, expert=2, model=1)
    tokens, hidden_dim, intermediate_dim, num_experts, topk = 16, 32, 64, 4, 2

    def spec(shape, dtype, *partition):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, P(*partition)))

    def loss(x, combine_weights, w_up_gate, w_down, selected_experts):
        out = moe_mlp(
            x,
            selected_experts,
            combine_weights,
            w_up_gate,
            w_down,
            implementation="ragged_all_to_all",
            mesh=mesh,
        )
        return jnp.sum(out)

    with _reset_abstract_mesh(), use_abstract_mesh(mesh):
        # bfloat16, the dtype the GPU expert kernels take; the row dots stay float32.
        jaxpr = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1, 2, 3)))(
            spec((tokens, hidden_dim), jnp.bfloat16, ("data", "expert"), None),
            spec((tokens, topk), jnp.bfloat16, ("data", "expert"), None),
            spec((num_experts, hidden_dim, 2 * intermediate_dim), jnp.bfloat16, "expert", None, None),
            spec((num_experts, intermediate_dim, hidden_dim), jnp.bfloat16, "expert", None, None),
            spec((tokens, topk), jnp.int32, ("data", "expert"), None),
        )

    def is_row_dot(eqn):
        return eqn.invars[0].aval.shape[-1:] == (1,) and eqn.invars[0].aval.dtype == jnp.float32

    assert _count_jaxpr_primitives(jaxpr, "ragged_all_to_all", is_row_dot) == row_dot_transports


# The hero compiles without XLA GPU command buffers (experiments/grug/moe_hero_ep/train.py:
# XLA_DISABLE_GPU_COMMAND_BUFFER_FLAG).
_jit_without_command_buffers = functools.partial(jax.jit, compiler_options={"xla_gpu_enable_command_buffer": ""})

# The EP8 layout: 16 experts over 8 GPUs, two per GPU, which the ragged backend runs as two
# one-expert chunks. H and I are multiples of the MXFP8 kernels' 128-wide scale tiles.
_EP8_DEVICES = 8
_EP8_EXPERTS = 16
_EP8_TOKENS_PER_DEVICE = 256
_EP8_TOPK = 2
_EP8_HIDDEN = 256
_EP8_INTERMEDIATE = 256
_EP8_CAPACITY_FACTOR = 2.0
# Each receiver chunk, so each expert, holds capacity_factor * tokens_per_device * topk / 2 rows:
# twice what balanced routing sends an expert on average.
_EP8_EXPERT_ROWS = int(_EP8_CAPACITY_FACTOR * _EP8_TOKENS_PER_DEVICE * _EP8_TOPK) // 2


def _ep8_sm100_mesh() -> Mesh:
    """An expert axis over 8 GPUs; skips unless they are SM100 GPUs that can run the MXFP8 kernels."""
    devices = jax.devices()
    if len(devices) < _EP8_DEVICES or devices[0].platform != "gpu":
        pytest.skip(f"requires {_EP8_DEVICES} GPUs")
    if not ep_ragged_all_to_all._sm100_gpu_present():
        pytest.skip("the MXFP8 expert MLP requires an SM100 GPU")
    pytest.importorskip("cutlass")
    pytest.importorskip("quack")
    return Mesh(
        np.array(devices[:_EP8_DEVICES]).reshape(1, _EP8_DEVICES, 1),
        axis_names=("data", "expert", "model"),
        axis_types=(AxisType.Explicit, AxisType.Explicit, AxisType.Explicit),
    )


def _ep8_routing(key: jax.Array, *, skewed: bool) -> jax.Array:
    """Each token's top-k experts under random logits.

    The skewed routing favors experts 0 and 1, which share the first GPU, so that GPU is sent more
    rows than its chunks hold. It never picks the last expert, so the last GPU's second chunk
    receives no rows.
    """
    logits = jax.random.normal(key, (_EP8_DEVICES * _EP8_TOKENS_PER_DEVICE, _EP8_EXPERTS))
    if skewed:
        logits = logits + jnp.zeros((_EP8_EXPERTS,)).at[0].set(2.0).at[1].set(1.0).at[-1].set(-jnp.inf)
    return jax.lax.top_k(logits, _EP8_TOPK)[1].astype(jnp.int32)


def _first_assignments_of_each_expert(selected_experts: np.ndarray, rows_per_expert: int) -> np.ndarray:
    """Which assignments survive when each expert's receiver chunk holds ``rows_per_expert`` rows.

    A receiver accepts earlier senders first, and each sender's rows of an expert in token order. The
    token shards lie on the expert axis in device order, so an expert keeps its first
    ``rows_per_expert`` assignments in (token, slot) order.
    """
    flat = selected_experts.reshape(-1)
    kept = np.ones(flat.shape, dtype=bool)
    for expert in np.unique(flat):
        kept[np.flatnonzero(flat == expert)[rows_per_expert:]] = False
    return kept.reshape(selected_experts.shape)


def _worst_slice_relative_error(actual: jax.Array, expected: jax.Array, *, slices: int) -> float:
    """The largest relative Frobenius error over ``slices`` equal blocks of the leading axis.

    A fault confined to one GPU's tokens or to one expert moves only its own block. A block whose
    reference is zero, such as an unused expert's weight gradient, must be exactly zero.
    """
    actual = np.asarray(actual, dtype=np.float32).reshape(slices, -1)
    expected = np.asarray(expected, dtype=np.float32).reshape(slices, -1)
    error = np.linalg.norm(actual - expected, axis=1)
    scale = np.linalg.norm(expected, axis=1)
    relative = np.divide(error, scale, out=np.where(error > 0, np.inf, 0.0), where=scale > 0)
    return float(relative.max())


@pytest.mark.timeout(900)
def test_ragged_ep8_mxfp8_matches_dense_value_and_gradients_on_sm100_gpus():
    # MXFP8 expert parallelism over 8 GPUs against a float32 dense MoE on one device: the output and
    # the gradients of the tokens, both expert weights, and the routing weights. Balanced routing
    # drops nothing and leaves most of each receiver chunk unwritten. Skewed routing sends the first
    # GPU's experts more than their chunks hold, which drops about a quarter of all assignments, and
    # leaves one chunk empty; the reference then computes only the assignments the capacity gate keeps. BF16 expert
    # parallelism runs on the same inputs and must still match at its own tolerance.
    mesh = _ep8_sm100_mesh()

    tokens = _EP8_DEVICES * _EP8_TOKENS_PER_DEVICE
    k_x, k_weights, k_w13, k_w2, k_cotangent, k_balanced, k_skewed = jax.random.split(jax.random.key(67), 7)
    x = jax.random.normal(k_x, (tokens, _EP8_HIDDEN), jnp.bfloat16)
    combine_weights = jax.nn.softmax(jax.random.normal(k_weights, (tokens, _EP8_TOPK)), axis=-1).astype(jnp.bfloat16)
    # Unit-scale expert activations, as in the MXFP8 expert MLP's own tests.
    w_up_gate = jax.random.normal(k_w13, (_EP8_EXPERTS, _EP8_HIDDEN, 2 * _EP8_INTERMEDIATE)) / _EP8_HIDDEN**0.5
    w_down = jax.random.normal(k_w2, (_EP8_EXPERTS, _EP8_INTERMEDIATE, _EP8_HIDDEN)) / _EP8_INTERMEDIATE**0.5
    w_up_gate, w_down = w_up_gate.astype(jnp.bfloat16), w_down.astype(jnp.bfloat16)
    cotangent = jax.random.normal(k_cotangent, (tokens, _EP8_HIDDEN), jnp.bfloat16)
    operands = (x, w_up_gate, w_down, combine_weights)

    @jax.jit
    def dense(x, w_up_gate, w_down, combine_weights, selected_experts, kept, cotangent):
        def layer(x, w_up_gate, w_down, combine_weights):
            return _dense_moe_output(x, selected_experts, combine_weights * kept, w_up_gate, w_down)

        out, pullback = jax.vjp(layer, x, w_up_gate, w_down, combine_weights)
        return out, *pullback(cotangent)

    def ep_step(mxfp8: ExpertMxfp8):
        def layer(x, w_up_gate, w_down, combine_weights, selected_experts):
            return moe_mlp(
                x,
                selected_experts,
                combine_weights,
                w_up_gate,
                w_down,
                implementation="ragged_all_to_all",
                mesh=mesh,
                report_capacity_overflow=True,
                capacity_factor=_EP8_CAPACITY_FACTOR,
                ragged_expert_mxfp8=mxfp8,
            )

        def loss(x, w_up_gate, w_down, combine_weights, selected_experts, cotangent):
            return jnp.sum(layer(x, w_up_gate, w_down, combine_weights, selected_experts)[0] * cotangent)

        def step(x, w_up_gate, w_down, combine_weights, selected_experts, cotangent):
            # The forward alone runs the expert MLP's `apply`; the gradient runs `forward` and `backward`.
            out, counts = layer(x, w_up_gate, w_down, combine_weights, selected_experts)
            gradients = jax.grad(loss, argnums=range(4))(
                x, w_up_gate, w_down, combine_weights, selected_experts, cotangent
            )
            return out, counts.dropped, *gradients

        return _jit_without_command_buffers(step)

    batch = NamedSharding(mesh, P(("data", "expert"), None))
    experts = NamedSharding(mesh, P("expert", None, None))
    ep_operands = (
        jax.sharding.reshard(x, batch),
        jax.sharding.reshard(w_up_gate, experts),
        jax.sharding.reshard(w_down, experts),
        jax.sharding.reshard(combine_weights, batch),
    )
    ep_cotangent = jax.sharding.reshard(cotangent, batch)
    steps = {mxfp8: ep_step(mxfp8) for mxfp8 in (ExpertMxfp8.NONE, ExpertMxfp8.ALL)}
    # Token tensors are compared per GPU shard, weight gradients per expert.
    quantities = (
        ("output", _EP8_DEVICES),
        ("x grad", _EP8_DEVICES),
        ("w_up_gate grad", _EP8_EXPERTS),
        ("w_down grad", _EP8_EXPERTS),
        ("combine_weights grad", _EP8_DEVICES),
    )

    failures = []
    expected_drops = {}
    for routing, key in (("balanced", k_balanced), ("skewed", k_skewed)):
        selected_experts = _ep8_routing(key, skewed=routing == "skewed")
        kept = _first_assignments_of_each_expert(np.asarray(selected_experts), _EP8_EXPERT_ROWS)
        expected_drops[routing] = int(np.sum(~kept))
        with jax.default_matmul_precision("highest"):
            expected = dense(
                *(operand.astype(jnp.float32) for operand in operands),
                selected_experts,
                jnp.asarray(kept, jnp.float32),
                cotangent.astype(jnp.float32),
            )
        with jax.set_mesh(mesh):
            for mxfp8, step in steps.items():
                out, dropped, *gradients = step(
                    *ep_operands, jax.sharding.reshard(selected_experts, batch), ep_cotangent
                )
                label = f"{routing} mxfp8={mxfp8}"
                if int(dropped) != expected_drops[routing]:
                    failures.append(f"{label}: dropped {int(dropped)} instead of {expected_drops[routing]}")
                report = []
                for (name, slices), actual, reference in zip(quantities, (out, *gradients), expected, strict=True):
                    if not np.isfinite(np.asarray(actual, dtype=np.float32)).all():
                        failures.append(f"{label} {name}: not finite")
                        continue
                    frobenius = _worst_slice_relative_error(actual, reference, slices=1)
                    worst_slice = _worst_slice_relative_error(actual, reference, slices=slices)
                    max_error = _relative_max_error(actual, reference)
                    report.append(f"{name} frob={frobenius:.3e} worst-slice={worst_slice:.3e} max={max_error:.3e}")
                    if mxfp8 == ExpertMxfp8.ALL and not worst_slice < _MXFP8_MOE_RELATIVE_TOLERANCE:
                        failures.append(f"{label} {name}: worst-slice relative Frobenius error {worst_slice:.3e}")
                    if mxfp8 == ExpertMxfp8.NONE and not max_error < _BF16_MOE_RELATIVE_TOLERANCE:
                        failures.append(f"{label} {name}: relative max error {max_error:.3e}")
                print(f"{label} vs float32 dense (dropped {int(dropped)}): " + "; ".join(report))

    # The routings must do what they claim, or the cases they name go untested.
    assert expected_drops["balanced"] == 0 and expected_drops["skewed"] > 0, expected_drops
    assert not failures, failures


def _filled_transport_buffer(fill: float):
    """A `_transport_buffer` whose unspecified contents are ``fill`` everywhere."""

    def transport_buffer(rows, hidden_dim, dtype, tie, site):
        del tie, site
        return jnp.full((rows, hidden_dim), fill, dtype)

    return transport_buffer


# The unwritten-rows test's layout: with two GPUs on the expert axis, each holds 6 experts and runs
# them in two chunks of 3, as the hero's GPUs do.
_UNWRITTEN_ROWS_EXPERTS = 12
_UNWRITTEN_ROWS_RANDOM_ROUTINGS = 16


def _unwritten_rows_routings(
    *, tokens: int, num_experts: int, topk: int, shards: int
) -> list[tuple[str, jax.Array, jax.Array]]:
    """Routings that leave transport rows unwritten in different ways: (name, selected, valid).

    Experts ``[0, 6)`` live on the first expert-axis rank and ``[6, 12)`` on the second; each rank's
    chunks hold three experts. Token shards are contiguous blocks of ``tokens // shards``.
    """
    local = num_experts // 2
    chunk = local // 2
    every_fourth_padded = jnp.arange(tokens) % 4 != 1

    def random_routing(seed: int) -> jax.Array:
        return jax.random.randint(jax.random.key(seed), (tokens, topk), 0, num_experts, dtype=jnp.int32)

    routings = [
        (f"random-{seed}", random_routing(seed), every_fourth_padded)
        for seed in range(_UNWRITTEN_ROWS_RANDOM_ROUTINGS)
    ]
    base = random_routing(100)
    per_shard = tokens // shards
    first_shard = jnp.arange(tokens) < per_shard
    # Shard i's tokens pick experts 3i and 3i + 1 (mod 12), so consecutive shards use different chunks.
    pair_start = (jnp.arange(tokens) // per_shard * chunk) % num_experts
    spread_pairs = jnp.stack([pair_start, pair_start + 1], axis=1).astype(jnp.int32)
    routings += [
        # An expert that no token selects has an empty group on every receiver.
        ("expert-unused", jnp.where(base == 0, 1, base), every_fourth_padded),
        # The second rank's first chunk receives no rows at all.
        (
            "chunk-unused",
            jnp.where((base >= local) & (base < local + chunk), base - local, base),
            every_fourth_padded,
        ),
        # The second rank receives no rows in either chunk, and the first rank drops many.
        ("rank-unused", base % local, every_fourth_padded),
        # The first shard sends nothing.
        ("sender-padded", base, every_fourth_padded & ~first_shard),
        # Every token picks the same two experts: nearly every assignment drops.
        ("two-experts", jnp.broadcast_to(jnp.array([3, 4], jnp.int32), (tokens, topk)), every_fourth_padded),
        # One valid token per shard, its two experts in one chunk that no other valid token uses:
        # nothing drops, and most of each receiver's capacity stays unwritten.
        ("mostly-padded", spread_pairs, jnp.arange(tokens) % per_shard == 0),
    ]
    return routings


@pytest.mark.parametrize("routing_weight_gradient", list(_RoutingWeightGradient), ids=lambda g: str(g))
def test_ragged_moe_reads_no_unwritten_transport_rows_on_gpu(
    routing_weight_gradient: _RoutingWeightGradient, monkeypatch: pytest.MonkeyPatch
):
    # The transport buffers start with unspecified contents, and every consumer must read only the
    # rows a collective wrote. Filling them with NaN instead of zero must change no output or
    # gradient, in the forward, the backward, or a recompute, so a reader of an unwritten row
    # anywhere in the layer fails here. The routings cover drops, padding, empty expert groups and
    # chunks, a receiver and a sender with no rows, and multi-expert chunks, all in one executable.
    mesh = _make_ep_mesh_or_none()
    if mesh is None or jax.devices()[0].platform != "gpu":
        pytest.skip("requires an even number of >=2 GPUs")
    _force_routing_weight_gradient(monkeypatch, routing_weight_gradient)

    tokens = len(jax.devices()) * 8
    hidden_dim, intermediate_dim, topk = 16, 24, 2
    num_experts = _UNWRITTEN_ROWS_EXPERTS
    x, _selected, combine_weights, w_up_gate, w_down = _make_inputs(
        key=jax.random.key(41),
        tokens=tokens,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        topk=topk,
    )
    cotangent = jax.random.normal(jax.random.key(43), (tokens, hidden_dim), dtype=jnp.bfloat16)

    batch = NamedSharding(mesh, P(("data", "expert"), None))
    token_axis = NamedSharding(mesh, P(("data", "expert")))
    experts = NamedSharding(mesh, P("expert", None, None))
    x, combine_weights, cotangent = (
        jax.sharding.reshard(a, batch)
        for a in (x.astype(jnp.bfloat16), combine_weights.astype(jnp.bfloat16), cotangent)
    )
    w_up_gate = jax.sharding.reshard(w_up_gate.astype(jnp.bfloat16), experts)
    w_down = jax.sharding.reshard(w_down.astype(jnp.bfloat16), experts)

    def layer(x, w_up_gate, w_down, combine_weights, selected_experts, token_valid):
        return moe_mlp(
            x,
            selected_experts,
            combine_weights,
            w_up_gate,
            w_down,
            token_valid=token_valid,
            implementation="ragged_all_to_all",
            mesh=mesh,
            report_capacity_overflow=True,
            capacity_factor=0.5,
        )

    def loss(x, w_up_gate, w_down, combine_weights, routing):
        # A fresh function for each fill: jax.checkpoint caches its trace by function, and a cached
        # trace would keep the previous fill in the recompute and the backward.
        out, _ = jax.checkpoint(lambda *operands: layer(*operands))(x, w_up_gate, w_down, combine_weights, *routing)
        return jnp.sum(out * cotangent)

    def run(x, w_up_gate, w_down, combine_weights, routing):
        out, counts = layer(x, w_up_gate, w_down, combine_weights, *routing)
        return out, counts.dropped, jax.grad(loss, argnums=range(4))(x, w_up_gate, w_down, combine_weights, routing)

    def zero_and_nan(*args):
        # One executable for every routing: each further program with ragged transports asks NCCL
        # for another symmetric-memory window, which a preallocated test process may not have room for.
        results = []
        for fill in (0.0, jnp.nan):
            monkeypatch.setattr(ep_ragged_all_to_all, "_transport_buffer", _filled_transport_buffer(fill))
            results.append(run(*args))
        return results

    routings = _unwritten_rows_routings(tokens=tokens, num_experts=num_experts, topk=topk, shards=len(jax.devices()))
    dropped = {}
    with jax.set_mesh(mesh):
        step = jax.jit(zero_and_nan)
        for name, selected_experts, token_valid in routings:
            routing = (jax.sharding.reshard(selected_experts, batch), jax.sharding.reshard(token_valid, token_axis))
            zero_filled, nan_filled = step(x, w_up_gate, w_down, combine_weights, routing)
            dropped[name] = int(zero_filled[1])
            for zero, nan in zip(jax.tree.leaves(zero_filled), jax.tree.leaves(nan_filled), strict=True):
                nan = np.asarray(nan, dtype=np.float32)
                assert np.isfinite(nan).all(), f"{name}: a NaN-filled unwritten row reached an output"
                np.testing.assert_array_equal(nan, np.asarray(zero, dtype=np.float32), err_msg=name)

    # The routings must do what they claim, or the cases they name go untested.
    assert dropped["two-experts"] > 0 and dropped["rank-unused"] > 0, dropped
    assert dropped["mostly-padded"] == 0, dropped


@pytest.mark.timeout(900)
@pytest.mark.parametrize("num_experts", [16, 32], ids=["one-expert-chunks", "two-expert-chunks"])
def test_ragged_mxfp8_moe_reads_no_unwritten_transport_rows_on_8_sm100_gpus(
    num_experts: int, monkeypatch: pytest.MonkeyPatch
):
    # The MXFP8 expert MLP takes receiver buffers whose experts start on 256-row boundaries. Over
    # eight GPUs, NaN in every unwritten transport row, the gaps between experts included, must
    # change no output or gradient. With 32 experts each chunk holds two, so the receiver buffers
    # have gaps between experts as well as trailing rows.
    mesh = _ep8_sm100_mesh()
    tokens, hidden_dim, intermediate_dim, topk = _EP8_DEVICES * 512, 256, 256, 4
    x, selected_experts, combine_weights, w_up_gate, w_down = _make_inputs(
        key=jax.random.key(51),
        tokens=tokens,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        topk=topk,
    )
    # Skewed routing: expert 1 also takes every assignment to expert 0, which receives no rows.
    selected_experts = jnp.where(selected_experts == 0, 1, selected_experts)
    w_up_gate = w_up_gate / hidden_dim**0.5
    w_down = w_down / intermediate_dim**0.5
    cotangent = jax.random.normal(jax.random.key(52), x.shape, dtype=jnp.bfloat16)

    batch = NamedSharding(mesh, P(("data", "expert"), None))
    experts = NamedSharding(mesh, P("expert", None, None))
    shardings = (batch, experts, experts, batch)
    operands = tuple(
        jax.sharding.reshard(a.astype(jnp.bfloat16), s)
        for a, s in zip((x, w_up_gate, w_down, combine_weights), shardings, strict=True)
    )
    routing = jax.sharding.reshard(selected_experts, batch)
    cotangent = jax.sharding.reshard(cotangent, batch)

    def layer(x, w_up_gate, w_down, combine_weights, routing):
        return moe_mlp(
            x,
            routing,
            combine_weights,
            w_up_gate,
            w_down,
            implementation="ragged_all_to_all",
            mesh=mesh,
            report_capacity_overflow=True,
            # Room for expert 1's doubled share in its own chunk, so nothing drops.
            capacity_factor=6.0,
            ragged_expert_mxfp8=ExpertMxfp8.ALL,
        )

    def run(operands, routing, cotangent):
        def loss(*operands):
            out, counts = layer(*operands, routing)
            return jnp.sum(out.astype(jnp.float32) * cotangent.astype(jnp.float32)), (out, counts.dropped)

        return jax.grad(loss, argnums=range(4), has_aux=True)(*operands)

    def zero_and_nan(operands, routing, cotangent):
        results = []
        for fill in (0.0, jnp.nan):
            monkeypatch.setattr(ep_ragged_all_to_all, "_transport_buffer", _filled_transport_buffer(fill))
            results.append(run(operands, routing, cotangent))
        return results

    with jax.set_mesh(mesh):
        zero_filled, nan_filled = _jit_without_command_buffers(zero_and_nan)(operands, routing, cotangent)

    for zero, nan in zip(jax.tree.leaves(zero_filled), jax.tree.leaves(nan_filled), strict=True):
        nan = np.asarray(nan, dtype=np.float32)
        assert np.isfinite(nan).all(), "a NaN-filled unwritten row reached an output"
        np.testing.assert_array_equal(nan, np.asarray(zero, dtype=np.float32))
    _gradients, (_out, dropped) = zero_filled
    assert int(dropped) == 0


@pytest.mark.tpu
def test_moe_mlp_runs_with_ep_axis_when_available():
    mesh = _make_ep_mesh_or_none()
    if mesh is None:
        pytest.skip("requires an even number of >=2 devices")

    tokens = len(jax.devices()) * 8
    hidden_dim = 32
    intermediate_dim = 64
    num_experts = 4
    topk = 2

    with jax.set_mesh(mesh):
        x, selected_experts, combine_weights, w_up_gate, w_down = _make_inputs(
            key=jax.random.key(1),
            tokens=tokens,
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            num_experts=num_experts,
            topk=topk,
        )

        batch_sharding = NamedSharding(mesh, P(("data", "expert"), None))
        expert_sharding = NamedSharding(mesh, P("expert", None, None))
        x = jax.sharding.reshard(x, batch_sharding)
        selected_experts = jax.sharding.reshard(selected_experts, batch_sharding)
        combine_weights = jax.sharding.reshard(combine_weights, batch_sharding)
        w_up_gate = jax.sharding.reshard(w_up_gate, expert_sharding)
        w_down = jax.sharding.reshard(w_down, expert_sharding)

        out = jax.jit(functools.partial(moe_mlp, activation=ActivationFunctionEnum.silu, mesh=None))(
            x,
            selected_experts,
            combine_weights,
            w_up_gate,
            w_down,
        )
        assert out.shape == (tokens, hidden_dim)
        assert jnp.isfinite(out).all()

        out_ragged = jax.jit(
            functools.partial(
                moe_mlp,
                activation=ActivationFunctionEnum.silu,
                implementation="ragged_all_to_all",
                mesh=None,
            )
        )(
            x,
            selected_experts,
            combine_weights,
            w_up_gate,
            w_down,
        )
        assert out_ragged.shape == (tokens, hidden_dim)
        assert jnp.isfinite(out_ragged).all()


def test_functional_moe_mlp_accepts_enum_and_callable_activation():
    tokens = 16
    hidden_dim = 16
    intermediate_dim = 24
    num_experts = 8
    topk = 2

    x, selected_experts, combine_weights, w_up_gate, w_down = _make_inputs(
        key=jax.random.key(2),
        tokens=tokens,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        topk=topk,
    )

    y_enum = moe_mlp(
        x,
        selected_experts,
        combine_weights,
        w_up_gate,
        w_down,
        activation=ActivationFunctionEnum.silu,
        mesh=None,
    )
    y_callable = moe_mlp(
        x,
        selected_experts,
        combine_weights,
        w_up_gate,
        w_down,
        activation=lambda t: jax.nn.silu(t),
        mesh=None,
    )
    np.testing.assert_allclose(np.asarray(y_callable), np.asarray(y_enum), rtol=1e-5, atol=1e-5)


@pytest.mark.tpu
def test_moe_mlp_reports_positive_drop_count_in_ring_ep_when_over_capacity():
    mesh = _make_ep_mesh_or_none()
    if mesh is None:
        pytest.skip("requires an even number of >=2 devices")

    tokens = len(jax.devices()) * 8
    hidden_dim = 16
    intermediate_dim = 24
    num_experts = 4
    topk = 2

    key = jax.random.key(5)
    x = jax.random.normal(key, (tokens, hidden_dim), dtype=jnp.float32)
    selected_experts = jnp.zeros((tokens, topk), dtype=jnp.int32)
    combine_weights = jnp.full((tokens, topk), 0.5, dtype=jnp.float32)
    w_up_gate = jax.random.normal(
        jax.random.key(6), (num_experts, hidden_dim, 2 * intermediate_dim), dtype=jnp.float32
    )
    w_down = jax.random.normal(jax.random.key(7), (num_experts, intermediate_dim, hidden_dim), dtype=jnp.float32)

    with jax.set_mesh(mesh):
        batch_sharding = NamedSharding(mesh, P(("data", "expert"), None))
        expert_sharding = NamedSharding(mesh, P("expert", None, None))
        x = jax.sharding.reshard(x, batch_sharding)
        selected_experts = jax.sharding.reshard(selected_experts, batch_sharding)
        combine_weights = jax.sharding.reshard(combine_weights, batch_sharding)
        w_up_gate = jax.sharding.reshard(w_up_gate, expert_sharding)
        w_down = jax.sharding.reshard(w_down, expert_sharding)

        out, dispatch_counts = jax.jit(
            functools.partial(moe_mlp, implementation="ring", mesh=None, report_capacity_overflow=True)
        )(
            x,
            selected_experts,
            combine_weights,
            w_up_gate,
            w_down,
        )

    assert out.shape == (tokens, hidden_dim)
    assert dispatch_counts.dropped.shape == ()
    assert int(dispatch_counts.dropped) > 0


@pytest.mark.tpu
def test_moe_mlp_reports_positive_drop_count_in_ragged_a2a_when_over_capacity():
    mesh = _make_ep_mesh_or_none()
    if mesh is None:
        pytest.skip("requires an even number of >=2 devices")

    tokens = len(jax.devices()) * 8
    hidden_dim = 16
    intermediate_dim = 24
    num_experts = 4
    topk = 2

    key = jax.random.key(15)
    x = jax.random.normal(key, (tokens, hidden_dim), dtype=jnp.float32)
    selected_experts = jnp.zeros((tokens, topk), dtype=jnp.int32)
    combine_weights = jnp.full((tokens, topk), 0.5, dtype=jnp.float32)
    w_up_gate = jax.random.normal(
        jax.random.key(16), (num_experts, hidden_dim, 2 * intermediate_dim), dtype=jnp.float32
    )
    w_down = jax.random.normal(jax.random.key(17), (num_experts, intermediate_dim, hidden_dim), dtype=jnp.float32)

    with jax.set_mesh(mesh):
        batch_sharding = NamedSharding(mesh, P(("data", "expert"), None))
        expert_sharding = NamedSharding(mesh, P("expert", None, None))
        x = jax.sharding.reshard(x, batch_sharding)
        selected_experts = jax.sharding.reshard(selected_experts, batch_sharding)
        combine_weights = jax.sharding.reshard(combine_weights, batch_sharding)
        w_up_gate = jax.sharding.reshard(w_up_gate, expert_sharding)
        w_down = jax.sharding.reshard(w_down, expert_sharding)

        out, dispatch_counts = jax.jit(
            functools.partial(moe_mlp, implementation="ragged_all_to_all", mesh=None, report_capacity_overflow=True)
        )(
            x,
            selected_experts,
            combine_weights,
            w_up_gate,
            w_down,
        )

    assert out.shape == (tokens, hidden_dim)
    assert dispatch_counts.dropped.shape == ()
    assert int(dispatch_counts.dropped) > 0


@pytest.mark.tpu
@pytest.mark.parametrize("traced_capacity", [False, True])
@pytest.mark.parametrize(
    "capacity, expected",
    [
        (0, [[0, 0, 0, 0], [0, 0, 0, 0]]),
        (3, [[3, 0, 0, 0], [0, 0, 3, 0]]),
        (4, [[3, 0, 0, 0], [1, 0, 4, 0]]),
        (5, [[3, 0, 0, 0], [2, 0, 4, 1]]),
        (6, [[3, 1, 0, 0], [2, 0, 4, 1]]),
        (20, [[3, 1, 0, 0], [2, 0, 4, 1]]),
    ],
)
def test_ragged_a2a_receiver_clipping_respects_capacity(capacity, expected, traced_capacity):
    group_sizes = jnp.array(
        [
            [3, 1, 0, 0],
            [2, 0, 4, 1],
        ],
        dtype=jnp.int32,
    )

    def clip(counts, limit):
        return grug_moe._clip_receiver_group_sizes(counts, local_expert_size=2, receiver_capacity=limit)

    if traced_capacity:
        clipped = jax.jit(clip)(group_sizes, jnp.asarray(capacity, dtype=jnp.int32))
    else:
        clipped = jax.jit(clip, static_argnums=1)(group_sizes, capacity)
    np.testing.assert_array_equal(clipped, np.asarray(expected, dtype=np.int32))


# The transport buffer's traced minimum, as XLA names the opcode in optimized HLO.
MINIMUM_OPCODE = "kMinimum"


def _optimized_hlo_opcode_count(fill_fn, opcode_name: str) -> int:
    tie = jnp.asarray([1, 7, 0, 3], dtype=jnp.int32)
    executable = jax.jit(fill_fn).lower(tie).compile().runtime_executable()
    return sum(
        instruction.opcode.name == opcode_name
        for module in executable.hlo_modules()
        for computation in module.computations()
        for instruction in computation.instructions()
    )


@pytest.mark.tpu
def test_transport_buffer_is_not_a_foldable_constant():
    assert (
        _optimized_hlo_opcode_count(
            lambda tie: _transport_buffer(4, 3, jnp.float32, tie, site=_TransportBufferSite.DISPATCH_OUTPUT),
            MINIMUM_OPCODE,
        )
        == 1
    )
    assert (
        _optimized_hlo_opcode_count(
            lambda tie: jnp.broadcast_to((jnp.minimum(tie[0], 5) * 0).astype(jnp.float32), (4, 3)), MINIMUM_OPCODE
        )
        == 0
    ), "the folding probe no longer folds, so this test can no longer detect a foldable fill"


@pytest.mark.tpu
def test_transport_buffer_sites_prevent_cse():
    def distinct_sites(tie):
        return (
            _transport_buffer(4, 3, jnp.float32, tie, site=_TransportBufferSite.DISPATCH_OUTPUT),
            _transport_buffer(4, 3, jnp.float32, tie, site=_TransportBufferSite.DISPATCH_COTANGENT),
        )

    def repeated_site(tie):
        fill = _transport_buffer(4, 3, jnp.float32, tie, site=_TransportBufferSite.DISPATCH_OUTPUT)
        return fill, fill

    assert _optimized_hlo_opcode_count(distinct_sites, MINIMUM_OPCODE) == 2
    assert (
        _optimized_hlo_opcode_count(repeated_site, MINIMUM_OPCODE) == 1
    ), "the CSE probe no longer merges repeated sites, so this test can no longer detect a site collision"


def test_routing_counts_stay_exact_past_the_float32_integer_range():
    # 2**24 + 1 is the first count float32 cannot hold; a frozen-bias hot expert passes it on 11 hero racks.
    num_tokens = 2**24 + 1
    selected_experts = jnp.zeros((num_tokens, 1), dtype=jnp.int32)
    router_scores = jnp.zeros((num_tokens, 1), dtype=jnp.float32)
    token_valid = jnp.ones((num_tokens,), dtype=jnp.bool_)
    mesh = Mesh(np.asarray(jax.devices()[:1]), axis_names=("data",), axis_types=(AxisType.Explicit,))

    @jax.jit
    def reduced_counts(selected, scores, valid):
        selected, scores = (jax.sharding.reshard(x, P("data", None)) for x in (selected, scores))
        valid = jax.sharding.reshard(valid, P("data"))
        local = grug_moe.moe_routing_stats_local(
            selected, scores, scores, valid, mesh.abstract_mesh, batch_axes=("data",), num_experts=1
        )
        stacked = {**jax.tree.map(lambda x: x[None], local), "qb_beta": jnp.zeros((1, 1))}
        return grug_moe.reduce_moe_routing_stats(stacked, num_experts=1, num_experts_per_token=1)["routing_counts"]

    with jax.set_mesh(mesh):
        counts = reduced_counts(selected_experts, router_scores, token_valid)

    assert int(np.asarray(counts)[0, 0]) == num_tokens


@pytest.mark.multidevice
def test_combine_in_fp32_matches_an_fp32_combine_reference_on_eight_devices():
    with use_test_devices(8) as devices:
        mesh = Mesh(
            np.asarray(devices).reshape(2, 4, 1),
            axis_names=("data", "expert", "model"),
            axis_types=(AxisType.Explicit, AxisType.Explicit, AxisType.Explicit),
        )
        tokens, hidden, inter, experts, topk = 64, 8, 4, 8, 4
        rng = np.random.default_rng(0)
        # Entries in {-1, 0, 1} and a linear activation keep every expert output row an integer of magnitude at
        # most 128, exact in bfloat16, so the combine is the only place the paths can round.
        x = rng.integers(-1, 2, (tokens, hidden)).astype(np.float32)
        w_up_gate = rng.integers(-1, 2, (experts, hidden, 2 * inter)).astype(np.float32)
        w_down = rng.integers(-1, 2, (experts, inter, hidden)).astype(np.float32)
        selected = np.stack([rng.permutation(experts)[:topk] for _ in range(tokens)]).astype(np.int32)
        # Snowball-like sigmoid weights renormed to sum to 2.5; not representable in bfloat16.
        weights = 1 / (1 + np.exp(-rng.normal(size=(tokens, topk))))
        weights = (weights * (2.5 / weights.sum(-1, keepdims=True))).astype(np.float32)

        def linear(a):
            return a

        hidden_rows = np.einsum("th,tkhi->tki", x, w_up_gate[selected])
        rows = np.einsum("tki,tkih->tkh", hidden_rows[..., :inter] * hidden_rows[..., inter:], w_down[selected])
        reference = np.einsum("tkh,tk->th", rows.astype(np.float64), weights.astype(np.float64))

        batch = NamedSharding(mesh, P(("data", "expert"), None))
        expert = NamedSharding(mesh, P("expert", None, None))
        args = {
            "x": jax.device_put(jnp.asarray(x, jnp.bfloat16), batch),
            "selected": jax.device_put(jnp.asarray(selected), batch),
            "weights": jax.device_put(jnp.asarray(weights), batch),
            "w_up_gate": jax.device_put(jnp.asarray(w_up_gate, jnp.bfloat16), expert),
            "w_down": jax.device_put(jnp.asarray(w_down, jnp.bfloat16), expert),
        }

        def run(implementation, mesh, **options):
            def forward(x, selected, weights, w_up_gate, w_down):
                return grug_moe.moe_mlp(
                    x,
                    selected,
                    weights,
                    w_up_gate,
                    w_down,
                    activation=linear,
                    implementation=implementation,
                    mesh=mesh,
                    capacity_factor=4.0,
                    **options,
                )

            if mesh is None:
                local = {name: jnp.asarray(jax.device_get(value)) for name, value in args.items()}
                return jax.jit(forward)(**local)
            with jax.set_mesh(mesh):
                return jax.jit(forward)(**args)

        reference_bf16 = np.asarray(jnp.asarray(reference.astype(np.float32), jnp.bfloat16), np.float64)
        for implementation, run_mesh in (("ring", mesh), ("ring_gather_combine", mesh), ("scatter", None)):
            on = run(implementation, run_mesh, combine_in_fp32=True)
            off = run(implementation, run_mesh)
            assert on.dtype == off.dtype == jnp.bfloat16, (implementation, on.dtype, off.dtype)
            on = np.asarray(on, np.float64)
            off = np.asarray(off, np.float64)
            # One float32 sum rounded once to bfloat16: within half a bfloat16 ulp of the exact combine, plus
            # float32 slack; rounding ties aside it is the rounded reference itself.
            half_ulp = np.exp2(np.floor(np.log2(np.maximum(np.abs(reference), 1e-30))) - 8)
            assert np.all(np.abs(on - reference) <= half_ulp * (1 + 1e-4)), implementation
            assert np.mean(on == reference_bf16) > 0.99, (implementation, np.mean(on == reference_bf16))
            off_error = np.abs(off - reference).mean()
            on_error = np.abs(on - reference).mean()
            assert off_error > 1.5 * on_error, (implementation, off_error, on_error)

        with jax.set_mesh(mesh), pytest.raises(ValueError, match="combine_in_fp32"):
            grug_moe.moe_mlp(
                args["x"],
                args["selected"],
                args["weights"],
                args["w_up_gate"],
                args["w_down"],
                activation=linear,
                implementation="ragged_all_to_all",
                mesh=mesh,
                combine_in_fp32=True,
            )


@pytest.mark.parametrize(
    ("implementation", "device_count", "expert_axis_size"),
    [
        ("scatter", 1, 1),
        pytest.param("ring_filtered", 4, 2, marks=pytest.mark.multidevice),
    ],
)
def test_save_moe_remat_backward_keeps_the_forward_expert_choice(implementation, device_count, expert_axis_size):
    """With the MoE dispatch tensors saved, the gradient matches recompute_all's when the recompute rounds differently.

    Accelerators can round the recomputed router scores differently from the forward. CPU recomputes them exactly,
    so a callback adds 1e-6 to the odd experts' router weights in the backward only. Every expert ties with its
    neighbour, so this flips the top-k choice of each token whose activations sum to a positive value, and a backward
    that recomputed the choice would combine it with dispatch rows saved under the forward's choice.
    """
    axes = ("replica_dcn", "data", "expert")
    tokens, hidden, experts, topk = 64, 16, 16, 3
    capacity_factor = 8.0  # No capacity drops.
    tolerance = 1e-5
    with use_test_devices(device_count) as devices:
        mesh = jax.make_mesh(
            (1, device_count // expert_axis_size, expert_axis_size),
            axes,
            axis_types=(AxisType.Explicit,) * 3,
            devices=devices,
        )
        with jax.set_mesh(mesh):
            x_key, router_key, expert_key = jax.random.split(jax.random.key(0), 3)
            x = jax.random.normal(x_key, (tokens, hidden))
            router = jnp.repeat(jax.random.normal(router_key, (hidden, experts // 2)), 2, axis=1)
            expert_mlp = MoEExpertMlp.init(
                num_experts=experts,
                hidden_dim=hidden,
                intermediate_dim=8,
                initializer_std=0.5,
                key=expert_key,
                implementation=implementation,
                capacity_factor=capacity_factor,
                pooled_transport_capacity_factor=capacity_factor if implementation == "ring_filtered" else None,
            )
            routed_moe = QBRoutedMoE(num_experts_per_token=topk, batch_axes=axes)
            no_shift = np.zeros((hidden, experts), np.float32)
            backward_shift = [no_shift]

            @jax.custom_jvp
            def shifted_in_backward(router):
                return jax.pure_callback(
                    lambda r: np.asarray(r) + backward_shift[0],
                    jax.ShapeDtypeStruct(router.shape, router.dtype),
                    router,
                )

            shifted_in_backward.defjvp(lambda primals, tangents: (shifted_in_backward(*primals), tangents[0]))

            def block(x, router, expert_mlp):
                routed, _ = routed_moe(
                    x,
                    jnp.ones(tokens, dtype=jnp.bool_),
                    router=shifted_in_backward(router),
                    router_bias=jnp.zeros(experts),
                    expert_mlp=expert_mlp,
                    mesh=mesh,
                )
                return routed

            def gradients(policy, shift):
                backward_shift[0] = no_shift
                routed, vjp = jax.vjp(jax.jit(jax.checkpoint(block, policy=policy)), x, router, expert_mlp)
                # Callbacks run asynchronously; the forward's must finish before the shift applies.
                jax.block_until_ready((routed, vjp))
                backward_shift[0] = shift
                return vjp(jnp.cos(routed))

            odd_experts_up = no_shift.copy()
            odd_experts_up[:, 1::2] = 1e-6
            recompute_all = gradients(None, no_shift)
            save_moe = gradients(jax.checkpoint_policies.save_only_these_names(*MOE_REMAT_SAVE_NAMES), odd_experts_up)

    for expected, actual in zip(jax.tree.leaves(recompute_all), jax.tree.leaves(save_moe), strict=True):
        np.testing.assert_allclose(
            actual, expected, rtol=tolerance, atol=tolerance * float(jnp.max(jnp.abs(expected)))
        )
