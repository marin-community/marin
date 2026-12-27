# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared types, routing helpers, and layout utilities for Grug MoE."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple, TypeAlias, cast, get_args

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jaxtyping import Array, Bool, Float, Int, Key

from levanter.grug.sharding import _current_sharding
from levanter.utils.activation import ActivationFunctionEnum
from levanter.utils.profiling import named_call

_DEFAULT_EP_CAPACITY_FACTOR = 1.25
# #2710 used 1.25 as the practical EP ring default to avoid over/under-packing.


def _pack_pairs_u32(a: jax.Array, b: jax.Array) -> jax.Array:
    """Interleave two 16-bit ``[..., F]`` arrays as ``[..., 2F]``."""
    ai = jax.lax.bitcast_convert_type(a, jnp.uint16).astype(jnp.uint32)
    bi = jax.lax.bitcast_convert_type(b, jnp.uint16).astype(jnp.uint32)
    packed = ai | (bi << jnp.uint32(16))
    # A uint32 -> 16-bit bitcast appends an axis of 2, little end first, so `a` leads.
    return jax.lax.bitcast_convert_type(packed, a.dtype).reshape(*a.shape[:-1], 2 * a.shape[-1])


def _unpack_pairs_u32(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """``[..., 2F]`` of a 16-bit dtype -> ``([..., F], [..., F])``, undoing ``_pack_pairs_u32``."""
    pairs = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    packed = jax.lax.bitcast_convert_type(pairs, jnp.uint32)
    lo = (packed & jnp.uint32(0xFFFF)).astype(jnp.uint16)
    hi = (packed >> jnp.uint32(16)).astype(jnp.uint16)
    return (
        jax.lax.bitcast_convert_type(lo, x.dtype),
        jax.lax.bitcast_convert_type(hi, x.dtype),
    )


# `bitcast_convert_type` has no AD rule, so the interleave carries its own transpose.
@jax.custom_vjp
def _interleave_halves(gate: jax.Array, up: jax.Array) -> jax.Array:
    return _pack_pairs_u32(gate, up)


def _interleave_halves_fwd(gate, up):
    return _pack_pairs_u32(gate, up), None


def _interleave_halves_bwd(_, ct):
    return _unpack_pairs_u32(ct)


_interleave_halves.defvjp(_interleave_halves_fwd, _interleave_halves_bwd)


def _interleave_gate_up(moe_w13: jax.Array, moe_dim: int) -> jax.Array:
    """grug w13 [E,H,2I] gate=[:I], up=[I:] -> interleaved [g0,u0,g1,u1,...] (QuACK layout)."""
    # The split's width check matters here: the packed path would broadcast mismatched halves
    # against each other and return a wrong-width array instead of raising.
    gate, up = split_moe_w13_output(moe_w13, intermediate_dim=moe_dim, interleaved=False)
    if moe_w13.dtype.itemsize != 2:
        return jnp.stack([gate, up], axis=-1).reshape(moe_w13.shape)
    return _interleave_halves(gate, up)


def _deinterleave_gate_up(moe_w13_interleaved: jax.Array) -> jax.Array:
    """Undo ``_interleave_gate_up``: interleaved [g0,u0,g1,u1,...] -> grug w13 gate=[:I], up=[I:]."""
    if moe_w13_interleaved.dtype.itemsize == 2:
        gate, up = _unpack_pairs_u32(moe_w13_interleaved)
    else:
        pairs = moe_w13_interleaved.reshape(*moe_w13_interleaved.shape[:-1], -1, 2)
        gate, up = pairs[..., 0], pairs[..., 1]
    return jnp.concatenate([gate, up], axis=-1)


def _swiglu_gate_up_backward(gu: jax.Array, dh: jax.Array) -> jax.Array:
    """Cotangent of the interleaved gate/up pre-activations, given the SwiGLU output's."""
    if gu.dtype.itemsize == 2:
        gate, up = _unpack_pairs_u32(gu)
    else:
        gate, up = gu[..., 0::2], gu[..., 1::2]
    sg = jax.nn.sigmoid(gate)
    silu = gate * sg
    dgate = dh * up * (sg + silu * (1.0 - sg))
    dup = dh * silu
    if gu.dtype.itemsize == 2:
        return _pack_pairs_u32(dgate.astype(gu.dtype), dup.astype(gu.dtype))
    return jnp.stack([dgate, dup], axis=-1).reshape(gu.shape)


PspecAxis: TypeAlias = str | tuple[str, ...] | None
MoeActivation: TypeAlias = ActivationFunctionEnum | Callable[[jax.Array], jax.Array]
MoeImplementation: TypeAlias = Literal[
    "ring",  # Expert-parallel all-gather + psum-scatter backend.
    "selected_ep_decode",  # Small EP decode with resident expert matrices.
    "ring_gather_combine",  # `ring` moving activations only by gather; the default on GPUs.
    "ring_filtered",  # Expert-parallel all-to-all sending each token only to shards that own its experts.
    "ragged_all_to_all",  # Expert-parallel ragged all-to-all backend.
    "fixed_all_to_all",  # Expert-parallel all-to-all with fixed sender/expert cells.
    "fixed_pooled_wave_all_to_all",  # Destination-pooled static waves with fixed receiver buffers.
    "deepep",  # Expert-parallel DeepEP intranode dispatch/combine backend.
    "scatter",  # Single-process grouped GMM with scatter-add combine.
    "sonic",  # Single-process raw Sonic Triton gather/combine backend.
    "sonic_cute",  # Single-process QuACK SM100 (Blackwell/B200) grouped-GEMM backend.
]
_VALID_MOE_IMPLEMENTATIONS = get_args(MoeImplementation)
_EP_MOE_IMPLEMENTATIONS = (
    "ring",
    "ring_gather_combine",
    "ring_filtered",
    "ragged_all_to_all",
    "fixed_all_to_all",
    "fixed_pooled_wave_all_to_all",
    "deepep",
)
_TRANSPORT_CAPACITY_MOE_IMPLEMENTATIONS = ("ring_filtered", "fixed_pooled_wave_all_to_all")
# Local means no collectives over an expert axis. These backends can still run
# under ordinary data/model sharding through the no-EP shard_map path.
_LOCAL_MOE_IMPLEMENTATIONS = (
    "scatter",
    "sonic",
    "sonic_cute",
)

_CHECKPOINT_DISPATCH_INPUT = "grug_moe_dispatch_input"
_CHECKPOINT_EXPERT_HIDDEN = "grug_moe_expert_hidden"
_CHECKPOINT_DISPATCH_OUTPUT = "grug_moe_dispatch_output"
_CHECKPOINT_MOE_OUTPUT = "grug_moe_output"
_CHECKPOINT_SELECTED_EXPERTS = "grug_moe_selected_experts"
# Integer routing maps (send slots, expert rows, group sizes); only ring_filtered tags them.
_CHECKPOINT_ROUTING = "grug_moe_routing"

# Save the forward's top-k choice with the dispatch tensors so remat can reuse
# both without repeating EP collectives. A near-tie can flip during recompute
# and send the saved rows' gradients to other tokens and experts. The routing
# maps are saved too, so the recompute skips the routing sorts as well.
MOE_REMAT_SAVE_NAMES = (
    _CHECKPOINT_SELECTED_EXPERTS,
    _CHECKPOINT_DISPATCH_INPUT,
    _CHECKPOINT_EXPERT_HIDDEN,
    _CHECKPOINT_DISPATCH_OUTPUT,
    _CHECKPOINT_MOE_OUTPUT,
    _CHECKPOINT_ROUTING,
)


class CapacityDrops(NamedTuple):
    """Transport capacity drops and optional mesh-wide overflow round count."""

    sender_dropped: Int[Array, ""]
    receiver_dropped: Int[Array, ""]
    overflow_round_count: Int[Array, ""] | None = None

    @property
    def dropped(self) -> Int[Array, ""]:
        return self.sender_dropped + self.receiver_dropped


class MoeDispatchCounts(NamedTuple):
    """Assignment counts omitted from dispatch and optional overflow round count."""

    sender_dropped: Int[Array, ""]
    receiver_dropped: Int[Array, ""]
    padding_skipped: Int[Array, ""]
    overflow_round_count: Int[Array, ""] | None = None

    @property
    def dropped(self) -> Int[Array, ""]:
        return self.sender_dropped + self.receiver_dropped


def padding_skipped_assignments(token_valid: Bool[Array, "T"], *, topk: int) -> Int[Array, ""]:
    """Count the expert assignments that padded tokens would otherwise have made."""
    return jnp.sum(~token_valid, dtype=jnp.int32) * topk


@dataclass(frozen=True)
class MoEExpertMlpPspecs:
    """Logical sharding axes for local MoE expert MLP weights."""

    expert: PspecAxis = "expert"
    hidden: PspecAxis = "data"
    intermediate: PspecAxis = "model"

    @property
    def w_gate_up(self) -> P:
        return P(self.expert, self.hidden, self.intermediate)

    @property
    def w_down(self) -> P:
        return P(self.expert, self.intermediate, self.hidden)


def validate_moe_implementation(implementation: MoeImplementation | str | None) -> None:
    """Raise unless `implementation` is None or a known implementation, without initializing JAX."""
    if implementation is not None and implementation not in _VALID_MOE_IMPLEMENTATIONS:
        valid = ", ".join(repr(choice) for choice in _VALID_MOE_IMPLEMENTATIONS)
        raise ValueError(f"implementation must be one of {valid} or None, got {implementation!r}")


def resolve_moe_implementation(implementation: MoeImplementation | str | None) -> MoeImplementation:
    """Validate `implementation`, mapping None to `ring_gather_combine` on GPUs and to `ring` on other backends.

    Mapping None reads JAX's default backend, which initializes JAX.
    """
    if implementation is None:
        # XLA's GPU scatter-adds are slow, and become sorts under deterministic ops. On TPU the gather combine made
        # steps 9% slower (#9860).
        return "ring_gather_combine" if jax.default_backend() == "gpu" else "ring"
    validate_moe_implementation(implementation)
    return cast(MoeImplementation, implementation)


def split_moe_w13_output(
    w13_out: Float[Array, "... I2"], *, intermediate_dim: int, interleaved: bool
) -> tuple[Float[Array, "... I"], Float[Array, "... I"]]:
    expected = 2 * intermediate_dim
    if w13_out.shape[-1] != expected:
        raise ValueError(f"w13 output last dimension must be {expected}, got shape={w13_out.shape}")
    if interleaved:
        return w13_out[..., 0::2], w13_out[..., 1::2]
    gate, up = jnp.split(w13_out, [intermediate_dim], axis=-1)
    return gate, up


def _init_weight(key: Key[Array, ""], shape: tuple[int, ...], std: float, spec: P) -> Float[Array, "..."]:
    # Sharding only after sampling leaves full expert-bank RNG temporaries on each chip.
    return std * jax.random.truncated_normal(key, -3, 3, shape, out_sharding=_current_sharding(spec))


@named_call
def _prepare_moe_dispatch(
    x: Float[Array, "T H"],
    selected_experts: Int[Array, "T K"],
    combine_weights: Float[Array, "T K"],
    token_valid: Bool[Array, "T"],
    *,
    num_experts: int,
    combine_in_fp32: bool = False,
) -> tuple[
    Float[Array, "TK H"],
    Float[Array, "TK"],
    Int[Array, "TK"],
    Int[Array, "E"],
]:
    """Flatten + argsort by expert into grouped layout for GMM."""
    # #2704: keep argsort-grouped dispatch as the canonical compact routing
    # strategy, matching the behavior carried forward from 89318a910.
    tokens, topk = selected_experts.shape
    assignment_valid = _assignment_validity(token_valid, tokens=tokens, topk=topk)
    expert_ids = jnp.where(assignment_valid, selected_experts.reshape(tokens * topk), num_experts)
    dispatch_weights = jnp.where(assignment_valid, combine_weights.reshape(tokens * topk), 0)

    sort_idx = jnp.argsort(expert_ids, axis=0)
    token_ids = jnp.arange(tokens * topk, dtype=jnp.int32) // topk
    token_ids_sort = token_ids[sort_idx]
    x_sort = x[token_ids_sort]
    w_sort = dispatch_weights[sort_idx]
    if not combine_in_fp32:
        w_sort = w_sort.astype(x.dtype)
    group_sizes = jnp.bincount(expert_ids, length=num_experts).astype(jnp.int32)
    return x_sort, w_sort, token_ids_sort, group_sizes


@named_call
def _prepare_moe_dispatch_indices_with_assignment_ids(
    selected_experts: Int[Array, "T K"],
    token_valid: Bool[Array, "T"],
    *,
    num_experts: int,
) -> tuple[
    Int[Array, "TK"],
    Int[Array, "T K"],
    Int[Array, "E"],
    Int[Array, "TK"],
]:
    """Prepare expert-sorted token ids plus reverse positions without gathering x."""
    tokens, topk = selected_experts.shape
    assignments = tokens * topk
    assignment_valid = _assignment_validity(token_valid, tokens=tokens, topk=topk)
    expert_ids = jnp.where(assignment_valid, selected_experts.reshape(assignments), num_experts)

    sort_idx = jnp.argsort(expert_ids, axis=0)
    assignment_ids = jnp.arange(assignments, dtype=jnp.int32)
    sorted_assignment_ids = assignment_ids[sort_idx]
    token_ids_sort = sorted_assignment_ids // topk

    sorted_positions = jnp.arange(assignments, dtype=jnp.int32)
    dispatch_positions = jnp.zeros((assignments,), dtype=jnp.int32).at[sort_idx].set(sorted_positions)
    dispatch_positions = dispatch_positions.reshape(tokens, topk)

    group_sizes = jnp.bincount(expert_ids, length=num_experts).astype(jnp.int32)
    return token_ids_sort, dispatch_positions, group_sizes, sorted_assignment_ids


def _assignment_validity(
    token_valid: Bool[Array, "T"],
    *,
    tokens: int,
    topk: int,
) -> Bool[Array, "TK"]:
    return jnp.broadcast_to(token_valid[:, None], (tokens, topk)).reshape(tokens * topk)


def _scaled_capacity(
    assignments: Int[Array, ""],
    *,
    capacity_factor: float,
    divisor: int = 1,
    minimum: int = 1,
    maximum: int,
) -> Int[Array, ""]:
    """Return a JIT-safe logical capacity derived from dynamic assignment demand.

    ``maximum`` must be the static physical capacity the caller sized its buffers with.
    The returned capacity is clamped to ``[minimum, maximum]``.
    """
    # Keep large assignment counts precise without changing the surrounding dtype defaults.
    with jax.enable_x64():
        scaled = jnp.ceil(assignments.astype(jnp.float64) * capacity_factor / divisor)
        return jnp.clip(scaled, minimum, maximum).astype(jnp.int32)


def _zero_dropped_assignments() -> Int[Array, ""]:
    return jnp.array(0, dtype=jnp.int32)


def _chunk_capacity_drops(cu: Int[Array, "E1"], bounds: Sequence[int], caps: Sequence[int]) -> Int[Array, ""]:
    """Count assignments lost to per-chunk static capacity."""
    total = jnp.zeros((), jnp.int32)
    for chunk, cap in enumerate(caps):
        count = cu[bounds[chunk + 1]] - cu[bounds[chunk]]
        total = total + jnp.maximum(count - cap, 0).astype(jnp.int32)
    return total


def _zero_inactive_grouped_rows(values: jax.Array, cumulative_group_sizes: jax.Array) -> jax.Array:
    """Zero the rows past the last expert group, which the grouped kernels never write."""
    active_rows = cumulative_group_sizes[-1]
    return jnp.where(jnp.arange(values.shape[0])[:, None] < active_rows, values, jnp.zeros((), values.dtype))
