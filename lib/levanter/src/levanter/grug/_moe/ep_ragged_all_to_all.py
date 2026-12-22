# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Ragged all-to-all expert-parallel Grug MoE backend.

Axis names used in the shape annotations:

    Tlocal  tokens on this shard
    K       routed experts per token
    TK      routed assignments on this shard, Tlocal * K
    H       hidden size
    I       expert intermediate size
    I2      gate and up projections fused, 2 * I
    E       experts in the model
    Elocal  experts held by this shard
    Estep   experts in one capacity block or overflow round
    C       rows in a receiver buffer, the chunk or overflow-round capacity
    S       shards on the expert axis
    U       expert-granular transfers on the expert axis
    R       shadowed experts, ShadowExperts.count
    B       rows in this shard's shadow buffer
"""

import dataclasses
import functools
import logging
import math
from collections.abc import Callable
from enum import auto, IntEnum, StrEnum
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from haliax.nn.ragged_dot import ragged_dot
from levanter.utils.activation import ActivationFunctionEnum
from levanter.grug.mxfp8 import ExpertMxfp8
from levanter.grug._moe.common import (
    _assignment_validity,
    _deinterleave_gate_up,
    _interleave_gate_up,
    _scaled_capacity,
    CapacityDrops,
)
from levanter.grug._moe.sonic import (
    sonic_gather_sum,
    sonic_gather_sum_available,
    sonic_scatter_rows,
    unwritten_buffer,
)
from levanter.grug._moe.ep_common import (
    ExpertA2aParams,
    _clip_receiver_group_sizes,
    _expert_granular_a2a_params,
    _prefix_cap_counts,
    _sort_activations,
)

logger = logging.getLogger(__name__)

# QuACK's grouped GEMMs are written for SM100 and ship only with the CUDA 13 GPU extra.
_SM100_COMPUTE_CAPABILITY = 10.0

# Sequential local-expert chunks per MoE layer; capacity splits evenly across chunks. Falls
# back to a single chunk when the local expert count is not divisible.
_EXPERT_CHUNKS = 2


def capacity_block_experts(local_experts: int) -> int:
    """Experts that share one receiver capacity: a contiguous run of global expert ids within one shard."""
    chunks = _EXPERT_CHUNKS if local_experts % _EXPERT_CHUNKS == 0 and _EXPERT_CHUNKS > 1 else 1
    return local_experts // chunks


@dataclasses.dataclass(frozen=True)
class OverflowRounds:
    """Carry excess assignments in rounds with bounded send and receive buffers.

    More rows per token can reduce collective rounds at the cost of more workspace.
    The first pass keeps its own capacity.
    """

    rows_per_token: int = 1

    def __post_init__(self):
        if type(self.rows_per_token) is not int or self.rows_per_token < 1:
            raise ValueError("OverflowRounds.rows_per_token must be a positive integer")

    def capacity(self, *, local_experts: int, tokens_per_shard: int) -> int:
        """Maximum rows sent or received by one shard per round."""
        return max(local_experts, self.rows_per_token * tokens_per_shard)


@dataclasses.dataclass(frozen=True)
class ShadowExperts:
    """Compute each expert-parallel group's most-loaded experts on every shard of the group.

    On every step and layer, the ``count`` experts with the most assignments in the group are taken from the
    group-wide counts the transport already gathers. Every shard computes them for its own tokens, with their
    weights broadcast over the expert axis. Their assignments skip the all-to-all and the receivers' capacity,
    which leaves that capacity to the other experts.

    Each shard computes at most ``ceil(rows_per_token * tokens_per_shard)`` shadowed rows, filled from the
    most-loaded expert down; the rest of a shadowed expert's assignments go through the transport and its
    clipping. ``rows_per_token >= min(count, K)`` never spills, because a token picks an expert at most once.

    Shadowing changes which assignments are dropped. On the kept ones it computes the same function, up to
    rounding.
    """

    count: int
    rows_per_token: float

    def __post_init__(self):
        if self.count < 1:
            raise ValueError(f"ShadowExperts.count must be positive, got {self.count!r}")
        if self.rows_per_token <= 0:
            raise ValueError(f"ShadowExperts.rows_per_token must be positive, got {self.rows_per_token!r}")


# Selects the device-initiated ragged all-to-all kernel. The second entry is scoped to that op, so
# every other collective keeps NCCL's host-launched kernels.
RAGGED_REQUIRED_XLA_FLAGS = (
    "--xla_gpu_experimental_ragged_all_to_all_use_device_kernel=true",
    "--xla_enable_nccl_symmetric_buffers_for_collectives=raggedalltoall",
)


class _RoutingWeightGradient(StrEnum):
    """How the ragged expert-parallel backend differentiates the combine weights."""

    # <dout, y> for each assignment, read from the expert outputs, which the backward keeps.
    EXACT = auto()
    # <h, dh> / w for each expert row, from the expert MLP's own backward, where dh is the cotangent
    # of the activation h and the row's output cotangent is w * dout. The backward needs no return
    # transport. `_select_expert_mlp` says where it is inexact.
    EXPERT_SIDE = auto()


class _ExpertMlp(Protocol):
    """Runs the expert MLP over a receiver buffer laid out expert-major, with its own backward.

    Implementations take both views of the buffer's group sizes: the physical sizes, which charge
    trailing padding to the last expert, and the active sizes, which count only received rows.
    Rows past the active count are unspecified, and may be non-finite, in ``x_dispatch`` and in
    the output's cotangent. Implementations keep them out of the active output rows and out of
    the weight gradients, and leave their own output rows past the active count unspecified.

    ``backward`` also returns each row's ``<y, dy>`` in fp32, the gradient of a per-row scale
    applied to the output. With an EXPERT_SIDE ``routing_weight_gradient``, the routed-expert
    backward turns it into the routing-weight gradient, so it never needs the returned outputs.
    """

    @property
    def routing_weight_gradient(self) -> _RoutingWeightGradient:
        """The routing-weight gradient the routed-expert backward takes with this expert MLP."""
        ...

    def forward(
        self,
        x_dispatch: Float[Array, "C H"],
        moe_w13_local: Float[Array, "Estep H I2"],
        moe_w2_local: Float[Array, "Estep I H"],
        physical_group_sizes: Int[Array, "Estep"],
        active_group_sizes: Int[Array, "Estep"],
    ) -> tuple[Float[Array, "C H"], tuple[jax.Array, ...]]: ...

    def apply(
        self,
        x_dispatch: Float[Array, "C H"],
        moe_w13_local: Float[Array, "Estep H I2"],
        moe_w2_local: Float[Array, "Estep I H"],
        physical_group_sizes: Int[Array, "Estep"],
        active_group_sizes: Int[Array, "Estep"],
    ) -> tuple[Float[Array, "C H"], object]:
        """`forward`'s output without the residuals, for a forward pass whose backward recomputes.

        Also returns the value the residuals' last-produced member stands for, so a caller can
        order later work after the same stage as when it waits on `forward`'s residuals.
        """
        ...

    def backward(
        self, residuals: tuple[jax.Array, ...], cotangent: Float[Array, "C H"]
    ) -> tuple[Float[Array, "C H"], Float[Array, "Estep H I2"], Float[Array, "Estep I H"], Float[Array, "C"]]: ...


@dataclasses.dataclass(frozen=True)
class _RaggedDotExpertMlp:
    """Portable expert MLP over XLA's `ragged_dot`, including static trailing rows.

    `ragged_dot` covers the whole static buffer, so the rows past the active count are zeroed on
    the way in and on the way out. The output mask also zeroes their cotangent rows, which keeps
    them out of the weight gradients.
    """

    activation_fn: Callable[[jax.Array], jax.Array]
    routing_weight_gradient: _RoutingWeightGradient

    def _apply(self, x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes):
        active = (jnp.arange(x_dispatch.shape[0]) < jnp.sum(active_group_sizes))[:, None]
        x_dispatch = jnp.where(active, x_dispatch, 0)
        w13_out = ragged_dot(x_dispatch, moe_w13_local, physical_group_sizes)
        if _is_ungated(moe_w13_local, moe_w2_local):
            hidden = self.activation_fn(w13_out)
        else:
            gate, up = jnp.split(w13_out, [moe_w2_local.shape[1]], axis=-1)
            hidden = self.activation_fn(gate) * up
        out = ragged_dot(hidden, moe_w2_local, physical_group_sizes)
        return jnp.where(active, out, 0)

    def forward(self, x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes):
        out = self._apply(x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes)
        return out, (x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes, out)

    def apply(self, x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes):
        out = self._apply(x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes)
        return out, out

    def backward(self, residuals, cotangent):
        x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes, out = residuals
        _, vjp = jax.vjp(
            lambda x, w13, w2: self._apply(x, w13, w2, physical_group_sizes, active_group_sizes),
            x_dispatch,
            moe_w13_local,
            moe_w2_local,
        )
        dx, dw13, dw2 = vjp(cotangent)
        output_dot_cotangent = jnp.sum(out.astype(jnp.float32) * cotangent.astype(jnp.float32), axis=-1)
        return dx, dw13, dw2, output_dot_cotangent


@dataclasses.dataclass(frozen=True)
class _CuteExpertMlp:
    """Expert MLP on QuACK's SM100 grouped GEMMs, activation path and weight gradients alike.

    The grouped kernels are driven by segment boundaries, so they take the active sizes and
    leave trailing rows unspecified. SwiGLU is fused into the gate/up GEMM.
    """

    routing_weight_gradient: _RoutingWeightGradient

    @staticmethod
    def _operands(moe_w13_local, moe_w2_local, active_group_sizes):
        """The interleaved gate/up weights and the cumulative active group sizes QuACK's GEMMs take."""
        moe_dim = moe_w2_local.shape[1]
        w13_interleaved = _interleave_gate_up(moe_w13_local, moe_dim)
        cumulative_group_sizes = jnp.concatenate(
            [jnp.zeros((1,), jnp.int32), jnp.cumsum(active_group_sizes).astype(jnp.int32)]
        )
        return w13_interleaved, cumulative_group_sizes

    def forward(self, x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes):
        del physical_group_sizes
        # QuACK and CUTLASS DSL are installed only with the CUDA 13 GPU extra.
        from levanter.grug._moe.sonic_cute import _expert_mlp_quack_wgrad_fwd  # noqa: PLC0415

        w13_interleaved, cumulative_group_sizes = self._operands(moe_w13_local, moe_w2_local, active_group_sizes)
        return _expert_mlp_quack_wgrad_fwd(x_dispatch, w13_interleaved, moe_w2_local, cumulative_group_sizes)

    def apply(self, x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes):
        del physical_group_sizes
        from levanter.grug._moe.sonic_cute import _expert_mlp_quack_apply  # noqa: PLC0415

        w13_interleaved, cumulative_group_sizes = self._operands(moe_w13_local, moe_w2_local, active_group_sizes)
        return _expert_mlp_quack_apply(x_dispatch, w13_interleaved, moe_w2_local, cumulative_group_sizes)

    def backward(self, residuals, cotangent):
        from levanter.grug._moe.sonic_cute import _expert_mlp_quack_wgrad_backward  # noqa: PLC0415

        dx, dw13_interleaved, dw2, output_dot_cotangent = _expert_mlp_quack_wgrad_backward(residuals, cotangent)
        return dx, _deinterleave_gate_up(dw13_interleaved), dw2, output_dot_cotangent


def _is_ungated(moe_w13_local: Float[Array, "E H I2"], moe_w2_local: Float[Array, "E I H"]) -> bool:
    """An ungated expert bank stores ``W_up`` alone, ``[E, H, I]``; a gated one stores gate and up, ``[E, H, 2I]``."""
    return moe_w13_local.shape[-1] == moe_w2_local.shape[1]


def _cumulative_group_sizes(active_group_sizes: Int[Array, "Echunk"]) -> Int[Array, "Echunk+1"]:
    return jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(active_group_sizes).astype(jnp.int32)])


@dataclasses.dataclass(frozen=True)
class _CuteRelu2ExpertMlp:
    """Ungated ``relu(x W_up)^2 W_down`` on QuACK's SM100 grouped GEMMs.

    ReLU^2 is fused into the up-projection's epilogue and its backward into the ``d post`` GEMM's epilogue, which
    also emits the row dot ``<y, dy>``. Like ``_CuteExpertMlp`` it takes the active sizes and leaves trailing rows
    unspecified.
    """

    routing_weight_gradient: _RoutingWeightGradient

    def forward(self, x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes):
        del physical_group_sizes
        from levanter.grug._moe.sonic_cute import _relu2_expert_mlp_quack_fwd  # noqa: PLC0415

        return _relu2_expert_mlp_quack_fwd(
            x_dispatch, moe_w13_local, moe_w2_local, _cumulative_group_sizes(active_group_sizes)
        )

    def apply(self, x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes):
        out, residuals = self.forward(
            x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes
        )
        return out, residuals[3]

    def backward(self, residuals, cotangent):
        from levanter.grug._moe.sonic_cute import _relu2_expert_mlp_quack_backward  # noqa: PLC0415

        return _relu2_expert_mlp_quack_backward(residuals, cotangent)


@dataclasses.dataclass(frozen=True)
class _CuteRelu2Mxfp8ExpertMlp:
    """``_CuteRelu2ExpertMlp`` with MXFP8 operands in the three activation-path GEMMs (QuACK block-scaled SM100).

    The bf16 dispatched rows are quantized here; ReLU^2 and the quantization of ``post`` are fused into the
    up-projection's epilogue, and dReLU^2 with the quantization of ``d pre`` into the ``d post`` GEMM's. The
    weights are quantized in their stored layout. ``mxfp8_wgrads`` runs the weight gradients block-scaled too
    (operands quantized along the token axis per expert); otherwise they stay bf16.
    """

    routing_weight_gradient: _RoutingWeightGradient
    mxfp8_wgrads: bool

    def forward(self, x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes):
        del physical_group_sizes
        from levanter.grug._moe.quack_mxfp8 import (  # noqa: PLC0415
            relu2_expert_mlp_mxfp8_fwd,
            relu2_expert_mlp_mxfp8_wgrad_fwd,
        )

        fwd = relu2_expert_mlp_mxfp8_wgrad_fwd if self.mxfp8_wgrads else relu2_expert_mlp_mxfp8_fwd
        return fwd(x_dispatch, moe_w13_local, moe_w2_local, _cumulative_group_sizes(active_group_sizes))

    def apply(self, x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes):
        out, residuals = self.forward(
            x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes
        )
        return out, residuals[3]

    def backward(self, residuals, cotangent):
        from levanter.grug._moe.quack_mxfp8 import (  # noqa: PLC0415
            relu2_expert_mlp_mxfp8_backward,
            relu2_expert_mlp_mxfp8_backward_input,
        )
        from levanter.grug._moe.sonic_cute import _relu2_expert_mlp_quack_wgrads  # noqa: PLC0415

        if self.mxfp8_wgrads:
            return relu2_expert_mlp_mxfp8_backward(residuals, cotangent)
        dx, output_dot, wgrad_args = relu2_expert_mlp_mxfp8_backward_input(residuals, cotangent)
        dw_up, dw_down = _relu2_expert_mlp_quack_wgrads(*wgrad_args)
        return dx, dw_up, dw_down, output_dot


@dataclasses.dataclass(frozen=True)
class _CuteSwigluMxfp8ExpertMlp:
    """``_CuteExpertMlp`` with MXFP8 operands in the four activation-path GEMMs (QuACK block-scaled SM100).

    The bf16 dispatched rows are quantized here. SwiGLU and the quantization of ``h`` are fused into the gate/up
    GEMM's epilogue; the SwiGLU backward runs in XLA and ``d gu`` is quantized by the Pallas row quantizer. The
    weights are quantized in their stored layout. ``mxfp8_wgrads`` runs the weight gradients block-scaled too
    (operands quantized along the token axis per expert); otherwise they stay bf16.
    """

    routing_weight_gradient: _RoutingWeightGradient
    mxfp8_wgrads: bool

    def forward(self, x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes):
        del physical_group_sizes
        from levanter.grug._moe.quack_mxfp8 import (  # noqa: PLC0415
            swiglu_expert_mlp_mxfp8_fwd,
            swiglu_expert_mlp_mxfp8_wgrad_fwd,
        )

        w13_interleaved = _interleave_gate_up(moe_w13_local, moe_w2_local.shape[1])
        fwd = swiglu_expert_mlp_mxfp8_wgrad_fwd if self.mxfp8_wgrads else swiglu_expert_mlp_mxfp8_fwd
        return fwd(x_dispatch, w13_interleaved, moe_w2_local, _cumulative_group_sizes(active_group_sizes))

    def apply(self, x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes):
        out, residuals = self.forward(
            x_dispatch, moe_w13_local, moe_w2_local, physical_group_sizes, active_group_sizes
        )
        return out, residuals[3]

    def backward(self, residuals, cotangent):
        from levanter.grug._moe.quack_mxfp8 import (  # noqa: PLC0415
            swiglu_expert_mlp_mxfp8_backward,
            swiglu_expert_mlp_mxfp8_backward_input,
        )
        from levanter.grug._moe.sonic_cute import _swiglu_expert_mlp_quack_wgrads  # noqa: PLC0415

        if self.mxfp8_wgrads:
            dx, dw13_interleaved, dw2, output_dot = swiglu_expert_mlp_mxfp8_backward(residuals, cotangent)
        else:
            dx, output_dot, wgrad_args = swiglu_expert_mlp_mxfp8_backward_input(residuals, cotangent)
            dw13_interleaved, dw2 = _swiglu_expert_mlp_quack_wgrads(*wgrad_args)
        return dx, _deinterleave_gate_up(dw13_interleaved), dw2, output_dot


@functools.cache
def _quack_grouped_gemm_available() -> bool:
    if jax.default_backend() != "gpu":
        return False
    device = jax.devices("gpu")[0]
    # Only NVIDIA devices report `compute_capability` as a CUDA major.minor version; ROCm reports
    # a gfx architecture name such as "gfx942".
    if "nvidia" not in device.device_kind.lower():
        return False
    if float(device.compute_capability) < _SM100_COMPUTE_CAPABILITY:
        return False
    try:
        # `sonic_cute` pulls in `quack_moe_cute`, which imports QuACK's varlen entry points at
        # module scope, so this covers a QuACK that is missing or has moved them.
        import levanter.grug._moe.sonic_cute  # noqa: F401,PLC0415
    except ImportError as exc:
        logger.warning(
            "SM100 GPU present but the QuACK grouped-GEMM kernels did not import (%s). "
            "The ragged expert MLP falls back to ragged_dot, which computes the same function "
            "more slowly. Install levanter's `gpu` extra to use them.",
            exc,
        )
        return False
    return True


_RELU2_FN = ActivationFunctionEnum.relu2.to_jax_fn()


def _select_expert_mlp(
    activation_fn: Callable[[jax.Array], jax.Array], dtype: jnp.dtype, *, ungated: bool, mxfp8: ExpertMxfp8
) -> _ExpertMlp:
    """Pick the fastest expert-MLP kernel this process can actually run, and its routing-weight gradient.

    QuACK's kernels fuse SwiGLU for gated SiLU experts and ReLU^2 for ungated ReLU^2 experts. Everything else -- another
    activation, a non-SM100 GPU, a TPU or CPU, or a build without the GPU extra -- runs the
    portable `ragged_dot` path, which computes the same function.

    ``dtype`` is the tokens' dtype, which the expert outputs and their cotangents share. The
    expert-side gradient divides ``<h, dh>`` by ``w``, and ``dh`` comes from the row cotangent
    ``w * dout`` in that dtype. So the gradient is zero at ``w = 0``, and zero or inexact wherever
    ``|w * dout|`` falls below the dtype's smallest normal number: 2^-126 in bfloat16 and float32,
    which only output cotangents near underflow reach, and 2^-14 in float16, which ordinary
    magnitudes reach.

    QuACK's backward already holds ``h`` and ``dh`` and keeps no expert outputs, so with the
    expert-side gradient the routed-expert backward keeps neither the outputs nor their return
    transport. Every bfloat16 or float32 SiLU caller of this backend on an SM100 GPU with QuACK
    installed takes it, and float16 takes the exact gradient. The portable path keeps its outputs
    ``y`` for the row dot, so the expert-side gradient would save it only the returned ``[TK, H]``
    buffer and the return transport. It takes the exact gradient, which holds for every weight and
    dtype.
    ``mxfp8`` other than ``NONE`` selects the MXFP8 variant of the QuACK kernel (block-scaled e4m3 operands in the
    activation-path GEMMs, and with ``ALL`` in the weight gradients too) and raises where there is none.
    """
    gradient = _RoutingWeightGradient.EXACT if dtype == jnp.float16 else _RoutingWeightGradient.EXPERT_SIDE
    use_mxfp8 = mxfp8 != ExpertMxfp8.NONE
    if _quack_grouped_gemm_available():
        mxfp8_kernel = None
        if ungated and activation_fn is _RELU2_FN:
            mxfp8_kernel, bf16_kernel = _CuteRelu2Mxfp8ExpertMlp, _CuteRelu2ExpertMlp
        elif not ungated and activation_fn is jax.nn.silu:
            mxfp8_kernel, bf16_kernel = _CuteSwigluMxfp8ExpertMlp, _CuteExpertMlp
        if mxfp8_kernel is not None and use_mxfp8:
            return mxfp8_kernel(routing_weight_gradient=gradient, mxfp8_wgrads=mxfp8 == ExpertMxfp8.ALL)
        if mxfp8_kernel is not None:
            return bf16_kernel(routing_weight_gradient=gradient)
    if use_mxfp8:
        raise ValueError(
            "MXFP8 experts need QuACK's SM100 kernels and gated SiLU or ungated ReLU^2 experts; "
            f"got activation={activation_fn}, ungated={ungated}"
        )
    return _RaggedDotExpertMlp(activation_fn, routing_weight_gradient=_RoutingWeightGradient.EXACT)


def _unpermute_from_global_expert(
    intermediate: Float[Array, "TK H"],
    sorted_indices: Int[Array, "TK"],
    combine_weights_local: Float[Array, "Tlocal K"],
    accepted: Bool[Array, "Tlocal K"],
    *,
    tokens_per_shard: int,
    topk: int,
) -> Float[Array, "Tlocal H"]:
    """Weight each token's expert outputs by its routing weights and sum them.

    Dropped assignments, whose ``accepted`` is false, must have weight zero. Their rows may hold
    unspecified values: the sum never reads them, but the weight gradient may, so a caller zeroes
    their weights with ``jnp.where``, whose transpose discards those gradients. An accepted row's
    weight gets its gradient ``<dout, y>`` even at weight zero.
    """
    positions = jnp.argsort(sorted_indices)
    if sonic_gather_sum_available():
        # One kernel for the gather and the sum, materializing neither the unpermuted
        # ``[TK, H]`` buffer nor the ``[T, K, H]`` view -- at top-8 that view is eight times
        # the output. It accumulates in fp32 like the einsum below and keeps the routing
        # weight in fp32 through the multiply, where the einsum has to cast it down to avoid
        # promoting the larger operand, so the two agree to a single rounding.
        return sonic_gather_sum(intermediate, positions.reshape(tokens_per_shard, topk), combine_weights_local)
    unsorted = _sort_activations(intermediate, positions)
    reshaped = jnp.where(accepted[..., None], unsorted.reshape(tokens_per_shard, topk, -1), 0)
    return jnp.einsum(
        "tkd,tk->td", reshaped, combine_weights_local.astype(reshaped.dtype), preferred_element_type=jnp.float32
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def _gather_dispatch_rows(
    x_local: Float[Array, "Tlocal H"],
    sorted_indices: Int[Array, "TK"],
    accepted: Float[Array, "Tlocal K"],
    topk: int,
) -> Float[Array, "TK H"]:
    """Build the expert-sorted dispatch buffer, ``jnp.repeat(x_local, topk, axis=0)[sorted_indices]``.

    ``accepted`` is 1 for an assignment that reaches its expert and 0 otherwise. The transport
    reads only the accepted slots, so on GPU a kernel reads each token's row once and writes it to
    its accepted slots alone, leaving the others unspecified; elsewhere one gather fills every
    slot. The backward pass is the transpose: each token sums the cotangent rows of its accepted
    sorted slots, and the transport never writes the other slots' cotangent rows.
    """
    if sonic_gather_sum_available():
        tokens_per_shard = sorted_indices.shape[0] // topk
        positions = jnp.argsort(sorted_indices).reshape(tokens_per_shard, topk)
        return sonic_scatter_rows(x_local, positions, accepted != 0, rows=sorted_indices.shape[0])
    return x_local[sorted_indices // topk]


def _gather_dispatch_rows_fwd(
    x_local: Float[Array, "Tlocal H"],
    sorted_indices: Int[Array, "TK"],
    accepted: Float[Array, "Tlocal K"],
    topk: int,
) -> tuple[Float[Array, "TK H"], tuple[Int[Array, "TK"], Float[Array, "Tlocal K"]]]:
    return _gather_dispatch_rows(x_local, sorted_indices, accepted, topk), (sorted_indices, accepted)


def _gather_dispatch_rows_bwd(
    topk: int,
    residuals: tuple[Int[Array, "TK"], Float[Array, "Tlocal K"]],
    cotangent: Float[Array, "TK H"],
) -> tuple[Float[Array, "Tlocal H"], None, None]:
    sorted_indices, accepted = residuals
    tokens_per_shard = sorted_indices.shape[0] // topk
    positions = jnp.argsort(sorted_indices).reshape(tokens_per_shard, topk)
    if sonic_gather_sum_available():
        grad_x = sonic_gather_sum(cotangent, positions, accepted)
    else:
        grad_x = jnp.sum(jnp.where(accepted[..., None] != 0, cotangent[positions], 0), axis=1, dtype=jnp.float32)
    return grad_x.astype(cotangent.dtype), None, None


_gather_dispatch_rows.defvjp(_gather_dispatch_rows_fwd, _gather_dispatch_rows_bwd)


class _TransportBufferSite(IntEnum):
    DISPATCH_OUTPUT = auto()
    RETURN_OUTPUT = auto()
    DISPATCH_COTANGENT = auto()
    RETURN_COTANGENT = auto()
    OUTPUT_DOT_COTANGENT = auto()
    OVERFLOW_DISPATCH_OUTPUT = auto()
    OVERFLOW_RETURN_OUTPUT = auto()
    OVERFLOW_RETURN_COTANGENT = auto()
    OVERFLOW_DISPATCH_COTANGENT = auto()
    OVERFLOW_OUTPUT_DOT_COTANGENT = auto()


def _transport_buffer(
    rows: int, hidden_dim: int, dtype, tie: Int[Array, "N"], site: _TransportBufferSite
) -> Float[Array, "rows H"]:
    """Return an output buffer for an in-place ``ragged_all_to_all``, with unspecified contents.

    Every consumer of a transport output reads only the rows the collective writes, so the buffer
    needs no fill. On GPU it comes from a kernel that writes nothing; elsewhere it is zero-filled.

    A buffer with no inputs, such as ``jnp.zeros`` or ``jax.lax.empty``, is loop invariant. JAX or
    XLA hoists it out of the layer loop and merges equal-shaped ones, and CopyInsertion then copies
    it into every output slot on every layer. ``min(tie[0], -site) + site`` is zero for
    every non-negative ``tie`` but depends on a loop-carried value, so the buffer built from it
    stays in the loop. ``site`` makes each call's expression distinct, so CSE cannot merge two
    buffers into one.

    ``tie`` must contain non-negative integers. ``site`` must identify the call site.
    """
    marker = jnp.minimum(tie[0], -site) + site
    if sonic_gather_sum_available():
        return unwritten_buffer((rows, hidden_dim), dtype, marker)
    return jax.lax.broadcast(marker.astype(dtype), (rows, hidden_dim))


def _accepted_assignments(
    flat_selected: Int[Array, "TK"],
    sorted_indices: Int[Array, "TK"],
    group_sizes: Int[Array, "E"],
    accepted_group_sizes: Int[Array, "E"],
) -> Bool[Array, "TK"]:
    """Mark, in assignment order, the assignments that reach their expert.

    Receivers accept a prefix of each expert's group in the expert-sorted buffer, so an
    assignment is accepted when its rank within its group is below the group's accepted size.
    Invalid assignments carry the out-of-range expert id ``E`` and are never accepted.
    """
    num_experts = group_sizes.shape[0]
    sorted_experts = flat_selected[sorted_indices]
    expert = jnp.minimum(sorted_experts, num_experts - 1)
    group_starts = jnp.cumsum(group_sizes) - group_sizes
    rank = jnp.arange(sorted_indices.shape[0], dtype=jnp.int32) - group_starts[expert]
    accepted_sorted = (sorted_experts < num_experts) & (rank < accepted_group_sizes[expert])
    return (
        jnp.zeros_like(accepted_sorted)
        .at[sorted_indices]
        .set(accepted_sorted, unique_indices=True, mode="promise_in_bounds")
    )


class _OverflowSchedule(NamedTuple):
    """Transport prefixes after shadow routing and the agreed number of extra rounds."""

    transport_group_sizes: Int[Array, "S E"]  # excludes the shadowed tails
    first_pass_sent: Int[Array, "S E"]
    rounds: Int[Array, ""]


class _ExpertRouting(NamedTuple):
    """This shard's routing, all integer or boolean, shared by the forward and the backward."""

    sorted_indices: Int[Array, "TK"]
    accepted: Bool[Array, "Tlocal K"]  # carried by the capacity blocks; overflow rounds carry the rest
    group_sizes: Int[Array, "E"]
    all_group_sizes: Int[Array, "S E"]
    chunk_clipped_group_sizes: tuple[Int[Array, "S E"], ...]
    shard_id: Int[Array, ""]
    overflow: _OverflowSchedule | None


@dataclasses.dataclass(frozen=True)
class _ExpertLayout:
    """Static shapes of the chunked expert pipeline on one shard."""

    tokens_per_shard: int
    topk: int
    local_experts: int
    chunk_experts: int
    chunk_capacity: int
    overflow_capacity: int
    expert_mlp: _ExpertMlp

    @property
    def chunks(self) -> int:
        return self.local_experts // self.chunk_experts


class _TransportPlan(NamedTuple):
    """One transport step's transfers and group sizes.

    ``_expert_granular_a2a_params`` builds the dispatch and return parameters as mirror
    transfers: each is the other's transpose (JAX's ragged_all_to_all transpose rule derives the
    same offsets with two offset all-to-alls), so the backward sends cotangents back along the
    mirror transfer's parameters.
    """

    dispatch_params: ExpertA2aParams
    return_params: ExpertA2aParams
    physical_group_sizes: Int[Array, "Estep"]
    active_group_sizes: Int[Array, "Estep"]


class _ChunkResiduals(NamedTuple):
    plan: _TransportPlan
    expert_mlp: tuple[jax.Array, ...]


def _transport_plan(
    all_group_sizes: Int[Array, "S E"],
    clipped_group_sizes: Int[Array, "S E"],
    shard_id: Int[Array, ""],
    *,
    local_experts: int,
    receiver_capacity: int,
    experts: slice,
) -> _TransportPlan:
    """Build mirror transfers and expert group sizes for one receiver buffer."""
    ep_size = all_group_sizes.shape[0]
    dispatch_params, return_params = _expert_granular_a2a_params(
        all_group_sizes,
        clipped_group_sizes,
        shard_id,
        local_expert_size=local_experts,
    )
    active_group_sizes = jnp.sum(
        clipped_group_sizes.reshape(ep_size, ep_size, local_experts)[:, shard_id, :],
        axis=0,
    )[experts]
    total_valid = jnp.sum(active_group_sizes, dtype=jnp.int32)
    physical_group_sizes = active_group_sizes.at[-1].add(receiver_capacity - total_valid)
    return _TransportPlan(dispatch_params, return_params, physical_group_sizes, active_group_sizes)


def _chunk_plans(routing: _ExpertRouting, layout: _ExpertLayout) -> tuple[_TransportPlan, ...]:
    plans = []
    for chunk_index, clipped_group_sizes in enumerate(routing.chunk_clipped_group_sizes):
        with jax.named_scope(f"moe_chunk_{chunk_index}"):
            experts = slice(chunk_index * layout.chunk_experts, (chunk_index + 1) * layout.chunk_experts)
            plans.append(
                _transport_plan(
                    routing.all_group_sizes,
                    clipped_group_sizes,
                    routing.shard_id,
                    local_experts=layout.local_experts,
                    receiver_capacity=layout.chunk_capacity,
                    experts=experts,
                )
            )
    return tuple(plans)


def _dispatch_rows(
    source: Float[Array, "TK H"],
    plan: _TransportPlan,
    *,
    capacity: int,
    site: _TransportBufferSite,
) -> Float[Array, "C H"]:
    """Pack sorted rows into a fresh expert-major receiver buffer."""
    dispatch_init = _transport_buffer(  # [C, H]
        capacity,
        source.shape[1],
        source.dtype,
        plan.dispatch_params.send_sizes,
        site=site,
    )
    return jax.lax.ragged_all_to_all(source, dispatch_init, *plan.dispatch_params, axis_name="expert")


def _return_rows(
    source: Float[Array, "C D"], plan: _TransportPlan, *, site: _TransportBufferSite
) -> Float[Array, "C D"]:
    """Send a receiver buffer's rows back to their slots in a fresh sender buffer of the same shape."""
    return_init = _transport_buffer(
        source.shape[0], source.shape[1], source.dtype, plan.return_params.send_sizes, site=site
    )
    return jax.lax.ragged_all_to_all(source, return_init, *plan.return_params, axis_name="expert")


def _overflow_round_sizes(remaining: Int[Array, "S E"], *, local_experts: int, capacity: int) -> Int[Array, "S E"]:
    """Rows each sender moves to each expert in one round, at most ``capacity`` per sender and per receiver.

    A round with rows remaining moves at least one: some sender offers its first remaining group,
    and that group's receiver takes the first group it is offered.
    """
    offered = _prefix_cap_counts(remaining, capacity=capacity)
    return _clip_receiver_group_sizes(offered, local_expert_size=local_experts, receiver_capacity=capacity)


def _overflow_schedule(
    transport_group_sizes: Int[Array, "S E"],
    chunk_clipped_group_sizes: tuple[Int[Array, "S E"], ...],
    *,
    local_experts: int,
    capacity: int,
    token_sharding_axes: tuple[str, ...],
) -> _OverflowSchedule:
    first_pass_sent = sum(chunk_clipped_group_sizes)

    def count_round(carry):
        sent, rounds = carry
        sizes = _overflow_round_sizes(transport_group_sizes - sent, local_experts=local_experts, capacity=capacity)
        return sent + sizes, rounds + 1

    _, rounds = jax.lax.while_loop(
        lambda carry: jnp.any(carry[0] < transport_group_sizes), count_round, (first_pass_sent, jnp.int32(0))
    )
    # Every EP group must issue the same number of collectives, even if one group has no overflow.
    return _OverflowSchedule(transport_group_sizes, first_pass_sent, jax.lax.pmax(rounds, token_sharding_axes))


class _OverflowRound(NamedTuple):
    """One overflow round's transfers and the assignments this shard sends in it.

    Slot ``j`` of the round's send buffer holds assignment ``assignments[j]``, a flat ``token * K + slot``
    index, expert-major. An inactive slot ``j`` holds ``Tlocal * K + j``. ``positions`` is the inverse
    map, with ``C`` for assignments the round does not carry.
    """

    plan: _TransportPlan
    assignments: Int[Array, "C"]
    positions: Int[Array, "Tlocal K"]
    sent: Int[Array, "S E"]  # every pass's rows through this round


def _overflow_round(
    sent: Int[Array, "S E"],
    routing: _ExpertRouting,
    layout: _ExpertLayout,
) -> _OverflowRound:
    """Plan one round between compact buffers: each sender packs only the rows it sends this round."""
    assert routing.overflow is not None
    capacity = layout.overflow_capacity
    sizes = _overflow_round_sizes(
        routing.overflow.transport_group_sizes - sent, local_experts=layout.local_experts, capacity=capacity
    )
    # With the round's sizes as the senders' whole groups, the mirror transfers read and write
    # compact send buffers.
    plan = _transport_plan(
        sizes,
        sizes,
        routing.shard_id,
        local_experts=layout.local_experts,
        receiver_capacity=capacity,
        experts=slice(None),
    )
    assignments_per_shard = routing.sorted_indices.shape[0]
    sending = sizes[routing.shard_id]  # [E]
    buffer_ends = jnp.cumsum(sending)  # [E]
    slot = jnp.arange(capacity, dtype=jnp.int32)  # [C]
    expert_of_slot = jnp.minimum(jnp.searchsorted(buffer_ends, slot, side="right"), sending.shape[0] - 1)  # [C]
    # An expert's rows continue its group in the sorted buffer after the rows earlier passes carried.
    next_rows = jnp.cumsum(routing.group_sizes) - routing.group_sizes + sent[routing.shard_id]  # [E]
    sorted_rows = next_rows[expert_of_slot] + slot - (buffer_ends - sending)[expert_of_slot]
    active = slot < buffer_ends[-1]
    assignments = jnp.where(
        active, routing.sorted_indices[jnp.where(active, sorted_rows, 0)], assignments_per_shard + slot
    )
    positions = (
        jnp.full((assignments_per_shard,), capacity, jnp.int32)
        .at[assignments]
        .set(slot, mode="drop", unique_indices=True)
    )
    return _OverflowRound(plan, assignments, positions.reshape(-1, layout.topk), sent + sizes)


def _overflow_forward(
    x_local: Float[Array, "Tlocal H"],
    weights: Float[Array, "Tlocal K"],
    w13: Float[Array, "Elocal H I2"],
    w2: Float[Array, "Elocal I H"],
    routing: _ExpertRouting,
    layout: _ExpertLayout,
) -> Float[Array, "Tlocal H"]:
    """Each token's weighted sum of the expert outputs the overflow rounds carry for it.

    A round gathers its rows from ``x_local`` into a ``[C, H]`` buffer and combines the returned
    rows the same way, so its transport buffers do not grow with the assignment count.
    """
    schedule = routing.overflow
    assert schedule is not None
    capacity = layout.overflow_capacity

    def body(carry):
        rounds_left, sent, out = carry
        rows = _overflow_round(sent, routing, layout)
        plan = rows.plan
        tokens = jnp.minimum(rows.assignments // layout.topk, layout.tokens_per_shard - 1)
        x_dispatch = _dispatch_rows(
            jnp.take(x_local, tokens, axis=0),
            plan,
            capacity=capacity,
            site=_TransportBufferSite.OVERFLOW_DISPATCH_OUTPUT,
        )
        out_dispatch, _ = layout.expert_mlp.apply(
            x_dispatch, w13, w2, plan.physical_group_sizes, plan.active_group_sizes
        )
        out_rows = _return_rows(out_dispatch, plan, site=_TransportBufferSite.OVERFLOW_RETURN_OUTPUT)
        return rounds_left - 1, rows.sent, out + _shadow_combine(out_rows, rows.positions, weights).astype(out.dtype)

    with jax.named_scope("moe_overflow"):
        _, _, out = jax.lax.while_loop(
            lambda carry: carry[0] > 0, body, (schedule.rounds, schedule.first_pass_sent, jnp.zeros_like(x_local))
        )
    return out


def _overflow_backward(
    x_local: Float[Array, "Tlocal H"],
    weights: Float[Array, "Tlocal K"],
    w13: Float[Array, "Elocal H I2"],
    w2: Float[Array, "Elocal I H"],
    routing: _ExpertRouting,
    layout: _ExpertLayout,
    out_cotangent: Float[Array, "Tlocal H"],
) -> tuple[
    Float[Array, "Tlocal H"], Float[Array, "Tlocal K"], Float[Array, "Elocal H I2"], Float[Array, "Elocal I H"]
]:
    """Replay each round and sum the cotangents of ``x_local``, the weights and the expert weights."""
    schedule = routing.overflow
    assert schedule is not None
    capacity = layout.overflow_capacity
    assignments_per_shard = routing.sorted_indices.shape[0]
    expert_side = layout.expert_mlp.routing_weight_gradient == _RoutingWeightGradient.EXPERT_SIDE
    weights_f32 = weights.astype(jnp.float32).reshape(-1)

    def body(carry):
        rounds_left, sent, x_cotangent, weights_cotangent, dw13, dw2 = carry
        rows = _overflow_round(sent, routing, layout)
        plan = rows.plan
        active = rows.assignments < assignments_per_shard
        assignment = jnp.where(active, rows.assignments, 0)
        row_tokens = assignment // layout.topk
        row_weights = jnp.where(active, weights_f32[assignment], 0)  # [C]
        x_dispatch = _dispatch_rows(
            jnp.take(x_local, row_tokens, axis=0),
            plan,
            capacity=capacity,
            site=_TransportBufferSite.OVERFLOW_DISPATCH_OUTPUT,
        )
        out_dispatch, mlp_residuals = layout.expert_mlp.forward(
            x_dispatch, w13, w2, plan.physical_group_sizes, plan.active_group_sizes
        )
        row_out_cotangent = out_cotangent[row_tokens].astype(jnp.float32)  # [C, H]
        # Both receiver buffers are live together and require distinct allocation sites.
        out_dispatch_cotangent = _dispatch_rows(
            (row_out_cotangent * row_weights[:, None]).astype(out_cotangent.dtype),
            plan,
            capacity=capacity,
            site=_TransportBufferSite.OVERFLOW_RETURN_COTANGENT,
        )
        x_dispatch_cotangent, round_dw13, round_dw2, row_output_dot = layout.expert_mlp.backward(
            mlp_residuals, out_dispatch_cotangent
        )
        x_rows_cotangent = _return_rows(
            x_dispatch_cotangent, plan, site=_TransportBufferSite.OVERFLOW_DISPATCH_COTANGENT
        )
        carried = (rows.positions < capacity).astype(jnp.float32)
        x_cotangent = x_cotangent + _shadow_combine(x_rows_cotangent, rows.positions, carried).astype(
            x_cotangent.dtype
        )
        if expert_side:
            # <dout, y> = <dy, y> / w, as in the capacity blocks.
            output_dot = _return_rows(
                row_output_dot[:, None], plan, site=_TransportBufferSite.OVERFLOW_OUTPUT_DOT_COTANGENT
            )[:, 0]
            divisible = active & (row_weights != 0)
            row_weight_cotangent = jnp.where(divisible, output_dot / jnp.where(divisible, row_weights, 1), 0)
        else:
            out_rows = _return_rows(out_dispatch, plan, site=_TransportBufferSite.OVERFLOW_RETURN_OUTPUT)
            row_weight_cotangent = jnp.where(
                active, jnp.sum(row_out_cotangent * out_rows.astype(jnp.float32), axis=-1), 0
            )
        weights_cotangent = weights_cotangent.at[rows.assignments].set(
            row_weight_cotangent, mode="drop", unique_indices=True
        )
        return (
            rounds_left - 1,
            rows.sent,
            x_cotangent,
            weights_cotangent,
            dw13 + round_dw13.astype(dw13.dtype),
            dw2 + round_dw2.astype(dw2.dtype),
        )

    with jax.named_scope("moe_overflow"):
        _, _, x_cotangent, weights_cotangent, dw13, dw2 = jax.lax.while_loop(
            lambda carry: carry[0] > 0,
            body,
            (
                schedule.rounds,
                schedule.first_pass_sent,
                jnp.zeros(x_local.shape, out_cotangent.dtype),
                jnp.zeros((assignments_per_shard,), jnp.float32),
                jnp.zeros_like(w13),
                jnp.zeros_like(w2),
            ),
        )
    return x_cotangent, weights_cotangent.reshape(weights.shape).astype(weights.dtype), dw13, dw2


# One chunk's expert MLP: its output, its residuals, and the value the next chunk's dispatch waits on.
_ChunkMlpCall = Callable[..., tuple[jax.Array, tuple[jax.Array, ...], object]]


def _forward_with_residuals(expert_mlp: _ExpertMlp) -> _ChunkMlpCall:
    def call(*args):
        out, residuals = expert_mlp.forward(*args)
        return out, residuals, residuals

    return call


def _forward_without_residuals(expert_mlp: _ExpertMlp) -> _ChunkMlpCall:
    def call(*args):
        out, ready = expert_mlp.apply(*args)
        return out, (), ready

    return call


def _routed_experts_forward(
    sorted_x: Float[Array, "TK H"],
    weights: Float[Array, "Tlocal K"],
    moe_w13_local: Float[Array, "Elocal H I2"],
    moe_w2_local: Float[Array, "Elocal I H"],
    routing: _ExpertRouting,
    x_local: Float[Array, "Tlocal H"],
    overflow_weights: Float[Array, "Tlocal K"] | None,
    layout: _ExpertLayout,
    chunk_mlp: _ChunkMlpCall,
) -> tuple[Float[Array, "Tlocal H"], tuple[_ChunkResiduals, ...], Float[Array, "TK H"]]:
    assignments, hidden_dim = sorted_x.shape
    plans = _chunk_plans(routing, layout)
    # Rows no chunk writes are the dropped assignments, which the combine skips.
    returned = _transport_buffer(
        assignments, hidden_dim, sorted_x.dtype, routing.group_sizes, site=_TransportBufferSite.RETURN_OUTPUT
    )  # [TK, H]
    chunk_residuals = []
    previous_ready = None
    for chunk_index, plan in enumerate(plans):
        with jax.named_scope(f"moe_chunk_{chunk_index}"):
            source = sorted_x
            if previous_ready is not None:
                # Serialize the chunks. Without this barrier, the scheduler can start the dispatch
                # of every chunk at the same time, and the chunk buffers are all live at once,
                # which is the memory the chunks exist to save. The barrier waits for the previous
                # chunk's backward inputs rather than its return transport: with the expert-side
                # gradient the backward does not need the return, so a recompute for the backward
                # drops it and must not be held to it. (Dispatching chunk c+1 during chunk c's MLP
                # measured 3 ms per layer slower in a rematted four-GPU layer scan.)
                source, _ = jax.lax.optimization_barrier((sorted_x, previous_ready))
            x_dispatch = _dispatch_rows(
                source, plan, capacity=layout.chunk_capacity, site=_TransportBufferSite.DISPATCH_OUTPUT
            )  # [C, H]
            experts = slice(chunk_index * layout.chunk_experts, (chunk_index + 1) * layout.chunk_experts)
            out_dispatch, expert_mlp_residuals, previous_ready = chunk_mlp(  # [C, H]
                x_dispatch,
                moe_w13_local[experts],
                moe_w2_local[experts],
                plan.physical_group_sizes,
                plan.active_group_sizes,
            )
            # The mirror of dispatch: valid prefixes land back at unclipped sorted positions.
            # Chaining every chunk through one output buffer composes the disjoint writes, with
            # no expansion step.
            returned = jax.lax.ragged_all_to_all(out_dispatch, returned, *plan.return_params, axis_name="expert")
            chunk_residuals.append(_ChunkResiduals(plan, expert_mlp_residuals))

    with jax.named_scope("combine"):
        out = _unpermute_from_global_expert(
            returned,
            routing.sorted_indices,
            weights,
            routing.accepted,
            tokens_per_shard=layout.tokens_per_shard,
            topk=layout.topk,
        ).astype(sorted_x.dtype)
    if overflow_weights is not None:
        # Start the rounds after the last capacity block's MLP, as each block starts after the previous one.
        x_local, _ = jax.lax.optimization_barrier((x_local, previous_ready))
        out = out + _overflow_forward(x_local, overflow_weights, moe_w13_local, moe_w2_local, routing, layout)
    return out, tuple(chunk_residuals), returned


@functools.partial(jax.custom_vjp, nondiff_argnums=(7,))
def _routed_experts(
    sorted_x: Float[Array, "TK H"],
    weights: Float[Array, "Tlocal K"],
    moe_w13_local: Float[Array, "Elocal H I2"],
    moe_w2_local: Float[Array, "Elocal I H"],
    routing: _ExpertRouting,
    x_local: Float[Array, "Tlocal H"],
    overflow_weights: Float[Array, "Tlocal K"] | None,
    layout: _ExpertLayout,
) -> Float[Array, "Tlocal H"]:
    """Dispatch the sorted rows to their experts, run the expert MLP, return and combine.

    ``weights`` must be zero for every assignment that ``routing.accepted`` marks as dropped.
    With overflow rounds, ``overflow_weights`` holds the weights of the assignments the rounds
    carry and is zero elsewhere, and the rounds read their rows from ``x_local``.

    ``layout.expert_mlp.routing_weight_gradient`` selects the routing-weight gradient. EXACT keeps
    the returned expert outputs ``y`` for the backward and differentiates the combine. With
    EXPERT_SIDE, each output row is ``y = h @ W2`` and its cotangent there is ``dy = w * dout``, so
    ``<dout, y> = <h, dh> / w`` with ``dh = dy @ W2^T``, which the expert MLP backward computes
    anyway. That backward reads neither the return transport nor the combined output. With the QuACK
    expert MLP it does not read ``y`` either, and when the combined output is saved for the backward,
    a recompute for the backward runs only the dispatch and the gate/up projection. The gradient is
    only as precise as ``dy`` in the cotangent dtype; `_select_expert_mlp` says where that falls short.

    A forward pass whose residuals are recomputed for the backward rather than kept runs this
    primal instead of the fwd rule (``optimize_remat``), so it skips the residuals' stores, such
    as the gate/up pre-activations.
    """
    out, _residuals, _returned = _routed_experts_forward(
        sorted_x,
        weights,
        moe_w13_local,
        moe_w2_local,
        routing,
        x_local,
        overflow_weights,
        layout,
        _forward_without_residuals(layout.expert_mlp),
    )
    return out


def _routed_experts_fwd(sorted_x, weights, moe_w13_local, moe_w2_local, routing, x_local, overflow_weights, layout):
    out, chunk_residuals, returned = _routed_experts_forward(
        sorted_x,
        weights,
        moe_w13_local,
        moe_w2_local,
        routing,
        x_local,
        overflow_weights,
        layout,
        _forward_with_residuals(layout.expert_mlp),
    )
    if layout.expert_mlp.routing_weight_gradient == _RoutingWeightGradient.EXPERT_SIDE:
        returned = None
    replay_inputs = None if overflow_weights is None else (x_local, overflow_weights, moe_w13_local, moe_w2_local)
    return out, (weights, routing, chunk_residuals, returned, replay_inputs)


def _routed_experts_bwd(layout, residuals, out_cotangent):
    weights, routing, chunk_residuals, returned, replay_inputs = residuals
    expert_side = layout.expert_mlp.routing_weight_gradient == _RoutingWeightGradient.EXPERT_SIDE
    assignments = routing.sorted_indices.shape[0]
    hidden_dim = out_cotangent.shape[1]
    weights_f32 = weights.astype(jnp.float32)
    positions = jnp.argsort(routing.sorted_indices)
    with jax.named_scope("combine"):
        # The combine's transpose: every accepted row's cotangent is its token's output cotangent
        # times its routing weight, rounded once, as the fused gather-sum's backward rounds it.
        # The transport reads only the accepted rows.
        if sonic_gather_sum_available():
            returned_cotangent = sonic_scatter_rows(  # [TK, H]
                out_cotangent,
                positions.reshape(weights.shape),
                routing.accepted,
                rows=assignments,
                weights=weights_f32,
            )
        else:
            sorted_weights = weights_f32.reshape(-1)[routing.sorted_indices]
            token_cotangent = out_cotangent[routing.sorted_indices // layout.topk].astype(jnp.float32)
            returned_cotangent = (token_cotangent * sorted_weights[:, None]).astype(out_cotangent.dtype)

    dispatch_cotangent = _transport_buffer(
        assignments,
        hidden_dim,
        out_cotangent.dtype,
        routing.group_sizes,
        site=_TransportBufferSite.DISPATCH_COTANGENT,
    )  # [TK, H]
    output_dot = None
    if expert_side:
        output_dot = _transport_buffer(
            assignments, 1, jnp.float32, routing.group_sizes, site=_TransportBufferSite.OUTPUT_DOT_COTANGENT
        )  # [TK, 1]
    x_local_cotangent = None
    overflow_weights_cotangent = None
    if replay_inputs is not None:
        x_local, overflow_weights, w13, w2 = replay_inputs
        overflow_cotangents = _overflow_backward(x_local, overflow_weights, w13, w2, routing, layout, out_cotangent)
        # Replay before computing the first-pass weight gradients to keep their
        # buffers out of the replay. Sum overflow separately and add each first-pass gradient once.
        returned_cotangent, overflow_cotangents = jax.lax.optimization_barrier(
            (returned_cotangent, overflow_cotangents)
        )
        x_local_cotangent, overflow_weights_cotangent, overflow_dw13, overflow_dw2 = overflow_cotangents

    moe_w13_cotangents = []
    moe_w2_cotangents = []
    for chunk_index in reversed(range(layout.chunks)):
        plan, expert_mlp_residuals = chunk_residuals[chunk_index]
        with jax.named_scope(f"moe_chunk_{chunk_index}"):
            # Each transport's cotangent travels back along its mirror transfer.
            out_dispatch_cotangent = _dispatch_rows(
                returned_cotangent, plan, capacity=layout.chunk_capacity, site=_TransportBufferSite.RETURN_COTANGENT
            )
            x_dispatch_cotangent, w13_cotangent, w2_cotangent, row_output_dot = layout.expert_mlp.backward(
                expert_mlp_residuals, out_dispatch_cotangent
            )
            # Chunks read disjoint rows of the sorted buffer, so each writes its rows of one
            # shared cotangent buffer, and the rows no chunk writes are the dropped assignments.
            dispatch_cotangent = jax.lax.ragged_all_to_all(
                x_dispatch_cotangent, dispatch_cotangent, *plan.return_params, axis_name="expert"
            )
            if expert_side:
                # Each row's <y, dy> travels back to its assignment's sorted position like y did.
                output_dot = jax.lax.ragged_all_to_all(
                    row_output_dot[:, None], output_dot, *plan.return_params, axis_name="expert"
                )
            moe_w13_cotangents.append(w13_cotangent)
            moe_w2_cotangents.append(w2_cotangent)

    with jax.named_scope("combine"):
        if output_dot is not None:
            assignment_output_dot = output_dot[:, 0][positions].reshape(weights.shape)
            # d/dw of w * <dout, y> is <dout, y> = <dy, y> / w. Dropped and padding assignments
            # carry no weight and get a zero gradient without the division.
            divisible = routing.accepted & (weights_f32 != 0)
            weights_cotangent = jnp.where(divisible, assignment_output_dot / jnp.where(divisible, weights_f32, 1), 0)
        else:
            combined, combine_vjp = jax.vjp(
                lambda w: _unpermute_from_global_expert(
                    returned,
                    routing.sorted_indices,
                    w,
                    routing.accepted,
                    tokens_per_shard=layout.tokens_per_shard,
                    topk=layout.topk,
                ),
                weights_f32,
            )
            (weights_cotangent,) = combine_vjp(out_cotangent.astype(combined.dtype))
            # Dropped rows were never written, and their gradient may have read anything.
            weights_cotangent = jnp.where(routing.accepted, weights_cotangent, 0)
        weights_cotangent = weights_cotangent.astype(weights.dtype)

    dw13 = jnp.concatenate(moe_w13_cotangents[::-1], axis=0)
    dw2 = jnp.concatenate(moe_w2_cotangents[::-1], axis=0)
    if replay_inputs is not None:
        dw13 = dw13 + overflow_dw13.astype(dw13.dtype)
        dw2 = dw2 + overflow_dw2.astype(dw2.dtype)
    return (
        dispatch_cotangent,
        weights_cotangent,
        dw13,
        dw2,
        None,
        x_local_cotangent,
        overflow_weights_cotangent,
    )


_routed_experts.defvjp(_routed_experts_fwd, _routed_experts_bwd, optimize_remat=True)


class _ShadowRouting(NamedTuple):
    """The shadowed experts of this shard's EP group and the assignments this shard computes for them.

    Slot ``j`` of the shadow buffer holds assignment ``assignments[j]``, a flat ``token * K + slot`` index,
    expert-major in ``experts`` order (most loaded first). An inactive slot ``j`` holds ``Tlocal * K + j``, out
    of range and distinct from every other slot. ``positions`` is the inverse map, ``[Tlocal, K]``, with ``B``
    for assignments the shadow path does not compute.
    """

    experts: Int[Array, "R"]
    group_sizes: Int[Array, "R"]
    assignments: Int[Array, "B"]
    positions: Int[Array, "Tlocal K"]


def _shadow_routing(
    all_group_sizes: Int[Array, "S E"],
    sorted_indices: Int[Array, "TK"],
    shard_id: Int[Array, ""],
    *,
    count: int,
    rows: int,
    topk: int,
) -> tuple[_ShadowRouting, Int[Array, "S E"]]:
    """Pick the EP group's ``count`` most-loaded experts and the assignments each shard computes for them.

    Every shard derives the same choice from the same all-gathered counts. Each shard takes up to
    ``rows`` of its own shadowed assignments, expert by expert from the most loaded, from the end of
    each expert's group in its sorted buffer; the transport carries the rest of the group from its
    start. Returns this shard's shadow routing and every shard's shadowed counts, ``[S, E]``.
    """
    num_shards, num_experts = all_group_sizes.shape
    assignments_per_shard = sorted_indices.shape[0]
    # Most loaded first: when a shard's shadowed rows exceed its buffer, the lightest shadowed experts
    # spill back to the transport rather than the most-loaded ones.
    _, experts = jax.lax.top_k(jnp.sum(all_group_sizes, axis=0), count)  # [R]
    shadowed_by_rank = _prefix_cap_counts(all_group_sizes[:, experts], capacity=rows)  # [S, R]
    shadowed_by_expert = jnp.zeros((num_shards, num_experts), jnp.int32).at[:, experts].set(shadowed_by_rank)  # [S, E]

    group_sizes = all_group_sizes[shard_id]  # [E]
    shadowed = shadowed_by_rank[shard_id]  # [R]
    group_ends = jnp.cumsum(group_sizes)[experts]  # [R]
    buffer_ends = jnp.cumsum(shadowed)  # [R]
    slot = jnp.arange(rows, dtype=jnp.int32)  # [B]
    expert_of_slot = jnp.minimum(jnp.searchsorted(buffer_ends, slot, side="right"), count - 1)  # [B]
    # Slot j of expert i's segment reads the sorted row `group_end - shadowed + (j - segment start)`,
    # which is `group_end - (buffer_end - j)`.
    sorted_rows = group_ends[expert_of_slot] - (buffer_ends[expert_of_slot] - slot)
    active = slot < buffer_ends[-1]
    assignments = jnp.where(active, sorted_indices[jnp.where(active, sorted_rows, 0)], assignments_per_shard + slot)
    positions = (
        jnp.full((assignments_per_shard,), rows, jnp.int32).at[assignments].set(slot, mode="drop", unique_indices=True)
    )
    routing = _ShadowRouting(
        experts=experts,
        group_sizes=shadowed,
        assignments=assignments,
        positions=positions.reshape(-1, topk),
    )
    return routing, shadowed_by_expert


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _shadow_weights(
    local_experts: int,
    moe_w13_local: Float[Array, "Elocal H I2"],
    moe_w2_local: Float[Array, "Elocal I H"],
    experts: Int[Array, "R"],
    shard_id: Int[Array, ""],
) -> tuple[Float[Array, "R H I2"], Float[Array, "R I H"]]:
    """Broadcast the shadowed experts' weights from their owners to every shard of the EP group.

    The forward ``psum`` is exact, since only the owner contributes. The backward sums every shard's
    gradient in float32 and rounds it once onto the owner's slot. It expects each shard's own cotangent,
    as ``shard_map(check_vma=False)`` delivers; with replication checking the cotangent arrives summed,
    so the forward rejects that mode.
    """
    weights, _ = _shadow_weights_fwd(local_experts, moe_w13_local, moe_w2_local, experts, shard_id)
    return weights


def _shadow_weights_fwd(local_experts, moe_w13_local, moe_w2_local, experts, shard_id):
    if "expert" in jax.typeof(moe_w13_local).manual_axis_type.varying:
        raise ValueError("shadow experts need shard_map(check_vma=False); the backward would sum gradients twice")
    owned = (experts // local_experts == shard_id)[:, None, None]
    local = experts % local_experts
    w13 = jax.lax.psum(jnp.where(owned, moe_w13_local[local], 0), "expert")
    w2 = jax.lax.psum(jnp.where(owned, moe_w2_local[local], 0), "expert")
    # Save only the indices: the backward needs the bank's shape, not its values.
    return (w13, w2), (owned, local)


def _shadow_weights_bwd(local_experts, residuals, cotangents):
    owned, local = residuals

    def to_owner(cotangent):
        total = jax.lax.psum(cotangent.astype(jnp.float32), "expert")
        # The shadowed experts are distinct, so each owned slot receives one value and the scatter adds it
        # to zero exactly; non-owned slots add zero.
        gradient = jnp.where(owned, total, 0).astype(cotangent.dtype)
        return jnp.zeros((local_experts, *cotangent.shape[1:]), cotangent.dtype).at[local].add(gradient)

    w13_cotangent, w2_cotangent = cotangents
    return to_owner(w13_cotangent), to_owner(w2_cotangent), None, None


_shadow_weights.defvjp(_shadow_weights_fwd, _shadow_weights_bwd)


def _shadow_combine(
    rows_out: Float[Array, "B H"], positions: Int[Array, "Tlocal K"], weights: Float[Array, "Tlocal K"]
) -> Float[Array, "Tlocal H"]:
    """Each token's weighted sum of its shadow rows; positions at ``B`` contribute nothing."""
    keep = positions < rows_out.shape[0]
    safe_positions = jnp.where(keep, positions, 0)
    safe_weights = jnp.where(keep, weights, 0)
    if sonic_gather_sum_available():
        return sonic_gather_sum(rows_out, safe_positions, safe_weights)
    gathered = jnp.where(keep[..., None], rows_out[safe_positions], 0)
    return jnp.einsum(
        "tkd,tk->td", gathered, safe_weights.astype(gathered.dtype), preferred_element_type=jnp.float32
    ).astype(rows_out.dtype)


@functools.partial(jax.custom_vjp, nondiff_argnums=(5,))
def _shadow_experts(
    x_local: Float[Array, "Tlocal H"],
    weights: Float[Array, "Tlocal K"],
    w13: Float[Array, "R H I2"],
    w2: Float[Array, "R I H"],
    shadow: _ShadowRouting,
    expert_mlp: _ExpertMlp,
) -> Float[Array, "Tlocal H"]:
    """The shadowed experts' weighted output for this shard's tokens, from its own rows only.

    ``weights`` must be zero except at shadowed assignments.
    """
    out, _ = _shadow_experts_fwd(x_local, weights, w13, w2, shadow, expert_mlp)
    return out


def _shadow_experts_fwd(x_local, weights, w13, w2, shadow, expert_mlp):
    rows = shadow.assignments.shape[0]
    tokens = jnp.minimum(shadow.assignments // weights.shape[1], x_local.shape[0] - 1)
    x_rows = jnp.take(x_local, tokens, axis=0)  # [B, H]
    # The grouped MLP covers every buffer row: the inactive tail joins the last group, whose
    # `group_sizes` entry still counts only its active rows.
    physical = shadow.group_sizes.at[-1].add(rows - jnp.sum(shadow.group_sizes, dtype=jnp.int32))
    out_rows, residuals = expert_mlp.forward(x_rows, w13, w2, physical, shadow.group_sizes)  # [B, H]
    out = _shadow_combine(out_rows, shadow.positions, weights).astype(x_local.dtype)
    kept_rows = None if expert_mlp.routing_weight_gradient == _RoutingWeightGradient.EXPERT_SIDE else out_rows
    return out, (weights, shadow, residuals, kept_rows)


def _shadow_experts_bwd(expert_mlp, residuals, out_cotangent):
    weights, shadow, mlp_residuals, kept_rows = residuals
    rows = shadow.assignments.shape[0]
    tokens_per_shard, topk = weights.shape
    active = shadow.assignments < tokens_per_shard * topk
    assignment = jnp.where(active, shadow.assignments, 0)
    row_weights = jnp.where(active, weights.reshape(-1)[assignment], 0).astype(jnp.float32)  # [B]
    row_tokens = assignment // topk
    out_rows_cotangent = (out_cotangent[row_tokens].astype(jnp.float32) * row_weights[:, None]).astype(
        out_cotangent.dtype
    )  # [B, H]
    x_rows_cotangent, w13_cotangent, w2_cotangent, row_output_dot = expert_mlp.backward(
        mlp_residuals, out_rows_cotangent
    )
    keep = (shadow.positions < rows).astype(jnp.float32)
    x_cotangent = _shadow_combine(x_rows_cotangent, shadow.positions, keep)
    if expert_mlp.routing_weight_gradient == _RoutingWeightGradient.EXPERT_SIDE:
        # <dout, y> = <dy, y> / w, as in the transport path.
        divisible = active & (row_weights != 0)
        row_weight_cotangent = jnp.where(divisible, row_output_dot / jnp.where(divisible, row_weights, 1), 0)
    else:
        row_weight_cotangent = jnp.sum(
            out_cotangent[row_tokens].astype(jnp.float32) * kept_rows.astype(jnp.float32), axis=-1
        )
    weights_cotangent = (
        jnp.zeros((tokens_per_shard * topk,), jnp.float32)
        .at[shadow.assignments]
        .set(jnp.where(active, row_weight_cotangent, 0), mode="drop", unique_indices=True)
        .reshape(weights.shape)
        .astype(weights.dtype)
    )
    return x_cotangent, weights_cotangent, w13_cotangent, w2_cotangent, None


_shadow_experts.defvjp(_shadow_experts_fwd, _shadow_experts_bwd)


def _moe_mlp_ep_ragged_a2a_local(
    x_local: Float[Array, "Tlocal H"],
    selected_experts_local: Int[Array, "Tlocal K"],
    combine_weights_local: Float[Array, "Tlocal K"],
    token_valid_local: Bool[Array, "Tlocal"],
    moe_w13_local: Float[Array, "Elocal H I2"],
    moe_w2_local: Float[Array, "Elocal I H"],
    *,
    activation_fn: Callable[[jax.Array], jax.Array],
    num_experts: int,
    capacity_factor: float | None,
    token_sharding_axes: tuple[str, ...],
    shadow_experts: ShadowExperts | None = None,
    overflow_rounds: OverflowRounds | None = None,
    mxfp8: ExpertMxfp8,
) -> tuple[Float[Array, "Tlocal H"], CapacityDrops]:
    local_experts = moe_w13_local.shape[0]
    if num_experts % local_experts != 0:
        raise ValueError(
            f"num_experts={num_experts} must be divisible by local expert count={local_experts} in EP mode"
        )

    shard_id = jax.lax.axis_index("expert")
    ep_size = num_experts // local_experts
    tokens_per_shard = x_local.shape[0]
    topk = selected_experts_local.shape[1]
    assignments_per_shard = tokens_per_shard * topk
    # Capped dispatch splits its capacity across sequential chunks to bound live
    # collective buffers. Dropless dispatch needs room for the entire EP group
    # in *each* chunk, so pool all local experts into a single receiver instead.
    if capacity_factor is None:
        chunk_experts = local_experts
        physical_capacity = ep_size * assignments_per_shard
    else:
        chunk_experts = capacity_block_experts(local_experts)
        physical_capacity = max(local_experts, math.ceil(capacity_factor * assignments_per_shard))
    chunks = local_experts // chunk_experts
    chunk_capacity = max(chunk_experts, int(math.ceil(physical_capacity / chunks)))

    with jax.named_scope("dispatch"):
        assignment_valid = _assignment_validity(token_valid_local, tokens=tokens_per_shard, topk=topk)
        flat_selected = jnp.where(assignment_valid, selected_experts_local.reshape(-1), num_experts)  # [TK]
        sorted_indices = jnp.argsort(flat_selected)  # [TK]
        group_sizes = jnp.bincount(flat_selected, length=num_experts).astype(jnp.int32)  # [E]
        all_group_sizes = jax.lax.all_gather(group_sizes, "expert")  # [S, E]
        shadow = None
        transport_group_sizes = all_group_sizes  # [S, E]
        if shadow_experts is not None:
            # A token picks an expert at most once, so more than `min(count, K)` rows per token never fill.
            rows_per_token = min(shadow_experts.rows_per_token, min(shadow_experts.count, topk))
            shadow, shadowed_by_expert = _shadow_routing(
                all_group_sizes,
                sorted_indices,
                shard_id,
                count=shadow_experts.count,
                rows=math.ceil(rows_per_token * tokens_per_shard),
                topk=topk,
            )
            transport_group_sizes = all_group_sizes - shadowed_by_expert
        if capacity_factor is None:
            chunk_clipped_group_sizes = (transport_group_sizes,)
        else:
            logical_capacity = _scaled_capacity(
                jnp.sum(all_group_sizes, dtype=jnp.int32),
                capacity_factor=capacity_factor,
                divisor=ep_size,
                minimum=local_experts,
                maximum=physical_capacity,
            )
            logical_chunk_capacity = jnp.maximum((logical_capacity + chunks - 1) // chunks, chunk_experts)
            chunk_of_expert = (jnp.arange(num_experts, dtype=jnp.int32) % local_experts) // chunk_experts  # [E]
            chunk_clipped_group_sizes = tuple(  # [S, E] each
                _clip_receiver_group_sizes(
                    jnp.where(chunk_of_expert[None, :] == chunk_index, transport_group_sizes, 0),
                    local_expert_size=local_experts,
                    receiver_capacity=logical_chunk_capacity,
                )
                for chunk_index in range(chunks)
            )
        # Each expert belongs to one chunk. Its accepted size is the clipped group size.
        accepted_group_sizes = sum(clipped[shard_id] for clipped in chunk_clipped_group_sizes)
        accepted = _accepted_assignments(flat_selected, sorted_indices, group_sizes, accepted_group_sizes)  # [TK]
        accepted = accepted.reshape(tokens_per_shard, topk)
        overflow = None
        overflow_weights = None
        overflow_capacity = 0
        if overflow_rounds is not None:
            overflow_capacity = overflow_rounds.capacity(
                local_experts=local_experts, tokens_per_shard=tokens_per_shard
            )
            overflow = _overflow_schedule(
                transport_group_sizes,
                chunk_clipped_group_sizes,
                local_experts=local_experts,
                capacity=overflow_capacity,
                token_sharding_axes=token_sharding_axes,
            )
            # The rounds carry the rest of each transported group.
            accepted_group_sizes = transport_group_sizes[shard_id]
            transported = _accepted_assignments(flat_selected, sorted_indices, group_sizes, accepted_group_sizes)
            overflow_weights = jnp.where(
                transported.reshape(tokens_per_shard, topk) & ~accepted, combine_weights_local, 0
            )
        routing = _ExpertRouting(
            sorted_indices=sorted_indices,
            accepted=accepted,
            group_sizes=group_sizes,
            all_group_sizes=all_group_sizes,
            chunk_clipped_group_sizes=chunk_clipped_group_sizes,
            shard_id=shard_id,
            overflow=overflow,
        )
        sorted_x = _gather_dispatch_rows(x_local, sorted_indices, accepted.astype(jnp.float32), topk)

    layout = _ExpertLayout(
        tokens_per_shard=tokens_per_shard,
        topk=topk,
        local_experts=local_experts,
        chunk_experts=chunk_experts,
        chunk_capacity=chunk_capacity,
        overflow_capacity=overflow_capacity,
        expert_mlp=_select_expert_mlp(
            activation_fn, x_local.dtype, ungated=_is_ungated(moe_w13_local, moe_w2_local), mxfp8=mxfp8
        ),
    )
    # A dropped or padding assignment gets weight zero, so the combine never reads its unwritten
    # row, and the `where` discards any gradient for it.
    weights = jnp.where(accepted, combine_weights_local, 0)
    out_local = _routed_experts(
        sorted_x, weights, moe_w13_local, moe_w2_local, routing, x_local, overflow_weights, layout
    )
    kept_local = jnp.sum(accepted_group_sizes, dtype=jnp.int32)
    if shadow is not None:
        with jax.named_scope("moe_shadow"):
            shadowed = shadow.positions < shadow.assignments.shape[0]
            w13_shadow, w2_shadow = _shadow_weights(
                moe_w13_local.shape[0], moe_w13_local, moe_w2_local, shadow.experts, shard_id
            )
            shadow_out = _shadow_experts(
                x_local,
                jnp.where(shadowed, combine_weights_local, 0),
                w13_shadow,
                w2_shadow,
                shadow,
                layout.expert_mlp,
            )
            out_local = out_local + shadow_out
            kept_local = kept_local + jnp.sum(shadow.group_sizes, dtype=jnp.int32)

    with jax.named_scope("combine"):
        dropped_local = jnp.sum(group_sizes, dtype=jnp.int32) - kept_local
        dropped_total = jax.lax.psum(dropped_local, token_sharding_axes)
    return out_local, CapacityDrops(
        sender_dropped=dropped_total,
        receiver_dropped=jnp.zeros_like(dropped_total),
        overflow_round_count=None if overflow is None else overflow.rounds,
    )
