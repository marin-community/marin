# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

# Support for FP8
# Much of this is lifted from FLAX
# https://github.com/google/flax/blob/main/flax/linen/fp8_ops.py
import dataclasses
import functools
import re
import warnings
from dataclasses import dataclass
from typing import Self, TypeVar

import aqt.jax.v2.config as aqt_config
import equinox as eqx
import jax
import jax.random as jrandom
from aqt.jax.v2.aqt_dot_general import DotGeneral
from jax import numpy as jnp
from jax.tree_util import DictKey, FlattenedIndexKey, GetAttrKey, SequenceKey
from jaxtyping import DTypeLike, PyTree

import haliax.nn as hnn
from haliax.axis import Axis
from haliax.hof import vmap
from haliax.state_dict import StateDict
from haliax.types import PrecisionLike

from levanter.gradients import CustomGradientAccumulation
from levanter.kernels.fp8 import fp8_scaled_dot_general

T = TypeVar("T")


class Fp8DotGeneralOp(CustomGradientAccumulation):
    """Direct-quantization FP8 ``dot_general`` op for [haliax.nn.Linear][].

    Casts both operands to FP8 and contracts them, then dequantizes the result,
    so FP8 tensor cores are used directly instead of relying on XLA's
    GemmRewriter to recover an FP8 kernel from a quantize/dequantize pattern.
    Output gradients are quantized to FP8 in the custom VJP of
    [fp8_scaled_dot_general][], which also carries the delayed-scaling state
    (per-tensor scale + amax history for the input, kernel and output gradient)
    updated as a [CustomGradientAccumulation][].

    The forward-operand (``fwd_dtype``) and output-gradient (``rev_dtype``)
    quantization dtypes default to E4M3 and E5M2.

    Faithfully vendored from Flax's ``Fp8DirectDotGeneralOp``
    (``flax/linen/fp8_ops.py``; see https://github.com/google/flax/pull/3922).
    """

    input_scale: jnp.ndarray
    output_grad_scale: jnp.ndarray
    kernel_scale: jnp.ndarray
    input_amax_history: jnp.ndarray
    output_grad_amax_history: jnp.ndarray
    kernel_amax_history: jnp.ndarray
    compute_dtype: DTypeLike | None = eqx.field(static=True)
    fwd_dtype: DTypeLike = eqx.field(static=True)
    rev_dtype: DTypeLike = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        amax_history_length: int = 1024,
        compute_dtype: DTypeLike | None = None,
        fwd_dtype: DTypeLike = jnp.float8_e4m3fn,
        rev_dtype: DTypeLike = jnp.float8_e5m2,
    ):
        return cls(
            input_scale=jnp.ones(1, dtype=jnp.float32),
            output_grad_scale=jnp.ones(1, dtype=jnp.float32),
            kernel_scale=jnp.ones(1, dtype=jnp.float32),
            input_amax_history=jnp.zeros(amax_history_length, dtype=jnp.float32),
            output_grad_amax_history=jnp.zeros(amax_history_length, dtype=jnp.float32),
            kernel_amax_history=jnp.zeros(amax_history_length, dtype=jnp.float32),
            compute_dtype=compute_dtype,
            fwd_dtype=fwd_dtype,
            rev_dtype=rev_dtype,
        )

    def __call__(
        self,
        lhs,
        rhs,
        dimension_numbers,
        precision: PrecisionLike = None,
        preferred_element_type: DTypeLike | None = None,
        **kwargs,
    ):
        # Use the kernel (`rhs`) dtype as the compute dtype since it aligns with
        # the layer's dtype, matching Flax.
        if self.compute_dtype is None:
            comp_dtype = rhs.dtype
        else:
            comp_dtype = self.compute_dtype
        lhs = jnp.asarray(lhs, comp_dtype)

        return fp8_scaled_dot_general(
            lhs,
            rhs,
            dimension_numbers,
            precision=precision,
            preferred_element_type=comp_dtype,
            lhs_scale=self.input_scale,
            rhs_scale=self.kernel_scale,
            grad_scale=self.output_grad_scale,
            lhs_amax_history=self.input_amax_history,
            rhs_amax_history=self.kernel_amax_history,
            grad_amax_history=self.output_grad_amax_history,
            quantize_compute_type=comp_dtype,
            fwd_dtype=self.fwd_dtype,
            rev_dtype=self.rev_dtype,
        )

    def accumulate(self, other: Self) -> Self:
        # Every microbatch starts from the same persisted state, so its scale values and the rolled
        # history tail match. Keep the latest active copy and reduce the new amax entry across microbatches.
        return dataclasses.replace(
            self.apply_overwrite(other),
            input_amax_history=jnp.maximum(self.input_amax_history, other.input_amax_history),
            output_grad_amax_history=jnp.maximum(self.output_grad_amax_history, other.output_grad_amax_history),
            kernel_amax_history=jnp.maximum(self.kernel_amax_history, other.kernel_amax_history),
        )

    def apply_overwrite(self, other: Self) -> Self:
        """Keep state for layers whose FP8 operation was unused in this gradient."""
        # AD returns all zeros for an unused operation. Even with zero inputs and
        # cotangents an active operation carries positive scales. The last axis
        # holds metadata, with independent stacked layers on the leading axes.
        unused = functools.reduce(
            jnp.logical_and,
            (jnp.all(value == 0, axis=-1, keepdims=True) for value in jax.tree.leaves(other)),
        )
        return jax.tree.map(lambda prior, value: jnp.where(unused, prior, value), self, other)


class Int8DotGeneralOp(CustomGradientAccumulation):

    cfg: DotGeneral

    @classmethod
    def init(cls):
        cfg = aqt_config.config_v3()
        return cls(cfg)

    def __call__(
        self,
        lhs,
        rhs,
        dimension_numbers,
        precision,
        preferred_element_type=None,
        **kwargs,
    ):
        cfg = aqt_config.set_context(self.cfg, jrandom.PRNGKey(42), train_step=None)
        return cfg(lhs, rhs, dimension_numbers, precision, preferred_element_type)

    def accumulate(self, other: Self) -> Self:
        return other

    def to_state_dict(tree: PyTree, prefix: str | None = None) -> StateDict:
        warnings.warn("Ignore all int8 states (if any) for now.")
        return {}


@dataclass(frozen=True)
class QuantizationConfig:
    targets: list[str] | str | None = dataclasses.field(default=None)
    """
    If provided, only modules with names in this list will be quantized. If a single string, will be treated as a regex
    """

    amax_history_length: int = 1024
    compute_dtype: DTypeLike | None = None

    fp8: bool = False
    int8: bool = False

    def __post_init__(self):
        assert not (self.fp8 and self.int8), "Cannot use FP8 and INT8 quantization at the same time."


def quantize_linear_layers(tree: T, config: QuantizationConfig) -> T:
    """
    Converts a module tree to use FP8/INT8 quantization.
    """
    if config.fp8:
        return _quantize_linear_layers(tree, config, Fp8DotGeneralOp, config.amax_history_length, config.compute_dtype)
    elif config.int8:
        return _quantize_linear_layers(tree, config, Int8DotGeneralOp)
    else:
        warnings.warn("Both fp8 and int8 are set to False. `quantize_linear_layers()` is no-op.")
        return tree


def _quantize_linear_layers(tree: T, config: QuantizationConfig, dot_general_cls, *args, **kwargs) -> T:
    """
    Linear modules that have a name that matches the targets (if provided) will be converted to quantized version.
    (If targets is None, all linear modules will be converted.)

    This essentially goes through and adds corresponding DotGeneralOp to the Linear modules.
    """

    def _is_special_module(module):
        # TODO: add conv?
        return isinstance(module, hnn.Linear) or isinstance(module, hnn.Stacked)

    def _batchify_ctor(ctor, batch_dims):
        # this is gross but it basically just vmaps the ctor over each batch dimension
        return functools.reduce(lambda ctor, batch_axis: vmap(ctor, batch_axis), reversed(batch_dims), ctor)

    # TODO: test scanlayers for dg
    def quantize_module(path_prefix, batch_dims: tuple[Axis, ...], path, module: T) -> T:
        path = path_prefix + path
        if isinstance(module, hnn.Stacked):
            new_inner = jax.tree_util.tree_map_with_path(
                functools.partial(quantize_module, path_prefix + (GetAttrKey("stacked"),), batch_dims + (module.Block,)),  # type: ignore
                module.stacked,
                is_leaf=_is_special_module,
            )
            return dataclasses.replace(module, stacked=new_inner)  # type: ignore
        elif isinstance(module, hnn.Linear):
            if _matches_target(path, config):
                vmapped_dg = _batchify_ctor(dot_general_cls.init, batch_dims)(*args, **kwargs)
                module = dataclasses.replace(module, dot_general=vmapped_dg)  # type: ignore
            return module
        else:
            return module

    return jax.tree_util.tree_map_with_path(
        lambda p, m: quantize_module((), (), p, m), tree, is_leaf=_is_special_module
    )


def _matches_target(key_path, config: QuantizationConfig) -> bool:
    if not key_path:
        key = ""
    else:
        key = _key_path_to_str(key_path[-1:])

    if config.targets is None:
        return True
    if isinstance(config.targets, list):
        return key in config.targets

    key_path_str = _key_path_to_str(key_path)
    return re.match(config.targets, key_path_str) is not None


def _key_path_to_str(key_path: tuple) -> str:
    out = ""
    for k in key_path:
        match k:
            case SequenceKey(i):  # type: ignore
                out = _join_key(out, str(i))
            case GetAttrKey(name):  # type: ignore
                out = _join_key(out, name)
            case DictKey(key):  # type: ignore
                out = _join_key(out, key)
            case FlattenedIndexKey(i):  # type: ignore
                out = _join_key(out, str(i))
            case _:
                warnings.warn(f"Unsupported key type {k}")
                out = _join_key(out, str(k))
    return out


def _join_key(prefix: str, key: str) -> str:
    if prefix:
        return f"{prefix}.{key}"
    return key
