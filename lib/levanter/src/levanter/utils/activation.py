# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import typing
from enum import StrEnum
from functools import partial

import jax
import jax.numpy as jnp


_A = typing.TypeVar("_A")
ActivationFunction = typing.Callable[[_A], _A]
JaxActivationFunction = typing.Callable[[jax.Array], jax.Array]


def _quick_gelu_jax(x: jax.Array) -> jax.Array:
    return x * jax.nn.sigmoid(1.702 * x)


def _relu2_jax(x: jax.Array) -> jax.Array:
    return jnp.square(jax.nn.relu(x))


class ActivationFunctionEnum(StrEnum):
    relu = "relu"
    relu2 = "relu2"
    silu = "silu"
    swish = "swish"
    gelu = "gelu"
    gelu_new = "gelu_new"
    quick_gelu = "quick_gelu"
    tanh = "tanh"
    xielu = "xielu"

    def to_fn(self) -> ActivationFunction:
        if self is ActivationFunctionEnum.xielu:
            raise ValueError("xielu is parameterized; use XIELUActivation directly.")
        return TO_FN[self]

    def to_jax_fn(self) -> JaxActivationFunction:
        if self is ActivationFunctionEnum.xielu:
            raise ValueError("xielu is parameterized; use XIELUActivation directly.")
        return TO_JAX_FN[self]


TO_JAX_FN: dict[ActivationFunctionEnum, JaxActivationFunction] = {
    ActivationFunctionEnum.relu: jax.nn.relu,
    ActivationFunctionEnum.relu2: _relu2_jax,
    ActivationFunctionEnum.silu: jax.nn.silu,
    ActivationFunctionEnum.swish: jax.nn.swish,
    ActivationFunctionEnum.gelu: partial(jax.nn.gelu, approximate=False),
    ActivationFunctionEnum.gelu_new: partial(jax.nn.gelu, approximate=True),
    ActivationFunctionEnum.quick_gelu: _quick_gelu_jax,
    ActivationFunctionEnum.tanh: jnp.tanh,
}


# Named arrays are pytrees with one array leaf. Mapping the same activation
# over leaves preserves their axes and keeps the callable stable across builds.
TO_FN: dict[ActivationFunctionEnum, ActivationFunction] = {
    name: partial(jax.tree.map, fn) for name, fn in TO_JAX_FN.items()
}
