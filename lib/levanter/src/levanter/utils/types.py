# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Callable, Generic, Mapping, NamedTuple, Protocol, TypeVar, Union

from jax import Array
from jaxtyping import PyTree

from levanter.metrics import Metric


class NamedAxis(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def size(self) -> int: ...


Scalar = float | int | Array

FilterSpec = Union[bool, Callable[[Any], bool]]
"""
A filter specification. Typically used on a pytree to filter out certain subtrees. Boolean values are
treated as-is, while callables are called on each element of the pytree. If the callable returns True, the element
is kept, otherwise it is filtered out.
"""

FilterTree = FilterSpec | PyTree[FilterSpec]


LossMetrics = Mapping[str, Metric | Scalar]
MetricsT = TypeVar("MetricsT", bound=LossMetrics, covariant=True)


class LossAux(NamedTuple, Generic[MetricsT]):
    """A loss function's metrics and the weight of the mean loss they summarize.

    ``weight`` is the denominator of that mean, such as the number of supervised tokens. A weight of
    one counts the mean equally with the other microbatches.
    """

    metrics: MetricsT
    weight: Scalar = 1.0


def loss_aux(aux: LossMetrics | LossAux[LossMetrics] | object) -> LossAux[LossMetrics]:
    """Normalize a loss function's aux: a plain metrics mapping counts each microbatch equally."""
    return aux if isinstance(aux, LossAux) else LossAux(aux)  # type: ignore[arg-type]


LossValueAndGrad = tuple[tuple[Scalar, LossAux[LossMetrics]], PyTree]
