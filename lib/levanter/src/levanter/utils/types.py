# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Callable, Generic, Mapping, NamedTuple, Optional, Protocol, TypeVar, Union, cast

from jaxtyping import PyTree

import haliax as hax
from haliax.types import Scalar
from levanter.metrics import Metric


M_con = TypeVar("M_con", contravariant=True)  # Model
X = TypeVar("X", contravariant=True)  # Input


FilterSpec = Union[bool, Callable[[Any], bool]]
"""
A filter specification. Typically used on a pytree to filter out certain subtrees. Boolean values are
treated as-is, while callables are called on each element of the pytree. If the callable returns True, the element
is kept, otherwise it is filtered out.
"""

FilterTree = FilterSpec | PyTree[FilterSpec]


LossMetrics = Mapping[str, Metric | Scalar]
MetricsT = TypeVar("MetricsT", bound=LossMetrics, covariant=True)


class WeightedLossAux(NamedTuple, Generic[MetricsT]):
    """Metrics and the total nonnegative weight used to compute a mean loss."""

    metrics: MetricsT
    weight: Scalar


_MetricsT = TypeVar("_MetricsT", bound=LossMetrics)


def aux_metrics(aux: _MetricsT | WeightedLossAux[_MetricsT]) -> _MetricsT:
    """Metrics of a loss aux value, with or without an accumulation weight."""
    return aux.metrics if isinstance(aux, WeightedLossAux) else aux


LossAux = LossMetrics | WeightedLossAux[LossMetrics]
LossValueAndGrad = tuple[tuple[Scalar, LossAux], PyTree]


class ComputeLossFunction(Protocol[M_con, X]):
    """
    Function signature for "compute_loss" functions in Levanter: these
    couple the computation of the logits and the evaluation of the loss
    """

    def __call__(
        self,
        model: M_con,
        *inputs: X,
        reduction: Optional[hax.ReductionFunction] = cast(Optional[hax.ReductionFunction], hax.mean),
        reduction_axis: Optional[hax.AxisSelection] = None,
        **kwargs,
    ) -> Scalar | hax.NamedArray | tuple[Scalar | hax.NamedArray, LossMetrics | WeightedLossAux[LossMetrics]]: ...
