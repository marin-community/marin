# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Callable, NamedTuple, Optional, Protocol, TypeVar, Union, cast

from jaxtyping import PyTree

import haliax as hax
from haliax.types import Scalar


M_con = TypeVar("M_con", contravariant=True)  # Model
X = TypeVar("X", contravariant=True)  # Input


FilterSpec = Union[bool, Callable[[Any], bool]]
"""
A filter specification. Typically used on a pytree to filter out certain subtrees. Boolean values are
treated as-is, while callables are called on each element of the pytree. If the callable returns True, the element
is kept, otherwise it is filtered out.
"""

FilterTree = FilterSpec | PyTree[FilterSpec]


class WeightedLossAux(NamedTuple):
    """Metrics and the total nonnegative weight used to compute a mean loss."""

    metrics: dict[str, Any]
    weight: Scalar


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
    ) -> Scalar | hax.NamedArray | tuple[Scalar | hax.NamedArray, dict[str, Any] | WeightedLossAux]: ...
