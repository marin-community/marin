# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Named expert projections for Mixtral and Qwen."""

import math

import equinox as eqx
import haliax as hax
import jax
from haliax import Axis, AxisSpec, NamedArray
from haliax.partitioning import ResourceAxis, shard_map
from haliax.util import ensure_tuple
from jaxtyping import PRNGKeyArray

from levanter.kernels.ragged_dot import ragged_dot
from levanter.utils.profiling import named_call


class MoELinear(eqx.Module):
    """A named Linear layer for MoE. This module allows you to specify multiple named axes for both input
    and output, which is occasionally useful."""

    weight: NamedArray
    bias: NamedArray | None

    Experts: AxisSpec = eqx.field(static=True)
    In: Axis = eqx.field(static=True)
    Out: Axis = eqx.field(static=True)

    use_gmm: bool = eqx.field(static=True)

    @staticmethod
    def init(
        Experts: Axis,
        In: Axis,
        Out: Axis,
        *,
        key: PRNGKeyArray,
        use_bias: bool = True,
        out_first: bool = False,
        init_scale: float = 1.0,
        use_gmm: bool = False,
    ) -> "MoELinear":
        """
        Args:
            Experts: Axis: The expert axis
            In: Axis: The input axis
            Out: Axis: The output axis
            key: PRNGKeyArray: The PRNG key to use for initialization
            use_bias: bool: Whether to use a bias term
            out_first: bool: Whether to put output axes first in the weight matrix. out_first is how PyTorch does it.
            init_scale: float: The scale to use for initialization. We scale init by 1/sqrt(Input.size)*init_scale
        """
        joint_spec = hax.concat_axis_specs(Out, In) if out_first else hax.concat_axis_specs(In, Out)
        joint_spec = hax.concat_axis_specs(Experts, joint_spec)
        input_size = hax.axis_size(In)
        weight = hax.random.truncated_normal(key, joint_spec, -3, 3) * (init_scale / math.sqrt(input_size))
        bias = hax.zeros(Out) if use_bias else None

        return MoELinear(weight, bias, Experts, In, Out, use_gmm=use_gmm)

    @named_call
    def __call__(self, inputs, group_sizes, *, key: PRNGKeyArray | None = None):
        """
        Args:
            inputs (NamedArray): Input array    (Batch, In)
            group_sizes (NamedArray): MoE expert sizes (Experts)
            key: Not used, but there for compat with other modules
        """
        del key

        dim_numbers = jax.lax.RaggedDotDimensionNumbers(
            dot_dimension_numbers=(
                # contracting
                (
                    ensure_tuple(inputs.axis_indices(self.In)),
                    ensure_tuple(self.weight.axis_indices(self.In)),
                ),
                # batch
                ((), ()),
            ),
            # Everything other than contracting dim is ragged
            lhs_ragged_dimensions=(inputs.axis_indices(hax.axis.without_axes(inputs.axes, self.In))),
            rhs_group_dimensions=(self.weight.axis_indices(self.Experts),),
        )

        if self.use_gmm:
            inputs = inputs.rearrange((..., self.In))
            out_axes = hax.replace_axis(inputs.axes, self.In, self.Out)
            q = _gmm(
                inputs,
                self.weight,
                group_sizes,
                out_axes,
                ar=hax.partitioning.physical_axis_name(self.In) == ResourceAxis.MODEL,
            )  # gmm((B, D), (E, D, d)) -> (B, d)
        else:
            q_raw = jax.lax.ragged_dot_general(
                lhs=inputs.array,
                rhs=self.weight.array,
                group_sizes=group_sizes.rearrange((..., self.Experts)).array,
                ragged_dot_dimension_numbers=dim_numbers,
            )
            out_axes = hax.replace_axis(inputs.axes, self.In, self.Out)
            q = hax.named(q_raw, out_axes)

        if self.bias is not None:
            q = q + self.bias

        q = hax.auto_sharded(q)

        return q

    @property
    def out_first(self):
        """
        Returns: bool: Whether the output axes are first in the weight matrix
        """
        # We do it this way because of scan layers
        if isinstance(self.Out, hax.Axis):
            return self.weight.axes[-1] != self.Out
        else:
            return self.weight.axes[-len(self.Out) :] != self.Out


def _gmm(lhs, rhs, group_sizes, out_axes, *, ar):
    # Important: when inputs are sharded, `haliax.partitioning.shard_map` calls `gmm_impl` on per-shard arrays.
    # Constructing a `NamedArray` inside the shard_map body would then validate against the *local* shard shape,
    # while `out_axes` describe the *global* shape, causing axis-size mismatches during shape inference/tracing.
    # Return a raw array from the shard_map body and wrap it with global axes after shard_map reassembles it.

    def gmm_impl(lhs, rhs, group_sizes):
        return ragged_dot(lhs.array, rhs.array, group_sizes.array, ar=ar)

    gmm_fn = shard_map(gmm_impl, out_specs=hax.partitioning.pspec_for_axis(out_axes), check_rep=False)
    return hax.named(gmm_fn(lhs, rhs, group_sizes), out_axes)
