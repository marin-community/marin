# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Array-native RMS normalization."""

from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec, reshard
from jaxtyping import Array, DTypeLike, Float

from levanter.kernels.pallas.autotune_utils import named_sharding_of
from levanter.kernels.pallas.rms_norm import batch_invariant_rms_norm
from levanter.utils.profiling import named_call

RmsNormImplementation = Literal["reference", "batch_invariant_reference", "batch_invariant_pallas_tpu"]


def rms_norm(x: jax.Array, eps: float) -> jax.Array:
    """Normalize the last axis in FP32 and return the input dtype."""
    value = x.astype(jnp.float32)
    variance = jnp.mean(jnp.square(value), axis=-1, keepdims=True)
    return (value * jax.lax.rsqrt(variance + eps)).astype(x.dtype)


class RmsNorm(eqx.Module):
    """Normalize the last axis with optional scale and bias.

    The reference scales in the input dtype unless ``reference_weight_dtype``
    is set. Batch-invariant kernels fuse the scale in FP32. Bias is added
    in the input dtype.
    """

    weight: Float[Array, "Dim"] | None
    bias: Float[Array, "Dim"] | None
    eps: float = eqx.field(static=True)
    compute_spec: PartitionSpec = eqx.field(static=True)
    implementation: RmsNormImplementation = eqx.field(static=True)
    reference_weight_dtype: DTypeLike | None = eqx.field(static=True)

    @staticmethod
    def init(
        dim: int,
        *,
        eps: float,
        use_weight: bool,
        use_bias: bool,
        storage_spec: PartitionSpec,
        compute_spec: PartitionSpec,
        implementation: RmsNormImplementation = "reference",
        reference_weight_dtype: DTypeLike | None = None,
    ) -> "RmsNorm":
        """Build affine parameters whose specs refer to the final input axis."""
        weight = reshard(jnp.ones(dim), storage_spec) if use_weight else None
        bias = reshard(jnp.zeros(dim), storage_spec) if use_bias else None
        return RmsNorm(
            weight=weight,
            bias=bias,
            eps=eps,
            compute_spec=compute_spec,
            implementation=implementation,
            reference_weight_dtype=reference_weight_dtype,
        )

    @named_call
    def __call__(self, x: Float[Array, "... Dim"]) -> Float[Array, "... Dim"]:
        weight = reshard(self.weight, self.compute_spec) if self.weight is not None else None
        match self.implementation:
            case "reference":
                dtype = self.reference_weight_dtype or x.dtype
                output = rms_norm(x.astype(jnp.float32), self.eps).astype(dtype)
                if weight is not None:
                    output = output * weight.astype(dtype)
                output = output.astype(x.dtype)
            case "batch_invariant_reference" | "batch_invariant_pallas_tpu":
                if weight is None:
                    raise ValueError("Batch-invariant RMSNorm requires a weight")
                kernel = "reference" if self.implementation == "batch_invariant_reference" else "pallas_tpu"
                output = batch_invariant_rms_norm(x, weight, self.eps, kernel)
                sharding = named_sharding_of(x)
                if sharding is not None and not sharding.mesh.empty:
                    output = reshard(output, sharding)
            case _:
                raise ValueError(f"Unsupported RMSNorm implementation: {self.implementation!r}")
        if self.bias is not None:
            output = output + reshard(self.bias, self.compute_spec).astype(x.dtype)
        return output
