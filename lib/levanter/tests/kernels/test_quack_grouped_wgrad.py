# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Input validation for QuACK grouped weight gradients."""

import jax.numpy as jnp
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.mark.parametrize(
    "shapes,message",
    [
        ({"lhs": (8,), "rhs": (8, 16)}, "rank 2"),
        ({"lhs": (8, 16), "rhs": (9, 16)}, "row counts"),
        ({"lhs": (8, 12), "rhs": (8, 16)}, "divide"),
    ],
)
def test_grouped_wgrad_rejects_bad_shapes(shapes, message):
    """Shape validation is pure Python and needs no GPU."""
    quack_moe_cute = pytest.importorskip(
        "levanter.grug._moe.quack_moe_cute", reason="QuACK ships only with the CUDA 13 GPU extra"
    )
    lhs = jnp.zeros(shapes["lhs"], dtype=jnp.bfloat16)
    rhs = jnp.zeros(shapes["rhs"], dtype=jnp.bfloat16)
    cu = jnp.asarray([0, 8], dtype=jnp.int32)
    with pytest.raises(ValueError, match=message):
        quack_moe_cute.quack_grouped_wgrad(lhs, rhs, cu)


def test_grouped_wgrad_refuses_float32_rather_than_demoting_to_tf32():
    """fp32 operands would be accepted by the kernel and quietly run at TF32 precision."""
    quack_moe_cute = pytest.importorskip(
        "levanter.grug._moe.quack_moe_cute", reason="QuACK ships only with the CUDA 13 GPU extra"
    )
    lhs = jnp.zeros((8, 16), dtype=jnp.float32)
    rhs = jnp.zeros((8, 16), dtype=jnp.float32)
    cu = jnp.asarray([0, 8], dtype=jnp.int32)
    with pytest.raises(ValueError, match="16-bit float"):
        quack_moe_cute.quack_grouped_wgrad(lhs, rhs, cu)
