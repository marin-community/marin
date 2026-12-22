# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, set_mesh
from levanter.grug.mxfp8 import ExpertMxfp8
from levanter.utils.activation import ActivationFunctionEnum

from experiments.grug.moe_hero_ep import model

_HIDDEN = 256
_WIDTH = 384
_TOKENS = 128


def _mesh():
    return Mesh(
        np.asarray(jax.devices()[:1]).reshape(1, 1, 1, 1, 1),
        ("replica_dcn", "data", "context", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 5,
    )


def _config(fp8_recipe: model.Fp8Recipe, **kwargs) -> model.GrugModelConfig:
    return model.GrugModelConfig(
        vocab_size=128,
        hidden_dim=_HIDDEN,
        intermediate_dim=_WIDTH,
        shared_expert_intermediate_dim=_WIDTH,
        num_shared_experts=2,
        num_heads=2,
        num_kv_heads=2,
        head_dim=128,
        moe_implementation="ragged_all_to_all",
        fp8_recipe=fp8_recipe,
        **kwargs,
    )


def _shared_experts() -> tuple[model.DenseMLP, ...]:
    keys = jax.random.split(jax.random.key(0), 2)
    return tuple(model.DenseMLP.init(_HIDDEN, _WIDTH, _HIDDEN**-0.5, key=key) for key in keys)


def _activations() -> jax.Array:
    return jax.random.normal(jax.random.key(1), (2, _TOKENS // 2, _HIDDEN)).astype(jnp.bfloat16)


def test_fused_shared_experts_match_the_sum_of_experts():
    with set_mesh(_mesh()):
        experts = _shared_experts()
        x = _activations()
        fused = model._shared_experts_fused(_config(model.Fp8Recipe.NONE), experts, x)
        summed = sum(expert(x, activation=ActivationFunctionEnum.silu) for expert in experts)
    np.testing.assert_allclose(np.asarray(fused, np.float32), np.asarray(summed, np.float32), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    ("recipe", "wgrad", "expected"),
    [
        (model.Fp8Recipe.NONE, False, ExpertMxfp8.NONE),
        (model.Fp8Recipe.MXFP8_DENSE, False, ExpertMxfp8.NONE),
        (model.Fp8Recipe.MXFP8_EXPERTS, False, ExpertMxfp8.ACTIVATIONS),
        (model.Fp8Recipe.MXFP8, True, ExpertMxfp8.ALL),
    ],
)
def test_fp8_recipe_selects_the_expert_kernels(recipe, wgrad, expected):
    with set_mesh(_mesh()):
        mlp = model.MoEMLP.init(_config(recipe, mxfp8_expert_wgrad=wgrad), key=jax.random.key(0))
    assert mlp.expert_mlp.mxfp8 == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fp8_recipe": model.Fp8Recipe.MXFP8_DENSE, "mxfp8_expert_wgrad": True},
        {"fp8_recipe": model.Fp8Recipe.MXFP8_EXPERTS, "mxfp8_fused_grad_quant": True},
    ],
)
def test_mxfp8_options_need_their_projections(kwargs):
    recipe = kwargs.pop("fp8_recipe")
    with pytest.raises(ValueError):
        _config(recipe, **kwargs)


@pytest.mark.parametrize("fused_grad_quant", [False, True], ids=["separate", "fused"])
def test_mxfp8_dense_shared_experts_stay_within_mxfp8_error_of_bf16(fused_grad_quant):
    if jax.default_backend() != "gpu" or float(jax.devices()[0].compute_capability) < 10.0:
        pytest.skip("MXFP8 projections require an SM100 GPU")
    with set_mesh(_mesh()):
        experts = _shared_experts()
        x = _activations()
        dy = jax.random.normal(jax.random.key(2), x.shape).astype(jnp.bfloat16)

    def run(cfg):
        def loss(x, experts):
            out = model._shared_experts_fused(cfg, experts, x)
            return jnp.sum(out.astype(jnp.float32) * dy), out

        (_, out), (dx, dexperts) = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(x, experts)
        return out, dx, dexperts[0].w_gate, dexperts[0].w_up, dexperts[0].w_down

    mx_cfg = _config(model.Fp8Recipe.MXFP8_DENSE, mxfp8_fused_grad_quant=fused_grad_quant)
    with set_mesh(_mesh()):
        actual = jax.jit(lambda: run(mx_cfg))()
        expected = jax.jit(lambda: run(_config(model.Fp8Recipe.NONE)))()
    for name, got, want in zip(("y", "dx", "dw_gate", "dw_up", "dw_down"), actual, expected, strict=True):
        got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
        relative = float(np.linalg.norm(got - want) / np.linalg.norm(want))
        assert 0 < relative < 0.1, f"{name}: relative L2 error {relative:.3e}"
