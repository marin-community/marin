# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
import textwrap

import pytest

# experiments.grug.moe.optimizer registers the same optimizer names as this module, and the test session imports
# both, so each check runs in its own interpreter.
_PRELUDE = textwrap.dedent(
    """
    import jax
    import jax.numpy as jnp

    from experiments.grug.moe_hero_ep.optimizer import ExpertNormalization
    from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig

    LAYERS, EXPERTS, IN, OUT = 2, 3, 8, 16
    params = jax.random.normal(jax.random.key(0), (LAYERS, EXPERTS, IN, OUT))
    grads = jax.random.normal(jax.random.key(1), (LAYERS, EXPERTS, IN, OUT))


    def bank(w_down):
        return {"mlp": {"expert_mlp": {"w_down": w_down}}}


    def one_step(expert_normalization, expert_params, expert_grads):
        settings = {} if expert_normalization is None else {"expert_normalization": expert_normalization}
        config = GrugMoeMuonHConfig(learning_rate=0.02, warmup=0.0, **settings)
        transform = config.build(num_train_steps=10)
        updates, _ = transform.update(bank(expert_grads), transform.init(bank(expert_params)), bank(expert_params))
        return updates["mlp"]["expert_mlp"]["w_down"]
    """
)


def _run(check: str) -> None:
    result = subprocess.run([sys.executable, "-c", _PRELUDE + textwrap.dedent(check)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_stacked_expert_update_with_per_expert_normalization_matches_each_unstacked_layer():
    # Stacking layers into (layers, experts, in, out) must not change the experts' MuonH step: each (layer, expert)
    # matrix is orthogonalised and kept on its own sphere, as each layer's unstacked (experts, in, out) bank is.
    _run(
        """
        stacked = one_step(ExpertNormalization.PER_EXPERT, params, grads)
        per_layer = jnp.stack([one_step(ExpertNormalization.PER_EXPERT, params[i], grads[i]) for i in range(LAYERS)])
        assert jnp.allclose(stacked, per_layer, atol=1e-5, rtol=1e-4), float(jnp.max(jnp.abs(stacked - per_layer)))
        """
    )


@pytest.mark.parametrize(
    ("expert_normalization", "sphere_axes"),
    [(None, (1, 2, 3)), ("all_experts", (1, 2, 3)), ("per_expert", (2, 3))],
)
def test_stacked_expert_step_keeps_the_selected_sphere(expert_normalization, sphere_axes):
    # The default keeps one Frobenius sphere per layer, as the June 67B run trained, so single experts' norms drift;
    # per-expert keeps one sphere per expert.
    _run(
        f"""
        new_params = params + one_step({expert_normalization!r}, params, grads)
        norms = lambda x, axes: jnp.sqrt(jnp.sum(jnp.square(x), axis=axes))
        assert jnp.allclose(norms(new_params, {sphere_axes}), norms(params, {sphere_axes}), rtol=1e-5)
        per_expert_kept = jnp.allclose(norms(new_params, (2, 3)), norms(params, (2, 3)), rtol=1e-5)
        assert bool(per_expert_kept) == ({sphere_axes} == (2, 3))
        assert not jnp.allclose(new_params, params)
        """
    )
