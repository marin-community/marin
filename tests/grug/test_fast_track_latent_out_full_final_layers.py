# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``latent_out_full_final_layers``: the final layers' routed experts write ``hidden_dim`` with no
``w_latent_up`` while the other layers keep the latent write, the full-width layers train, their stacks take the
same optimizer groups as the plain stacks, and the FLOP count follows the changed matrices."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from experiments.belay.model_probe import SEQ, tiny_config, tiny_mesh
from experiments.grug.fast_track.model import KimiDeltaAttention, Transformer, forward_flops_per_token
from experiments.grug.fast_track.optimizer import GrugMoeMuonHConfig
from experiments.grug.fast_track.train import _to_dropless_local

_FINAL = 2


def _config():
    return dataclasses.replace(tiny_config(), latent_out_full_final_layers=_FINAL)


def test_final_layers_write_full_width_and_the_others_keep_the_latent():
    config = _config()
    with jax.set_mesh(tiny_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
    layers = model.layers()
    full = range(config.num_layers - _FINAL, config.num_layers)
    for i, layer in enumerate(layers):
        out_width = layer.mlp.expert_mlp.w_down.shape[-1]
        if i in full:
            assert layer.mlp.w_latent_up is None
            assert out_width == config.hidden_dim
        else:
            assert layer.mlp.w_latent_up is not None
            assert out_width == config.latent_dim
        # The experts still read the latent.
        assert layer.mlp.expert_mlp.w_up.shape[-2] == config.latent_dim
    # The tiny model's final two layers are one KDA and one softmax layer, so both full-width stacks exist.
    assert isinstance(layers[-2].attn, KimiDeltaAttention) and not isinstance(layers[-1].attn, KimiDeltaAttention)
    assert model.full_out_blocks is not None and model.full_out_kda_blocks is not None


def test_full_width_layers_train():
    with jax.set_mesh(tiny_mesh()):
        model = Transformer.init(_config(), key=jax.random.key(0))
        tokens = jax.random.randint(jax.random.key(1), (2, SEQ), 0, model.config.vocab_size)
        weight = jnp.ones(tokens.shape, jnp.float32)
        loss, grads = eqx.filter_jit(eqx.filter_value_and_grad(lambda m: m.next_token_loss(tokens, weight)))(model)
    assert np.isfinite(float(loss))
    for stack in (grads.full_out_blocks, grads.full_out_kda_blocks):
        w_down = np.asarray(stack.stacked.mlp.expert_mlp.w_down)
        assert np.all(np.isfinite(w_down)) and np.abs(w_down).max() > 0


def test_full_width_stacks_take_the_plain_stacks_optimizer_groups():
    with jax.set_mesh(tiny_mesh()):
        model = Transformer.init(_config(), key=jax.random.key(0))
    for optimizer in (GrugMoeMuonHConfig(), GrugMoeMuonHConfig(muonh_radial_softcap=2.0)):
        labels = optimizer.create_mask(model)
        assert labels.full_out_blocks.stacked.attn == labels.stacked_blocks.stacked.attn
        assert labels.full_out_kda_blocks.stacked.attn == labels.kda_blocks.stacked.attn


def test_flops_drop_the_latent_up_and_widen_the_expert_write():
    config = _config()
    with jax.set_mesh(tiny_mesh()):
        on = eqx.filter_eval_shape(Transformer.init, config, key=jax.random.key(0))
        off = eqx.filter_eval_shape(
            Transformer.init, dataclasses.replace(config, latent_out_full_final_layers=0), key=jax.random.key(0)
        )
    d, latent, inter, k = config.hidden_dim, config.latent_dim, config.intermediate_dim, config.num_experts_per_token
    per_layer = 2 * (inter * (d - latent) * k - latent * d)
    assert forward_flops_per_token(on) - forward_flops_per_token(off) == _FINAL * per_layer


def test_dropless_eval_runs_the_full_width_banks_on_scatter():
    # The dropless eval's default local kernel (sonic) rejects a w_down wider than its input, so the full-width
    # banks take scatter and the latent banks keep the selected kernel.
    with jax.set_mesh(tiny_mesh()):
        model = _to_dropless_local(Transformer.init(_config(), key=jax.random.key(0)))
    assert model.stacked_blocks.stacked.mlp.expert_mlp.implementation == "sonic"
    assert model.kda_blocks.stacked.mlp.expert_mlp.implementation == "sonic"

    # sonic needs Triton, so trace on CPU with the latent banks on scatter and the full-width banks as converted.
    def latent_banks(m):
        return [m.stacked_blocks.stacked.mlp.expert_mlp, m.kda_blocks.stacked.mlp.expert_mlp]

    model = eqx.tree_at(
        latent_banks, model, [dataclasses.replace(bank, implementation="scatter") for bank in latent_banks(model)]
    )
    tokens = jnp.zeros((2, SEQ), jnp.int32)
    weight = jnp.ones(tokens.shape, jnp.float32)
    with jax.set_mesh(tiny_mesh()):
        loss = eqx.filter_eval_shape(lambda m: m.next_token_loss(tokens, weight), model)
    assert loss.shape == ()
