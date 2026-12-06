# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``layer_widths``: uniform widths reproduce the plain model, and a bowtie model gives each layer its
own width (heads, MoE latent and expert widths scaled), routes its extra stacks' KDA leaves like ``kda_blocks``, and
trains."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from experiments.belay.model_probe import HIDDEN, SEQ, tiny_config, tiny_mesh
from experiments.grug.fast_track.heuristic import MoeHeuristic
from experiments.grug.fast_track.model import KimiDeltaAttention, Transformer, forward_flops_per_token
from experiments.grug.fast_track.train import _apply_qb_betas

# The probe's tiny model has 4 layers: KDA at 0 and 2, MLA at 1 and 3.
BOWTIE = (HIDDEN, HIDDEN // 2, HIDDEN // 2, HIDDEN)


def _widths(widths) -> str:
    return "/".join(str(w) for w in widths)


def _tokens(vocab: int) -> jax.Array:
    return jax.random.randint(jax.random.key(1), (2, SEQ), 0, vocab)


def test_uniform_widths_match_the_plain_model():
    plain_config = tiny_config()
    config = dataclasses.replace(plain_config, layer_widths=_widths([HIDDEN] * plain_config.num_layers))
    with jax.set_mesh(tiny_mesh()):
        tokens = _tokens(config.vocab_size)
        forward = eqx.filter_jit(lambda m, t: m(t)[0])
        got = forward(Transformer.init(config, key=jax.random.key(0)), tokens)
        want = forward(Transformer.init(plain_config, key=jax.random.key(0)), tokens)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_bowtie_layers_take_their_own_widths_and_train():
    plain_config = tiny_config()
    config = dataclasses.replace(plain_config, layer_widths=_widths(BOWTIE))
    head_dim = config.inferred_head_dim
    with jax.set_mesh(tiny_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        plain = Transformer.init(plain_config, key=jax.random.key(0))
        tokens = _tokens(config.vocab_size)
        weight = jnp.ones(tokens.shape, jnp.float32)
        loss, grads = eqx.filter_jit(eqx.filter_value_and_grad(lambda m: m.next_token_loss(tokens, weight)))(model)
        layers, grad_layers = model.layers(), grads.layers()

    assert model.token_embed.shape == (config.vocab_size, HIDDEN)
    assert model.output_proj.shape == (HIDDEN, config.vocab_size)
    assert sorted(i for indices in model.stack_layer_indices() for i in indices) == list(range(config.num_layers))
    for width, layer, grad in zip(BOWTIE, layers, grad_layers, strict=True):
        scale = width / plain_config.hidden_dim
        heads = round(plain_config.num_heads * scale)
        assert layer.rms_attn.weight.shape == (width,)
        assert layer.attn_res_query_attn.shape == (HIDDEN,)
        assert layer.attn.w_q.shape == (width, heads * head_dim)
        assert layer.attn.w_o.shape == (heads * head_dim, width)
        if isinstance(layer.attn, KimiDeltaAttention):
            assert layer.attn.a_log.shape == (heads,)
        assert layer.mlp.router.shape == (width, config.num_experts)
        assert layer.mlp.w_latent_down.shape == (width, round(plain_config.latent_dim * scale))
        assert layer.mlp.expert_mlp.w_down.shape[-1] == round(plain_config.latent_dim * scale)
        assert layer.shared[0].w_up.shape == (width, round(plain_config.shared_expert_intermediate_dim * scale))
        for leaf in jax.tree.leaves(eqx.filter(grad, eqx.is_array)):
            assert np.all(np.isfinite(np.asarray(leaf)))
        assert float(jnp.abs(grad.attn.w_q).max()) > 0
        assert float(jnp.abs(grad.mlp.expert_mlp.w_down).max()) > 0
    assert np.isfinite(float(loss))
    # The narrow middle layers cost less than the plain model's.
    assert forward_flops_per_token(model) < forward_flops_per_token(plain)

    optimizer = MoeHeuristic().build_optimizer_config(
        num_train_steps=100, batch_size=8, hidden_dim=config.hidden_dim, seq_len=SEQ
    )
    mask = optimizer.create_mask(eqx.filter(model, eqx.is_array))
    labels = {jax.tree_util.keystr(path): label for path, label in jax.tree_util.tree_flatten_with_path(mask)[0]}
    for leaf, label in (("w_a_down", "kda_decay"), ("dt_bias", "kda_decay"), ("w_beta", "kda_beta"), ("w_q", "muonh")):
        routed = {name: got for name, got in labels.items() if "kda_width_blocks" in name and name.endswith(leaf)}
        assert routed and set(routed.values()) == {label}, (leaf, routed)


def test_the_plain_model_takes_qb_betas_in_the_train_step():
    """The train step sets every stack's router bias through ``layer_stacks``; without ``layer_widths`` the width
    stacks are empty, which must not break it (it crashed belay-X0298v1-control at step 1)."""
    config = tiny_config()
    with jax.set_mesh(tiny_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        betas = jnp.ones((config.num_layers, config.num_experts), jnp.float32)
        updated = _apply_qb_betas(model, betas)
    assert jnp.allclose(updated.stacked_blocks.stacked.mlp.router_bias, 0.0)
