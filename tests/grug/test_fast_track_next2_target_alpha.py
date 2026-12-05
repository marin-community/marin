# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``next2_target_alpha``: the training loss is ``(1 - alpha) CE_{t+1} + alpha CE_{t+2}`` on the one softmax,
masked at row ends and document boundaries, evals are unchanged, and the train step decays ``alpha`` to 0."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax
from jax.sharding import AxisType, Mesh
from levanter.data.text.examples import GrugLmExample
from levanter.grug.attention import AttentionMask

from experiments.grug.fast_track.model import GrugModelConfig, Transformer
from experiments.grug.fast_track.train import _make_train_step, initial_state

_SEQ = 32
_BATCH = 2
_ALPHA = 0.3


def _config(**overrides) -> GrugModelConfig:
    kwargs = dict(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_shared_experts=1,
        num_experts=8,
        num_experts_per_token=2,
        latent_dim=16,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        local_kv_heads=1,
        global_kv_heads=1,
        head_dim=16,
        max_seq_len=_SEQ,
        sliding_window=_SEQ,
        global_every=2,
        capacity_factor=8.0,
        pooled_transport_capacity_factor=8.0,
        initializer_std=0.5,
    )
    kwargs.update(overrides)
    return GrugModelConfig(**kwargs)


def _mesh() -> Mesh:
    return Mesh(
        np.array(jax.devices()[:1], dtype=object).reshape((1, 1, 1, 1)),
        ("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )


def _dense_mixed_loss(model: Transformer, tokens, weight, mask, segments, alpha):
    """``(1 - alpha) CE_{t+1} + alpha CE_{t+2}`` from the full logits, with only the next-token term where t+2 is past
    the row or in another document, plus the z-loss on the same logits; mean over the next-token weights."""
    hidden, _ = model(tokens, mask=mask)
    logits = (model._head_input(hidden) @ model.output_proj).astype(jnp.float32)
    lse = jax.nn.logsumexp(logits, axis=-1)
    labels1 = jnp.pad(tokens[:, 1:], ((0, 0), (0, 1)))
    labels2 = jnp.pad(tokens[:, 2:], ((0, 0), (0, 2)))
    ce1, ce2 = (lse - jnp.sum(logits * jax.nn.one_hot(y, logits.shape[-1]), axis=-1) for y in (labels1, labels2))
    seq = tokens.shape[1]
    valid = (jnp.arange(seq) < seq - 2) & (segments == jnp.pad(segments[:, 2:], ((0, 0), (0, 2)), constant_values=-1))
    valid = jax.sharding.reshard(valid, jax.typeof(ce1).sharding.spec)
    per_token = jnp.where(valid, (1 - alpha) * ce1 + alpha * ce2, ce1) + 1e-4 * jnp.square(lse)
    return jnp.sum(weight * per_token) / jnp.sum(weight)


def test_loss_mixes_the_t2_target_within_documents_and_evals_are_unchanged():
    cfg = _config(next2_target_alpha=_ALPHA)
    tokens = jax.random.randint(jax.random.key(1), (_BATCH, _SEQ), 0, cfg.vocab_size)
    segments = jnp.stack([jnp.zeros(_SEQ, jnp.int32), (jnp.arange(_SEQ) >= 11).astype(jnp.int32)])
    weight = jnp.ones(tokens.shape, jnp.float32).at[:, -1].set(0.0)
    alpha = jnp.asarray(_ALPHA, jnp.float32)
    with jax.set_mesh(_mesh()):
        model = Transformer.init(cfg, key=jax.random.key(0))
        mask = AttentionMask(is_causal=True, segment_ids=(segments, segments))

        def loss(model, **kwargs):
            return model.next_token_loss(tokens, weight, mask=mask, logsumexp_weight=1e-4, **kwargs)

        def mixed(model):
            return loss(model, train_terms=True, next2_alpha=alpha)

        def reference(model):
            return _dense_mixed_loss(model, tokens, weight, mask, segments, _ALPHA)

        np.testing.assert_allclose(mixed(model), reference(model), rtol=1e-5)
        got = jax.tree.leaves(eqx.filter_grad(mixed)(model))
        want = jax.tree.leaves(eqx.filter_grad(reference)(model))
        for g, w in zip(got, want, strict=True):
            np.testing.assert_allclose(g, w, rtol=1e-4, atol=1e-6)

        # Evals (no train_terms) and a zero weight score the plain next-token loss.
        plain = _dense_mixed_loss(model, tokens, weight, mask, segments, 0.0)
        np.testing.assert_allclose(loss(model, next2_alpha=alpha), plain, rtol=1e-5)
        np.testing.assert_allclose(loss(model, train_terms=True, next2_alpha=jnp.zeros(())), plain, rtol=1e-5)


def test_train_step_decays_alpha_linearly_to_zero():
    cfg = _config(next2_target_alpha=_ALPHA)
    tx = optax.set_to_zero()
    mp = jmp.get_policy("params=float32,compute=float32,output=float32")
    step = eqx.filter_jit(
        _make_train_step(tx, mp, z_loss_weight=1e-4, next2_target_alpha=_ALPHA, next2_target_end_step=4)
    )
    tokens = jax.random.randint(jax.random.key(1), (_BATCH, _SEQ), 0, cfg.vocab_size)
    with jax.set_mesh(_mesh()):
        batch = GrugLmExample(
            tokens=tokens,
            loss_weight=jnp.ones(tokens.shape, jnp.float32),
            attn_mask=AttentionMask(is_causal=True),
        )
        state = initial_state(cfg, optimizer=tx, mp=mp, key=jax.random.key(0))
        alphas = []
        for _ in range(6):
            state, metrics, _ = step(state, batch)
            alphas.append(float(metrics["train/aux/next2_alpha"]))

    np.testing.assert_allclose(alphas, [0.3, 0.225, 0.15, 0.075, 0.0, 0.0], atol=1e-7)
