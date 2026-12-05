# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``mtp3_target_anneal``: the training loss scores the one softmax against tokens t+1, t+2 and t+3 at
weights ``[1, w2, w3]`` normalized over each position's valid targets (row ends and document boundaries drop a
target), evals are unchanged, and the train step anneals t+3's weight to 0 and then t+2's."""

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
_WEIGHTS = (0.5, 0.25)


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


def _dense_mixed_loss(model: Transformer, tokens, weight, mask, segments, weights):
    """``(CE_{t+1} + sum_k w_k CE_{t+k}) / (1 + sum_k w_k)`` over each position's valid targets from the full logits,
    plus the z-loss on the same logits; mean over the next-token weights."""
    hidden, _ = model(tokens, mask=mask)
    logits = (model._head_input(hidden) @ model.output_proj).astype(jnp.float32)
    lse = jax.nn.logsumexp(logits, axis=-1)
    seq = tokens.shape[1]
    sharding = jax.typeof(lse).sharding.spec

    def ce(offset):
        y = jnp.pad(tokens[:, offset:], ((0, 0), (0, offset)))
        return lse - jnp.sum(logits * jax.nn.one_hot(y, logits.shape[-1]), axis=-1)

    num = ce(1)
    den = jnp.ones_like(num)
    for offset, w in zip((2, 3), weights, strict=True):
        shifted = jnp.pad(segments[:, offset:], ((0, 0), (0, offset)), constant_values=-1)
        valid = jax.sharding.reshard((jnp.arange(seq) < seq - offset) & (segments == shifted), sharding)
        num = num + jnp.where(valid, w * ce(offset), 0.0)
        den = den + jnp.where(valid, w, 0.0)
    per_token = num / den + 1e-4 * jnp.square(lse)
    return jnp.sum(weight * per_token) / jnp.sum(weight)


def test_loss_mixes_the_t2_and_t3_targets_within_documents_and_evals_are_unchanged():
    cfg = _config(mtp3_target_anneal=True)
    tokens = jax.random.randint(jax.random.key(1), (_BATCH, _SEQ), 0, cfg.vocab_size)
    # Row 1 has a document boundary at 11, so positions 8-10 lose t+3 and 9-10 also lose t+2.
    segments = jnp.stack([jnp.zeros(_SEQ, jnp.int32), (jnp.arange(_SEQ) >= 11).astype(jnp.int32)])
    weight = jnp.ones(tokens.shape, jnp.float32).at[:, -1].set(0.0)
    with jax.set_mesh(_mesh()):
        model = Transformer.init(cfg, key=jax.random.key(0))
        mask = AttentionMask(is_causal=True, segment_ids=(segments, segments))

        def loss(model, **kwargs):
            return model.next_token_loss(tokens, weight, mask=mask, logsumexp_weight=1e-4, **kwargs)

        def mixed(model):
            return loss(model, train_terms=True, mtp3_weights=jnp.asarray(_WEIGHTS, jnp.float32))

        def reference(model):
            return _dense_mixed_loss(model, tokens, weight, mask, segments, _WEIGHTS)

        np.testing.assert_allclose(mixed(model), reference(model), rtol=1e-5)
        got = jax.tree.leaves(eqx.filter_grad(mixed)(model))
        want = jax.tree.leaves(eqx.filter_grad(reference)(model))
        for g, w in zip(got, want, strict=True):
            np.testing.assert_allclose(g, w, rtol=1e-4, atol=1e-6)

        # Only t+2 left (the second phase) is the same normalized mix without the t+3 term.
        only_t2 = loss(model, train_terms=True, mtp3_weights=jnp.asarray([0.3, 0.0], jnp.float32))
        np.testing.assert_allclose(
            only_t2, _dense_mixed_loss(model, tokens, weight, mask, segments, (0.3, 0.0)), rtol=1e-5
        )

        # Evals (no train_terms) and zero weights score the plain next-token loss.
        plain = _dense_mixed_loss(model, tokens, weight, mask, segments, (0.0, 0.0))
        np.testing.assert_allclose(loss(model, mtp3_weights=jnp.asarray(_WEIGHTS, jnp.float32)), plain, rtol=1e-5)
        np.testing.assert_allclose(loss(model, train_terms=True, mtp3_weights=jnp.zeros((2,))), plain, rtol=1e-5)


def test_train_step_anneals_t3_then_t2_to_zero():
    cfg = _config(mtp3_target_anneal=True)
    tx = optax.set_to_zero()
    mp = jmp.get_policy("params=float32,compute=float32,output=float32")
    step = eqx.filter_jit(_make_train_step(tx, mp, z_loss_weight=1e-4, mtp3_target_phase_steps=2))
    tokens = jax.random.randint(jax.random.key(1), (_BATCH, _SEQ), 0, cfg.vocab_size)
    with jax.set_mesh(_mesh()):
        batch = GrugLmExample(
            tokens=tokens,
            loss_weight=jnp.ones(tokens.shape, jnp.float32),
            attn_mask=AttentionMask(is_causal=True),
        )
        state = initial_state(cfg, optimizer=tx, mp=mp, key=jax.random.key(0))
        weights = []
        for _ in range(6):
            state, metrics, _ = step(state, batch)
            weights.append((float(metrics["train/aux/mtp3_w2"]), float(metrics["train/aux/mtp3_w3"])))

    want = [(0.5, 0.25), (0.5, 0.125), (0.5, 0.0), (0.25, 0.0), (0.0, 0.0), (0.0, 0.0)]
    np.testing.assert_allclose(weights, want, atol=1e-7)
