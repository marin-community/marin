# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``char_class_target_offset``: the first-character classes of the vocabulary, and the training-only class
head's cross-entropy on token t+1 or t+2 (masked at row ends and, for t+2, document boundaries)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh
from levanter.grug.attention import AttentionMask

from experiments.grug.fast_track.char_classes import NUM_CHAR_CLASSES, char_class, char_class_table
from experiments.grug.fast_track.model import CHAR_CLASS_LOSS_WEIGHT, GrugModelConfig, Transformer
from experiments.grug.fast_track.optimizer import GrugMoeMuonHConfig
from experiments.grug.fast_track.spelling_bytes import stored_surfaces

_SEQ = 32
_BATCH = 2
_VOCAB = 64


def test_classes_split_on_a_leading_space_and_the_first_byte_after_it():
    assert char_class(b" the") == 256 + ord("t")
    assert char_class(b"the") == ord("t")
    assert char_class(b" ") == ord(" ")
    assert char_class(b"  ") == 256 + ord(" ")
    assert char_class(b"") == 0
    surfaces = stored_surfaces()
    table = char_class_table(len(surfaces))
    assert table.min() >= 0 and table.max() < NUM_CHAR_CLASSES
    # A word and its space-prefixed form land in different classes, as do different first letters.
    assert len({int(c) for c in table}) > 100


def _config(offset: int) -> GrugModelConfig:
    return GrugModelConfig(
        vocab_size=_VOCAB,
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
        char_class_target_offset=offset,
    )


def _mesh() -> Mesh:
    return Mesh(
        np.array(jax.devices()[:1], dtype=object).reshape((1, 1, 1, 1)),
        ("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )


def _dense_class_ce(model: Transformer, tokens, weight, mask, segments, offset):
    hidden, _ = model(tokens, mask=mask)
    logits = (model._head_input(hidden) @ model.char_class_w).astype(jnp.float32)
    classes = jnp.asarray(char_class_table(_VOCAB))[jnp.pad(tokens[:, offset:], ((0, 0), (0, offset)))]
    ce = jax.nn.logsumexp(logits, -1) - jnp.sum(logits * jax.nn.one_hot(classes, NUM_CHAR_CLASSES), -1)
    valid = jnp.broadcast_to(jnp.arange(_SEQ) < _SEQ - offset, tokens.shape)
    if offset > 1:
        valid = valid & (segments == jnp.pad(segments[:, offset:], ((0, 0), (0, offset)), constant_values=-1))
    w = jnp.where(jax.sharding.reshard(valid, jax.typeof(ce).sharding.spec), weight, 0.0)
    return jnp.sum(w * ce) / jnp.sum(w)


@pytest.mark.parametrize("offset", [1, 2])
def test_class_head_adds_its_weighted_cross_entropy_to_training_only(offset):
    tokens = jax.random.randint(jax.random.key(1), (_BATCH, _SEQ), 0, _VOCAB)
    segments = jnp.stack([jnp.zeros(_SEQ, jnp.int32), (jnp.arange(_SEQ) >= 11).astype(jnp.int32)])
    weight = jnp.ones(tokens.shape, jnp.float32).at[:, -1].set(0.0)
    with jax.set_mesh(_mesh()):
        model = Transformer.init(_config(offset), key=jax.random.key(0))
        model = eqx.tree_at(
            lambda m: m.char_class_w, model, 0.1 * jax.random.normal(jax.random.key(2), model.char_class_w.shape)
        )
        mask = AttentionMask(is_causal=True, segment_ids=(segments, segments))

        def loss(m, train_terms):
            return m.next_token_loss(tokens, weight, mask=mask, logsumexp_weight=1e-4, train_terms=train_terms)

        plain = loss(model, False)
        trained, grads = eqx.filter_value_and_grad(lambda m: loss(m, True))(model)
        expected = plain + CHAR_CLASS_LOSS_WEIGHT * _dense_class_ce(model, tokens, weight, mask, segments, offset)
        opt_mask = GrugMoeMuonHConfig().create_mask(model)

    np.testing.assert_allclose(trained, expected, rtol=1e-5)
    assert float(jnp.linalg.norm(grads.char_class_w)) > 0
    assert opt_mask.char_class_w == "adam"
