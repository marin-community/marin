# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jaxtyping import PRNGKeyArray

from haliax import Axis

from levanter.data.text.examples import LmExample
from levanter.testing.toy_lm import ToyLmConfig, ToyLmHeadModel


def _toy_example(Batch: Axis, Pos: Axis, Vocab: Axis, *, key: PRNGKeyArray) -> LmExample:
    tokens = jax.random.randint(key, (Batch.size, Pos.size), 0, Vocab.size)
    return LmExample(tokens, jnp.ones_like(tokens, dtype=jnp.float32))


def test_compute_next_token_loss_reduction_returns_scalar():
    Vocab = Axis("vocab", 32)
    cfg = ToyLmConfig(max_seq_len=8, embed_dim=16)
    model = ToyLmHeadModel.init(Vocab, cfg, key=jax.random.PRNGKey(0))

    Batch = Axis("batch", 4)
    Pos = cfg.max_Pos.resize(8)
    example = _toy_example(Batch, Pos, Vocab, key=jax.random.PRNGKey(1))

    loss = model.compute_next_token_loss(example)
    assert loss.shape == ()


def test_compute_next_token_loss_unreduced_matches_token_shape():
    Vocab = Axis("vocab", 32)
    cfg = ToyLmConfig(max_seq_len=8, embed_dim=16)
    model = ToyLmHeadModel.init(Vocab, cfg, key=jax.random.PRNGKey(0))

    Batch = Axis("batch", 4)
    Pos = cfg.max_Pos.resize(8)
    example = _toy_example(Batch, Pos, Vocab, key=jax.random.PRNGKey(1))

    loss = model.compute_next_token_loss(example, reduction=None, reduction_axis=())
    assert loss.shape == example.tokens.shape
    assert jnp.all(loss[:, -1] == 0)


def test_compute_next_token_loss_includes_aux_loss():
    Vocab = Axis("vocab", 32)
    cfg = ToyLmConfig(max_seq_len=8, embed_dim=16)
    model = ToyLmHeadModel.init(Vocab, cfg, key=jax.random.PRNGKey(0))

    Batch = Axis("batch", max(2, len(jax.devices())))
    Pos = cfg.max_Pos.resize(8)
    example = _toy_example(Batch, Pos, Vocab, key=jax.random.PRNGKey(1))

    base = model.compute_next_token_loss(example)
    model_with_aux = eqx.tree_at(lambda m: m.aux_loss, model, jnp.array(0.25, dtype=jnp.float32))
    with_aux = model_with_aux.compute_next_token_loss(example)
    without_aux = model_with_aux.compute_next_token_loss(example, include_aux_loss=False)

    assert pytest.approx(float(base) + 0.25, rel=1e-6, abs=1e-6) == float(with_aux)
    assert pytest.approx(float(base), rel=1e-6, abs=1e-6) == float(without_aux)


def test_compute_next_token_loss_unreduced_excludes_aux_loss():
    Vocab = Axis("vocab", 32)
    cfg = ToyLmConfig(max_seq_len=8, embed_dim=16)
    model = ToyLmHeadModel.init(Vocab, cfg, key=jax.random.PRNGKey(0))
    model_with_aux = eqx.tree_at(lambda m: m.aux_loss, model, jnp.array(0.25, dtype=jnp.float32))

    Batch = Axis("batch", max(2, len(jax.devices())))
    Pos = cfg.max_Pos.resize(8)
    example = _toy_example(Batch, Pos, Vocab, key=jax.random.PRNGKey(1))

    base = model.compute_next_token_loss(example, reduction=None)
    unreduced_with_aux = model_with_aux.compute_next_token_loss(example, reduction=None)

    assert jnp.allclose(unreduced_with_aux, base, rtol=1e-6, atol=1e-6)
    assert jnp.all(unreduced_with_aux[:, -1] == 0)

    with pytest.raises(ValueError, match="include_aux_loss=True requires a reduction"):
        model_with_aux.compute_next_token_loss(example, reduction=None, include_aux_loss=True)
