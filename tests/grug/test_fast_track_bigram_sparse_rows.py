# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``bigram_sparse_rows``: a hashed (previous, current) token-pair table read as an extra AttnRes
source and trained by the train step's sparse row Adam (``sparse_bigram``), never by optax."""

import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax
from jax.sharding import AxisType, Mesh
from levanter.data.text.examples import GrugLmExample
from levanter.grug.attention import AttentionMask

from experiments.grug.fast_track.model import GrugModelConfig
from experiments.grug.fast_track.optimizer import GrugMoeMuonHConfig
from experiments.grug.fast_track.sparse_bigram import (
    BIGRAM_UPDATE_EVERY,
    SparseBigramUpdate,
    apply_row_adam,
    bigram_hash_ids,
)
from experiments.grug.fast_track.train import _make_train_step, initial_state

_SEQ = 32
_BATCH = 2
_ROWS = 256
_LR = 0.1
_BETA2 = 0.95
_EPS = 1e-8


def _config() -> GrugModelConfig:
    return GrugModelConfig(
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
        attn_res=True,
        bigram_sparse_rows=_ROWS,
    )


def _mesh() -> Mesh:
    return Mesh(
        np.array(jax.devices()[:1], dtype=object).reshape((1, 1, 1, 1)),
        ("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )


def _reference_row_adam(table, v, count, ids, grads):
    """Numpy lazy Adam (beta1 = 0) on the summed gradient of each row in ``ids``."""
    table, v, count = table.copy(), v.copy(), count.copy()
    summed = {}
    for i, g in zip(ids, grads, strict=True):
        summed[int(i)] = summed.get(int(i), 0.0) + g
    for row, g in summed.items():
        count[row] += 1
        v[row] = _BETA2 * v[row] + (1 - _BETA2) * np.mean(g * g)
        v_hat = v[row] / (1 - _BETA2 ** count[row])
        table[row] -= _LR * g / (np.sqrt(v_hat) + _EPS)
    return table, v, count


def test_bigram_ids_read_the_previous_token_within_a_document():
    tokens = jnp.array([[5, 7, 7, 9, 5, 7]])
    segments = jnp.array([[0, 0, 0, 0, 1, 1]])
    ids = np.asarray(bigram_hash_ids(tokens, segments, _ROWS))

    assert ((ids >= 0) & (ids < _ROWS)).all()
    # (5, 7) at positions 1 and 5; the document starts (positions 0 and 4) both read the sentinel before 5.
    assert ids[0, 1] == ids[0, 5]
    assert ids[0, 0] == ids[0, 4]
    assert ids[0, 1] != ids[0, 2]


def test_row_adam_sums_duplicate_rows_and_bias_corrects_each_row_by_its_own_count():
    rng = np.random.default_rng(0)
    table = rng.normal(size=(8, 4)).astype(np.float32)
    v = np.zeros(8, np.float32)
    count = np.zeros(8, np.int32)
    with jax.set_mesh(_mesh()):
        state = (jnp.asarray(table), jnp.asarray(v), jnp.asarray(count))
        want = (table, v, count)
        # Row 3 repeats within a call and again in the second call; rows 0, 2, 4, 6, 7 are never touched.
        for ids in (np.array([3, 1, 3, 5]), np.array([3, 3, 3, 5])):
            grads = rng.normal(size=(len(ids), 4)).astype(np.float32)
            state = apply_row_adam(*state, jnp.asarray(ids), jnp.asarray(grads), jnp.float32(_LR), _BETA2, _EPS)
            want = _reference_row_adam(*want, ids, grads)

    for got, expected in zip(state, want, strict=True):
        np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(state[2]), [0, 1, 0, 2, 0, 2, 0, 0])


def test_train_step_updates_only_the_touched_rows_once_every_few_steps():
    cfg = _config()
    tx = optax.set_to_zero()
    mp = jmp.get_policy("params=float32,compute=float32,output=float32")
    update = SparseBigramUpdate(learning_rate=lambda step: jnp.float32(_LR), beta2=_BETA2, epsilon=_EPS)
    step = eqx.filter_jit(_make_train_step(tx, mp, z_loss_weight=1e-4, sparse_bigram=update))
    tokens = jax.random.randint(jax.random.key(1), (_BATCH, _SEQ), 0, cfg.vocab_size)
    segment_ids = jnp.asarray(np.repeat([0, 1], [_SEQ // 2, _SEQ // 2])[None].repeat(_BATCH, 0), jnp.int32)
    with jax.set_mesh(_mesh()):
        batch = GrugLmExample(
            tokens=tokens,
            loss_weight=jnp.ones(tokens.shape, jnp.float32),
            attn_mask=AttentionMask(is_causal=True, segment_ids=(segment_ids, segment_ids)),
        )
        state = initial_state(cfg, optimizer=tx, mp=mp, key=jax.random.key(0), batch_shape=(_BATCH, _SEQ))
        assert state.params.bigram_embed.dtype == jnp.bfloat16
        tables = [np.asarray(state.params.bigram_embed, np.float32)]
        for i in range(BIGRAM_UPDATE_EVERY + 1):
            state, metrics, _ = step(state, batch)
            assert np.isfinite(float(metrics["train/loss"]))
            tables.append(np.asarray(state.params.bigram_embed, np.float32))
            if i == BIGRAM_UPDATE_EVERY - 1:
                # The buffer the update step applied, before the next step overwrites its first slot.
                pending_ids = np.asarray(state.sparse_bigram.pending_ids).reshape(-1)
                pending_grads = np.asarray(state.sparse_bigram.pending_grads).reshape(len(pending_ids), -1)
        ids = np.asarray(bigram_hash_ids(tokens, segment_ids, _ROWS))
        count = np.asarray(state.sparse_bigram.count)

    # The steps before the last of each group of BIGRAM_UPDATE_EVERY buffer; the last applies the buffer.
    for before, after in itertools.pairwise(tables[:BIGRAM_UPDATE_EVERY]):
        np.testing.assert_array_equal(after, before)
    np.testing.assert_array_equal(tables[-1], tables[-2])
    touched = np.zeros(_ROWS, bool)
    touched[ids.ravel()] = True
    moved = np.abs(tables[BIGRAM_UPDATE_EVERY] - tables[0]).max(axis=-1) > 0
    np.testing.assert_array_equal(moved, touched)
    np.testing.assert_array_equal(count, touched.astype(np.int32))

    # The applied update is the summed row Adam step of the buffered gradients (up to the bf16 table's rounding).
    assert np.abs(pending_grads).max() > 0
    np.testing.assert_array_equal(np.sort(pending_ids[: ids.size]), np.sort(ids.ravel()))
    want, _, _ = _reference_row_adam(
        tables[0], np.zeros(_ROWS, np.float32), np.zeros(_ROWS, np.int32), pending_ids, pending_grads
    )
    np.testing.assert_allclose(tables[BIGRAM_UPDATE_EVERY], want, atol=2e-2)


def test_the_optimizer_leaves_the_table_to_the_train_step():
    with jax.set_mesh(_mesh()):
        state = initial_state(
            _config(),
            optimizer=optax.set_to_zero(),
            mp=jmp.get_policy("params=float32,compute=float32,output=float32"),
            key=jax.random.key(0),
            batch_shape=(1, 8),
        )
    labels = GrugMoeMuonHConfig().create_mask(eqx.filter(state.params, eqx.is_array))
    assert labels.bigram_embed == "bigram_sparse"
    assert labels.bigram_norm.weight == "adam"
