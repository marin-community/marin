# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``bigram_sparse_rows``: a hashed (previous, current) token-pair table read as an extra AttnRes
source and trained by the train step's sparse row Adam (``sparse_bigram``), never by optax."""

import dataclasses
import itertools
import os
import subprocess
import sys
import textwrap

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax
from jax.sharding import AxisType, Mesh
from levanter.callbacks.watch import WatchConfig
from levanter.data.text.examples import GrugLmExample
from levanter.grug.attention import AttentionMask
from levanter.trainer import TrainerConfig

from experiments.grug.fast_track.model import GrugModelConfig
from experiments.grug.fast_track.optimizer import GrugMoeMuonHConfig
from experiments.grug.fast_track.sparse_bigram import (
    BIGRAM_UPDATE_EVERY,
    BIGRAM_UPDATE_STEP_MISMATCH,
    SparseBigramUpdate,
    apply_row_adam,
    bigram_hash_ids,
    is_bigram_update_step,
)
from experiments.grug.fast_track.train import (
    GrugRunConfig,
    GrugTrainerConfig,
    _build_train_steps,
    _compile_train_steps,
    _flat_train_step,
    _make_train_step,
    _train_step_at,
    initial_state,
)

_SEQ = 32
_BATCH = 2
_ROWS = 256
_LR = 0.1
_BETA2 = 0.95
_EPS = 1e-8
_MP = jmp.get_policy("params=float32,compute=bfloat16,output=bfloat16")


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


def _run_config(**model_settings) -> GrugRunConfig:
    return GrugRunConfig(
        model=dataclasses.replace(_config(), **model_settings),
        data=None,
        resources=None,
        optimizer=GrugMoeMuonHConfig(),
        trainer=GrugTrainerConfig(
            trainer=TrainerConfig(
                num_train_steps=100,
                train_batch_size=_BATCH,
                mp=_MP,
                watch=WatchConfig(interval=0),
                use_explicit_mesh_axes=True,
            )
        ),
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


def test_steps_chosen_by_the_host_step_match_the_traced_choice_from_a_step_inside_a_group():
    traced_config = _run_config()
    host_config = _run_config(bigram_sparse_host_update=True)
    cfg = traced_config.model
    optimizer = optax.sgd(1e-2)
    segment_ids = jnp.asarray(np.repeat([0, 1], [_SEQ // 2, _SEQ // 2])[None].repeat(_BATCH, 0), jnp.int32)
    updates = 3

    def batch_at(i: int) -> GrugLmExample:
        tokens = jax.random.randint(jax.random.key(100 + i), (_BATCH, _SEQ), 0, cfg.vocab_size)
        return GrugLmExample(
            tokens=tokens,
            loss_weight=jnp.ones(tokens.shape, jnp.float32),
            attn_mask=AttentionMask(is_causal=True, segment_ids=(segment_ids, segment_ids)),
        )

    def flat_steps(config: GrugRunConfig, treedef) -> dict:
        return {key: _flat_train_step(fn, treedef) for key, fn in _build_train_steps(config, optimizer).items()}

    start = BIGRAM_UPDATE_EVERY + 1
    with jax.set_mesh(_mesh()):
        state = initial_state(cfg, optimizer=optimizer, mp=_MP, key=jax.random.key(0), batch_shape=(_BATCH, _SEQ))
        leaves, treedef = jax.tree.flatten(state)
        traced = flat_steps(traced_config, treedef)
        assert list(traced) == [False]
        for i in range(start):
            leaves, _, _ = _train_step_at(traced, i)(leaves, batch_at(i))
        resumed = [np.asarray(leaf) for leaf in leaves]
        shardings = [leaf.sharding for leaf in leaves]
        table_index = [np.shape(leaf) == (_ROWS, cfg.hidden_dim) for leaf in resumed].index(True)
        want = []
        for i in range(start, start + updates * BIGRAM_UPDATE_EVERY):
            leaves, metrics, _ = _train_step_at(traced, i)(leaves, batch_at(i))
            assert BIGRAM_UPDATE_STEP_MISMATCH not in metrics
            want.append(([np.asarray(leaf) for leaf in leaves], float(metrics["train/loss"])))

        leaves = [jax.device_put(leaf, sharding) for leaf, sharding in zip(resumed, shardings, strict=True)]
        host_step = int(jax.tree.unflatten(treedef, leaves).step)
        assert host_step == start
        steps = flat_steps(host_config, treedef)
        assert list(steps) == [False, True]
        steps = _compile_train_steps(steps, leaves, batch_at(host_step))
        chosen = []
        table = resumed[table_index]
        tables_moved = []
        for want_leaves, want_loss in want:
            step = _train_step_at(steps, host_step)
            chosen.append(step is steps[True])
            leaves, metrics, _ = step(leaves, batch_at(host_step))
            host_step += 1
            assert float(metrics["train/loss"]) == want_loss
            assert int(metrics[BIGRAM_UPDATE_STEP_MISMATCH]) == 0
            for got, expected in zip(leaves, want_leaves, strict=True):
                assert got.dtype == expected.dtype
                np.testing.assert_array_equal(np.asarray(got), expected)
            tables_moved.append(bool((want_leaves[table_index] != table).any()))
            table = want_leaves[table_index]
        # A step that is not the one the state's step count calls for says so.
        wrong_step = steps[not is_bigram_update_step(host_step)]
        _, metrics, _ = wrong_step(leaves, batch_at(host_step))
        assert int(metrics[BIGRAM_UPDATE_STEP_MISMATCH]) == 1

    assert chosen == [is_bigram_update_step(start + i) for i in range(len(chosen))]
    assert sum(chosen) == updates
    # The table moves on the update steps and on no other.
    assert tables_moved == chosen


_FOUR_DEVICE_SCRIPT = """
import itertools

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard

from experiments.grug.fast_track.sparse_bigram import (
    BIGRAM_UPDATE_EVERY,
    SparseBigramUpdate,
    bigram_hash_ids,
    init_sparse_bigram_state,
    is_bigram_update_step,
    sparse_bigram_step,
)

ROWS, BATCH, SEQ, DIM, DEVICES = 64, 8, 16, 8, 4
UPDATES = 3
STEPS = UPDATES * BIGRAM_UPDATE_EVERY + 2
RESUME_AT = BIGRAM_UPDATE_EVERY + 2  # inside a group, with gradients of two steps stored


def inputs(i):
    # Few distinct tokens, so most rows are read many times and on several devices; odd steps read only two
    # tokens' rows, so some rows are read in only some steps of a group. Each sequence holds two documents.
    tokens = jax.random.randint(jax.random.key(i), (BATCH, SEQ), 0, 2 if i % 2 else 12)
    segments = jnp.asarray(np.repeat([0, 1], SEQ // 2)[None].repeat(BATCH, 0), jnp.int32)
    grads = jax.random.normal(jax.random.key(1000 + i), (BATCH, SEQ, DIM))
    return bigram_hash_ids(tokens, segments, ROWS), grads


def train(host, resume):
    update = SparseBigramUpdate(learning_rate=lambda step: jnp.float32(0.1), beta2=0.95, epsilon=1e-8)
    steps = {
        apply: jax.jit(lambda t, s, n, i, g, apply=apply: sparse_bigram_step(t, s, n, i, g, update, apply))
        for apply in ((False, True) if host else (None,))
    }
    table = (jax.random.normal(jax.random.key(7), (ROWS, DIM)) * 0.5).astype(jnp.bfloat16)
    carry = (reshard(table, P(None, None)), init_sparse_bigram_state(ROWS, BATCH, SEQ, DIM, "data"))
    for n in range(STEPS):
        if resume and n == RESUME_AT:
            leaves, treedef = jax.tree.flatten(carry)
            saved = [(np.asarray(leaf), leaf.sharding) for leaf in leaves]
            carry = jax.tree.unflatten(treedef, [jax.device_put(value, sharding) for value, sharding in saved])
        ids, grads = inputs(n)
        step = steps[is_bigram_update_step(n) if host else None]
        carry = step(*carry, jnp.int32(n), reshard(ids, P("data", None)), reshard(grads, P("data", None, None)))
    table, state = carry
    return np.asarray(table, np.float32), np.asarray(state.second_moment), np.asarray(state.count)


assert len(jax.devices()) >= DEVICES
with jax.set_mesh(jax.make_mesh((DEVICES,), ("data",), axis_types=(AxisType.Explicit,))):
    want = train(host=False, resume=False)
    # Some rows took every update, some fewer, some none.
    assert set(want[2]) == set(range(UPDATES + 1))
    # Where the update is placed (traced from the step, or by the host) and a save and restore inside a group
    # change nothing.
    for host, resume in itertools.product((False, True), (False, True)):
        for got, expected in zip(train(host, resume), want, strict=True):
            np.testing.assert_array_equal(got, expected)
"""


def test_the_host_placed_update_matches_the_traced_one_across_four_devices_and_a_restore_inside_a_group():
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_FOUR_DEVICE_SCRIPT)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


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
