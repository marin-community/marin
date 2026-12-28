# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import itertools
import math
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src import config as jax_config
from jax.sharding import AbstractMesh, AxisType, Mesh, NamedSharding, PartitionSpec as P, use_abstract_mesh

import levanter.grug.attention._fa4_cute as fa4_cute
import levanter.grug.attention._fa4_cute_backend as fa4_cute_backend
from levanter.grug.attention import (
    AttentionMask,
    ContextAttentionLayout,
    GrugAttentionImplementation,
    attention,
    gpu_fa4_cute_attention,
    reference_attention,
)
from levanter.grug.attention._fa4_cute import _simple_causal_lower_bounds, fa4_cute_segment_bounds
from levanter.grug.attention._fa4_cute_config import (
    SM100_GQA_RATIOS,
    SM100_HEAD_DIM,
    flash4_cute_kernel_config,
    sm100_flash4_cute_kernel_config,
)
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_test_devices
from levanter.testing.fa4 import dense_fa4_forward


class _reset_abstract_mesh:
    def __enter__(self):
        self._prev = jax_config.abstract_mesh_context_manager.swap_local(jax_config.config_ext.unset)
        return self

    def __exit__(self, exc_type, exc, tb):
        jax_config.abstract_mesh_context_manager.set_local(self._prev)
        return False


def _make_qkv(*, batch: int = 2, q_len: int = 6, k_len: int = 6, q_heads: int = 4, kv_heads: int = 2):
    key = jax.random.PRNGKey(0)
    q_key, k_key, v_key = jax.random.split(key, 3)
    q = jax.random.normal(q_key, (batch, q_len, q_heads, 8), dtype=jnp.float32)
    k = jax.random.normal(k_key, (batch, k_len, kv_heads, 8), dtype=jnp.float32)
    v = jax.random.normal(v_key, (batch, k_len, kv_heads, 8), dtype=jnp.float32)
    return q, k, v


def test_packed_segment_backward_block_sparse_indices_split_full_blocks():
    segment_ids = jnp.zeros((1, 8), dtype=jnp.int32)
    lower_bounds, valid = fa4_cute._packed_segment_causal_lower_bounds(
        segment_ids,
        batch_size=1,
        seq_len=8,
        sliding_window=None,
    )

    sparse_metadata = fa4_cute_backend._packed_segment_backward_block_sparse_indices_with_full(
        lower_bounds,
        valid,
        key_sequence_length=8,
        q_offset=jnp.zeros((1,), dtype=jnp.int32),
        tile_m=2,
        tile_n=2,
    )

    np.testing.assert_array_equal(sparse_metadata.partial_block_cnt, jnp.array([[[1, 1, 1, 1]]], dtype=jnp.int32))
    np.testing.assert_array_equal(
        sparse_metadata.partial_block_idx,
        jnp.array([[[[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0]]]], dtype=jnp.int32),
    )
    np.testing.assert_array_equal(sparse_metadata.full_block_cnt, jnp.array([[[3, 2, 1, 0]]], dtype=jnp.int32))
    np.testing.assert_array_equal(
        sparse_metadata.full_block_idx,
        jnp.array([[[[1, 2, 3, 0], [2, 3, 0, 0], [3, 0, 0, 0], [0, 0, 0, 0]]]], dtype=jnp.int32),
    )


@pytest.mark.parametrize("query_offset", [0, 4])
def test_packed_segment_backward_blocks_cover_offset_queries(query_offset):
    # Two documents cross a query-tile boundary; the last token is padding.
    ids = np.array([0, 0, 0, 1, 1, 1, 1, -1])
    query_ids = ids[query_offset : query_offset + 4]
    bounds = np.array([[0 if segment == 0 else 3 for segment in query_ids]], dtype=np.int32)
    metadata = fa4_cute_backend._packed_segment_backward_block_sparse_indices_with_full(
        jnp.asarray(bounds),
        jnp.asarray(query_ids[None, :] >= 0),
        key_sequence_length=len(ids),
        q_offset=jnp.array([query_offset], dtype=jnp.int32),
        tile_m=2,
        tile_n=2,
    )
    fa4_cute_backend._validate_backward_block_sparse_metadata(
        jax.ShapeDtypeStruct((1, 4, 8, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 8, 2, 128), jnp.bfloat16),
        metadata.partial_block_cnt,
        metadata.partial_block_idx,
        tile_m=2,
        tile_n=2,
    )
    for key_block in range(4):
        partial = set(
            np.asarray(metadata.partial_block_idx)[0, 0, key_block, : int(metadata.partial_block_cnt[0, 0, key_block])]
        )
        full = set(
            np.asarray(metadata.full_block_idx)[0, 0, key_block, : int(metadata.full_block_cnt[0, 0, key_block])]
        )
        assert partial.isdisjoint(full)
        for query_block in range(2):
            allowed = [
                ids[q] >= 0 and ids[q] == ids[k] and k <= q
                for q in range(query_offset + 2 * query_block, query_offset + 2 * query_block + 2)
                for k in range(2 * key_block, 2 * key_block + 2)
            ]
            assert (query_block in full) == all(allowed)
            assert (query_block in partial) == (any(allowed) and not all(allowed))


@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize("tile", [(2, 4), (4, 2), (4, 4)])
@pytest.mark.parametrize("window", [None, 3])
@pytest.mark.parametrize("query_slice", [(0, 11), (0, 5), (3, 8), (7, 11)])
def test_packed_sparse_blocks_match_dense_mask(direction, tile, window, query_slice):
    ids = np.array([[-1, 0, 0, 0, 0, 0, 1, 1, 1, 1, -1], [-1] * 11], dtype=np.int32)
    lower, valid = fa4_cute._packed_segment_causal_lower_bounds(
        jnp.asarray(ids), batch_size=2, seq_len=11, sliding_window=window
    )
    build = (
        fa4_cute_backend._packed_segment_forward_block_sparse_indices_with_full
        if direction == "forward"
        else fa4_cute_backend._packed_segment_backward_block_sparse_indices_with_full
    )
    tile_m, tile_n = tile
    start, stop = query_slice
    sparse = build(
        lower[:, start:stop],
        valid[:, start:stop],
        key_sequence_length=ids.shape[1],
        q_offset=jnp.array([start], dtype=jnp.int32),
        tile_m=tile_m,
        tile_n=tile_n,
    )
    query = np.arange(ids.shape[1])[:, None]
    key = np.arange(ids.shape[1])[None, :]
    dense = (ids[:, :, None] == ids[:, None, :]) & (ids[:, :, None] >= 0) & (key <= query)
    if window is not None:
        dense &= key >= query - window + 1
    dense = dense[:, start:stop, :]
    query_blocks = (stop - start + tile_m - 1) // tile_m
    key_blocks = (ids.shape[1] + tile_n - 1) // tile_n
    partial = np.zeros((2, key_blocks, query_blocks), dtype=bool)
    full = np.zeros_like(partial)
    for batch in range(2):
        for q_block in range(query_blocks):
            for k_block in range(key_blocks):
                block = dense[
                    batch, q_block * tile_m : (q_block + 1) * tile_m, k_block * tile_n : (k_block + 1) * tile_n
                ]
                full[batch, k_block, q_block] = block.shape[0] == tile_m and block.all()
                partial[batch, k_block, q_block] = block.any() and not full[batch, k_block, q_block]
    if direction == "forward":
        partial, full = partial.swapaxes(1, 2), full.swapaxes(1, 2)
    for expected, counts, indices in (
        (partial, sparse.partial_block_cnt, sparse.partial_block_idx),
        (full, sparse.full_block_cnt, sparse.full_block_idx),
    ):
        counts, indices = np.asarray(counts), np.asarray(indices)
        for batch in range(2):
            for block in range(expected.shape[1]):
                np.testing.assert_array_equal(
                    indices[batch, 0, block, : counts[batch, 0, block]],
                    np.flatnonzero(expected[batch, block]),
                )


@pytest.mark.parametrize("window", [None, 384])
def test_sm100_dq_locks_follow_packed_contributors_across_context_shards(window):
    tile = 128
    shard_length = 512
    ids = np.array([[-1] * 7 + [1] * 760 + [2] * 748 + [-1] * 21, [-1] * 1536], dtype=np.int32)
    lower, valid = fa4_cute._packed_segment_causal_lower_bounds(
        jnp.asarray(ids), batch_size=len(ids), seq_len=ids.shape[1], sliding_window=window
    )

    @jax.jit
    def locks(bounds, mask, offset):
        sparse = fa4_cute_backend._packed_segment_backward_block_sparse_indices_with_full(
            bounds,
            mask,
            key_sequence_length=ids.shape[1],
            q_offset=offset,
            tile_m=tile,
            tile_n=tile,
            deterministic=True,
        )
        return (
            (sparse.partial_block_cnt, sparse.partial_block_idx, sparse.dq_write_order[0]),
            (sparse.full_block_cnt, sparse.full_block_idx, sparse.dq_write_order[1]),
        )

    for start in range(0, ids.shape[1], shard_length):
        shard = slice(start, start + shard_length)
        lists = jax.device_get(locks(lower[:, shard], valid[:, shard], jnp.array([start], dtype=jnp.int32)))
        # Independently enumerate token-level visibility, then visit only
        # contributing key tiles in the scheduler's order for each query tile.
        query = np.arange(start, start + shard_length)[:, None]
        key = np.arange(ids.shape[1])[None, :]
        visible = (ids[:, shard, None] == ids[:, None, :]) & (ids[:, shard, None] >= 0) & (key <= query)
        if window is not None:
            visible &= key >= query - window + 1
        contributors = visible.reshape(len(ids), shard_length // tile, tile, -1, tile).any(axis=(2, 4))
        for batch, row in enumerate(contributors):
            for m, keys in enumerate(row):
                expected = [(n, rank) for rank, n in enumerate(np.flatnonzero(keys))]
                actual = []
                for count, indices, order in lists:
                    for n, size in enumerate(count[batch, 0]):
                        for slot in np.flatnonzero(indices[batch, 0, n, :size] == m):
                            actual.append((n, order[batch, 0, n, slot]))
                assert sorted(actual) == expected


def test_packed_segment_causal_lower_bounds_carry_next_valid_bound_through_padding():
    segment_ids = jnp.array([[-1, -1, 7, 7, 8, 8, -1]], dtype=jnp.int32)

    lower_bounds, valid = fa4_cute._packed_segment_causal_lower_bounds(
        segment_ids,
        batch_size=1,
        seq_len=7,
        sliding_window=None,
    )

    np.testing.assert_array_equal(lower_bounds, jnp.array([[2, 2, 2, 2, 4, 4, 7]], dtype=jnp.int32))
    np.testing.assert_array_equal(valid, jnp.array([[False, False, True, True, True, True, False]]))


def test_fa4_frontend_rejects_mismatched_q_kv_segment_ids():
    if jax.default_backend() != "gpu":
        pytest.skip("FA4/CuTe validation requires a GPU backend.")
    q, k, v = _make_qkv(batch=1, q_len=4, k_len=4, q_heads=2, kv_heads=1)
    q = q.astype(jnp.bfloat16)
    k = k.astype(jnp.bfloat16)
    v = v.astype(jnp.bfloat16)
    q_segment_ids = jnp.array([[1, 1, 2, 2]], dtype=jnp.int32)
    kv_segment_ids = jnp.array([[1, 1, 3, 3]], dtype=jnp.int32)
    mask = AttentionMask.causal().with_segment_ids(q_segment_ids, kv_segment_ids)

    with pytest.raises(Exception, match="requires matching q/kv segment_ids"):
        jax.block_until_ready(gpu_fa4_cute_attention(q, k, v, mask))


def test_simple_causal_lower_bounds_match_sliding_window_semantics():
    lower_bounds, valid = _simple_causal_lower_bounds(batch_size=2, seq_len=6, sliding_window=3)

    np.testing.assert_array_equal(
        lower_bounds,
        np.array(
            [
                [0, 0, 0, 1, 2, 3],
                [0, 0, 0, 1, 2, 3],
            ],
            dtype=np.int32,
        ),
    )
    np.testing.assert_array_equal(valid, np.ones((2, 6), dtype=np.bool_))


def test_simple_causal_lower_bounds_match_full_causal_semantics():
    lower_bounds, valid = _simple_causal_lower_bounds(batch_size=2, seq_len=4, sliding_window=None)

    np.testing.assert_array_equal(lower_bounds, np.zeros((2, 4), dtype=np.int32))
    np.testing.assert_array_equal(valid, np.ones((2, 4), dtype=np.bool_))


def test_fa4_frontend_shards_metadata_with_qkv_batch_axis(monkeypatch):
    def fake_forward(q, k, v, lower_bounds, valid, *, sm_scale, kernel_config, q_offset):
        del k, v, sm_scale, kernel_config, q_offset
        if q.shape[:2] != lower_bounds.shape:
            raise ValueError(f"local lower_bounds shape {lower_bounds.shape} does not match q {q.shape}")
        if q.shape[:2] != valid.shape:
            raise ValueError(f"local valid shape {valid.shape} does not match q {q.shape}")
        return q

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(fa4_cute, "_segmented_kernel_config", lambda head_dim: object())
    monkeypatch.setattr(fa4_cute, "fa4_cute_attention_forward", fake_forward)
    mesh = AbstractMesh(
        axis_sizes=(1, 2, 8, 1),
        axis_names=("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )
    qkv_sharding = NamedSharding(mesh, P(("replica_dcn", "data", "expert"), None, "model", None))
    q = jax.ShapeDtypeStruct((16, 4, 2, 8), jnp.bfloat16, sharding=qkv_sharding)
    k = jax.ShapeDtypeStruct((16, 4, 1, 8), jnp.bfloat16, sharding=qkv_sharding)
    v = jax.ShapeDtypeStruct((16, 4, 1, 8), jnp.bfloat16, sharding=qkv_sharding)

    with _reset_abstract_mesh(), use_abstract_mesh(mesh):
        out = jax.eval_shape(
            lambda q_arg, k_arg, v_arg: gpu_fa4_cute_attention(q_arg, k_arg, v_arg, AttentionMask.causal()),
            q,
            k,
            v,
        )

    assert out.shape == q.shape
    assert out.sharding.spec == qkv_sharding.spec


def _fake_unsharded_forward(q, k, v, lower_bounds, valid, *, sm_scale, kernel_config, q_offset):
    del k, v, lower_bounds, valid, sm_scale, kernel_config, q_offset
    return q


def test_fa4_rejects_kv_batch_sharded_over_query_sequence_axis(monkeypatch):
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(fa4_cute, "_segmented_kernel_config", lambda head_dim: object())
    monkeypatch.setattr(fa4_cute, "fa4_cute_attention_forward", _fake_unsharded_forward)
    mesh = AbstractMesh(
        axis_sizes=(1, 2, 8, 1),
        axis_names=("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )
    q = jax.ShapeDtypeStruct(
        (16, 4, 2, 8), jnp.bfloat16, sharding=NamedSharding(mesh, P(("replica_dcn", "expert"), "data", "model", None))
    )
    kv_sharding = NamedSharding(mesh, P(("replica_dcn", "data", "expert"), None, "model", None))
    k = jax.ShapeDtypeStruct((16, 4, 1, 8), jnp.bfloat16, sharding=kv_sharding)
    v = jax.ShapeDtypeStruct((16, 4, 1, 8), jnp.bfloat16, sharding=kv_sharding)

    with _reset_abstract_mesh(), use_abstract_mesh(mesh):
        with pytest.raises(ValueError, match="match q's batch/head sharding"):
            jax.eval_shape(
                lambda q_arg, k_arg, v_arg: gpu_fa4_cute_attention(q_arg, k_arg, v_arg, AttentionMask.causal()),
                q,
                k,
                v,
            )


@pytest.mark.parametrize("context_entry", ["context", ("context", "model")])
def test_fa4_accepts_unit_context_axis(monkeypatch, context_entry):
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(fa4_cute, "_segmented_kernel_config", lambda head_dim: object())
    monkeypatch.setattr(fa4_cute, "fa4_cute_attention_forward", _fake_unsharded_forward)
    mesh = AbstractMesh(
        axis_sizes=(1, 2, 8, 1, 1),
        axis_names=("replica_dcn", "data", "expert", "context", "model"),
        axis_types=(AxisType.Explicit,) * 5,
    )
    batch_axes = ("replica_dcn", "data", "expert")
    q_sharding = NamedSharding(mesh, P(batch_axes, context_entry, None, None))
    # Naming the length-1 axis on K/V's batch dim partitions nothing either.
    kv_sharding = NamedSharding(mesh, P((*batch_axes, "context"), None, "model", None))
    q = jax.ShapeDtypeStruct((16, 4, 2, 8), jnp.bfloat16, sharding=q_sharding)
    k = jax.ShapeDtypeStruct((16, 4, 1, 8), jnp.bfloat16, sharding=kv_sharding)
    v = jax.ShapeDtypeStruct((16, 4, 1, 8), jnp.bfloat16, sharding=kv_sharding)

    with _reset_abstract_mesh(), use_abstract_mesh(mesh):
        out = jax.eval_shape(
            lambda q_arg, k_arg, v_arg: gpu_fa4_cute_attention(q_arg, k_arg, v_arg, AttentionMask.causal()),
            q,
            k,
            v,
        )

    assert out.shape == q.shape
    assert out.sharding.spec == q_sharding.spec


def test_fa4_precomputed_bounds_reject_mismatched_context_lengths(monkeypatch):
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(fa4_cute, "_segmented_kernel_config", lambda head_dim: object())
    mesh = AbstractMesh((2,), ("context",), axis_types=(AxisType.Explicit,))
    q = jax.ShapeDtypeStruct((1, 8, 2, 8), jnp.bfloat16, sharding=NamedSharding(mesh, P(None, "context")))
    k = jax.ShapeDtypeStruct((1, 4, 1, 8), jnp.bfloat16, sharding=NamedSharding(mesh, P()))
    v = jax.ShapeDtypeStruct((1, 4, 1, 8), jnp.bfloat16, sharding=NamedSharding(mesh, P()))

    def forward(q, k, v):
        # Precomputed metadata bypasses the ordinary mask-building validation.
        mask = AttentionMask.causal().with_fa4_bounds(jnp.zeros((1, 8), jnp.int32), jnp.ones((1, 8), jnp.bool_))
        return gpu_fa4_cute_attention(q, k, v, mask)

    with _reset_abstract_mesh(), use_abstract_mesh(mesh):
        with pytest.raises(ValueError, match="q_len == k_len globally"):
            jax.eval_shape(forward, q, k, v)


@pytest.mark.multidevice
def test_context_sharded_segment_ids_preserve_global_bounds():
    with use_test_devices(4) as devices:
        segment_ids = jnp.asarray(
            [[3] * 7 + [4] * 13 + [5] * 9 + [-1] * 3, [6] * 20 + [7] * 12],
            dtype=jnp.int32,
        )
        for window in (None, 5):

            def bounds(ids):
                return fa4_cute_segment_bounds(
                    AttentionMask.causal(sliding_window=window).with_segment_ids(ids),
                    batch_size=2,
                    seq_len=32,
                    sliding_window=window,
                )

            expected = bounds(segment_ids)
            for context_size in (1, 2, 4):
                mesh = Mesh(
                    np.asarray(devices).reshape(4 // context_size, context_size),
                    ("data", "context"),
                    axis_types=(AxisType.Explicit,) * 2,
                )
                with jax.set_mesh(mesh):
                    ids = jax.device_put(segment_ids, NamedSharding(mesh, P(None, "context")))
                    actual = jax.jit(bounds)(ids)
                for actual_array, expected_array in zip(actual, expected, strict=True):
                    np.testing.assert_array_equal(np.asarray(actual_array), np.asarray(expected_array))


@pytest.mark.multidevice
def test_packed_bounds_with_singleton_batch_mesh_axes():
    # A length-1 batch axis named in the sharding cannot be physically partitioned;
    # bounds must still build and match the unsharded result.
    with use_test_devices(2) as devices:
        segment_ids = jnp.asarray([[0, 0, 0, 1, 1, 1, -1, -1]], dtype=jnp.int32)

        def bounds(ids):
            return fa4_cute_segment_bounds(
                AttentionMask.causal().with_segment_ids(ids),
                batch_size=1,
                seq_len=8,
                sliding_window=None,
            )

        expected = bounds(segment_ids)
        mesh = Mesh(
            np.asarray(devices).reshape(1, 1, 1, 2, 1),
            ("replica_dcn", "data", "expert", "context", "model"),
            axis_types=(AxisType.Explicit,) * 5,
        )
        with jax.set_mesh(mesh):
            ids = jax.device_put(segment_ids, NamedSharding(mesh, P(("replica_dcn", "data", "expert"), None)))
            actual = jax.jit(bounds)(ids)
        for actual_array, expected_array in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(np.asarray(actual_array), np.asarray(expected_array))


@pytest.mark.multidevice
def test_context_sharded_query_blocks_keep_their_sequence_positions(monkeypatch):
    # Zigzag moves half of each shard's queries to balance causal work and contiguous keeps them in place;
    # under both, every query and its bounds must reach the kernel with its own position and come back to its row.
    with use_test_devices(4) as devices:

        def fake_forward(q, k, v, lower_bounds, valid, *, sm_scale, kernel_config, q_offset):
            # Each output row reports the position the kernel was told it holds, then the query, bound and
            # validity it was given, so a row that lands at another position or loses its metadata shows up.
            positions = (q_offset[0] + jnp.arange(q.shape[1])).astype(q.dtype)
            out = jnp.zeros_like(q).at[..., 0].set(positions[None, :, None]).at[..., 1].set(q[..., 0])
            out = out.at[..., 2].set(lower_bounds[:, :, None].astype(q.dtype))
            return out.at[..., 3].set(valid[:, :, None].astype(q.dtype))

        monkeypatch.setattr(fa4_cute, "fa4_cute_attention_forward", fake_forward)
        # 36 positions leave an odd number of queries on each of four shards.
        for seq_len in (36, 40):
            position = np.arange(seq_len)
            q = (
                jnp.zeros((1, seq_len, 2, 8), jnp.float32)
                .at[..., 0]
                .set(jnp.asarray(position, jnp.float32)[None, :, None])
            )
            kv = jnp.zeros((1, seq_len, 1, 8), jnp.float32)
            lower_bounds = jnp.asarray(1000 + position, jnp.int32)[None, :]
            valid = jnp.asarray(position % 3 != 0)[None, :]
            for layout, (mesh_shape, sequence_axes) in itertools.product(
                ("zigzag", "contiguous"),
                (
                    ((4, 1), "context"),
                    ((2, 2), "context"),
                    ((1, 4), "context"),
                    ((2, 2), ("data", "context")),
                    ((2, 2), ("context", "data")),
                ),
            ):
                shards = mesh_shape[1] if sequence_axes == "context" else 4
                if seq_len % shards:
                    continue
                mesh = Mesh(
                    np.asarray(devices).reshape(mesh_shape),
                    ("data", "context"),
                    axis_types=(AxisType.Explicit,) * 2,
                )
                with jax.set_mesh(mesh):
                    out = jax.jit(
                        lambda q, kv, lower_bounds, valid: fa4_cute._fa4_cute_attention_forward_sharded(
                            q,
                            kv,
                            kv,
                            lower_bounds,
                            valid,
                            sm_scale=1.0,
                            kernel_config=SimpleNamespace(sm90_backward=None),
                            context_layout=layout,
                        )
                    )(
                        jax.device_put(q, NamedSharding(mesh, P(None, sequence_axes))),
                        jax.device_put(kv, NamedSharding(mesh, P())),
                        lower_bounds,
                        valid,
                    )
                out = np.asarray(out)[0, :, 0]
                case = f"{layout} seq_len={seq_len} on {mesh_shape} over {sequence_axes}"
                np.testing.assert_array_equal(out[:, 0], position, err_msg=f"kernel positions, {case}")
                np.testing.assert_array_equal(out[:, 1], position, err_msg=f"queries, {case}")
                np.testing.assert_array_equal(out[:, 2], 1000 + position, err_msg=f"bounds, {case}")
                np.testing.assert_array_equal(out[:, 3], position % 3 != 0, err_msg=f"validity, {case}")


@pytest.mark.multidevice
@pytest.mark.parametrize("window", [None, 4])
def test_fa4_packed_halo_and_full_fallback_match_outputs_and_gradients(monkeypatch, window):
    # Keep the real shard_map, branch, halo exchange and their transposes. Only
    # replace the GPU call with dense attention in the kernel's coordinate frame.
    monkeypatch.setattr(fa4_cute, "fa4_cute_attention_forward", dense_fa4_forward)
    with use_test_devices(4) as devices:
        q, k, v = _make_qkv(batch=2, q_len=32, k_len=32)
        dout = jax.random.normal(jax.random.key(19), q.shape)

        def full(q, k, v, ids):
            mask = AttentionMask.causal(sliding_window=window).with_segment_ids(ids)
            output = reference_attention(q, k, v, mask, logits_dtype=jnp.float32)
            return jnp.where((ids >= 0)[..., None, None], output, 0)

        @jax.checkpoint
        def packed(q, k, v, ids, use_global):
            mask = AttentionMask.causal().with_segment_ids(ids).with_context_halo(12)
            starts, valid = fa4_cute_segment_bounds(mask, batch_size=2, seq_len=32, sliding_window=None)
            short, _ = fa4_cute_segment_bounds(mask, batch_size=2, seq_len=32, sliding_window=4)
            layer_mask = mask.for_layer(starts, short, valid, window=4, use_global=use_global)
            assert layer_mask.context_halo is not None
            return (
                fa4_cute._gpu_fa4_cute_attention(
                    q,
                    k,
                    v,
                    layer_mask,
                    kernel_config=fa4_cute.sm100_flash4_cute_kernel_config(),
                    context_layout="zigzag",
                ),
                layer_mask.context_halo.fits,
            )

        def gradients(q, k, v, ids, cotangent, use_global):
            out, pullback, enabled = jax.vjp(lambda q, k, v: packed(q, k, v, ids, use_global), q, k, v, has_aux=True)
            return enabled, out, *pullback(cotangent)

        run = jax.jit(gradients)
        mesh = Mesh(np.asarray(devices), ("context",), axis_types=(AxisType.Explicit,))
        for first, use_halo in (
            # Query 16 needs key 7 from two shards back.
            ([0] * 7 + [1] * 12 + [2] * 10 + [-1] * 3, True),
            ([0] * 32, False),
            ([-1] * 32, True),
        ):
            ids = jnp.array([first, [-1] * 2 + [3] * 10 + [4] * 11 + [5] * 9], dtype=jnp.int32)
            out, pullback = jax.vjp(lambda q, k, v: full(q, k, v, ids), q, k, v)
            expected = (out, *pullback(dout))
            with jax.set_mesh(mesh):
                sharded = NamedSharding(mesh, P(None, "context"))
                inputs = [jax.device_put(x, sharded) for x in (q, k, v)]
                enabled, *actual = run(
                    *inputs, jax.device_put(ids, sharded), jax.device_put(dout, sharded), jnp.asarray(window is None)
                )
            assert bool(enabled) == use_halo
            for got, want in zip(actual, expected, strict=True):
                np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.multidevice
def test_context_halo_exchanges_only_the_needed_history():
    # Each expert has one row split over four context ranks. Sum received
    # values to distinguish exchanges even when attention outputs would agree.
    with use_test_devices(8) as devices:
        mesh = Mesh(np.asarray(devices).reshape(2, 4), ("expert", "context"), axis_types=(AxisType.Explicit,) * 2)
        sharding = NamedSharding(mesh, P("expert", "context"))
        values = jax.device_put(np.tile(np.arange(1, 17, dtype=np.float32), (2, 1)), sharding)
        ids = np.tile(np.arange(16, dtype=np.int32) // 6, (2, 1))
        mixed_ids = ids.copy()
        mixed_ids[1] = 0

        @jax.shard_map(mesh=mesh, out_specs=P("expert", "context"), check_vma=False)
        def received(x, halo):
            return halo.attend(
                x,
                x,
                axis="context",
                shards=4,
                full=lambda k, v: v.sum(axis=1, keepdims=True),
                bounded=lambda k, v, history: v.sum(axis=1, keepdims=True),
            )

        with jax.set_mesh(mesh):
            packed = AttentionMask.causal().with_segment_ids(jax.device_put(ids, sharding)).with_context_halo(6)
            np.testing.assert_array_equal(received(values, packed.context_halo), [[10, 36, 75, 115]] * 2)

            # Replacing IDs introduces a long document on the second expert.
            # Both experts must gather for global layers and keep the sliding exchange.
            local = packed.with_sliding_window(2).with_segment_ids(jax.device_put(mixed_ids, sharding))
            np.testing.assert_array_equal(received(values, local.context_halo), [[10, 33, 57, 81]] * 2)
            global_mask = local.with_sliding_window(None)
            np.testing.assert_array_equal(received(values, global_mask.context_halo), [[136] * 4] * 2)
            repacked = global_mask.with_segment_ids(jax.device_put(ids, sharding))
            np.testing.assert_array_equal(received(values, repacked.context_halo), [[10, 36, 75, 115]] * 2)


@pytest.mark.parametrize("ids", [[0, 1, 0, 0], [3, -1, 3, 4], [2, 1, 1, 3]])
def test_fa4_halo_rejects_unordered_or_discontinuous_segments(ids):
    segments = jnp.asarray([ids], dtype=jnp.int32)
    mask = AttentionMask.causal().with_segment_ids(segments).with_context_halo(4)
    assert mask.context_halo is not None
    assert not mask.context_halo.ordered
    assert not mask.context_halo.fits


@pytest.mark.multidevice
@pytest.mark.timeout(300)
@pytest.mark.parametrize("implementation", ["gpu_fa4_cute_sm100", "gpu_fa4_cute_sm100_deterministic"])
def test_real_gpu_sm100_packed_halo_matches_full_attention(implementation):
    if jax.default_backend() != "gpu" or fa4_cute.gpu_compute_capability() != 100:
        pytest.skip("Native packed FA4 parity requires SM100 GPUs.")
    pytest.importorskip("flash_attn.cute.flash_bwd_sm100")
    with use_test_devices(4) as devices:
        mesh = Mesh(np.asarray(devices), ("context",), axis_types=(AxisType.Explicit,))
        sharding = NamedSharding(mesh, P(None, "context"))
        keys = jax.random.split(jax.random.key(7), 4)
        q, k, v, dout = [
            jax.device_put(jax.random.normal(key, (1, 2048, heads, 128), jnp.bfloat16), sharding)
            for key, heads in zip(keys, (4, 1, 1, 4), strict=True)
        ]

        def gradients(q, k, v, dout, ids, *, bounded):
            mask = AttentionMask.causal().with_segment_ids(ids)
            starts, valid = fa4_cute_segment_bounds(mask, batch_size=1, seq_len=2048, sliding_window=None)
            if bounded:
                mask = mask.with_context_halo(768)

            @jax.checkpoint
            def evaluate(q, k, v):
                return attention(
                    q,
                    k,
                    v,
                    mask.with_fa4_bounds(starts, valid),
                    implementation=implementation,
                    context_axis="context",
                    context_layout="zigzag",
                )

            out, backward = jax.vjp(evaluate, q, k, v)
            return out, *backward(dout)

        run = jax.jit(gradients, static_argnames=("bounded",))
        with jax.set_mesh(mesh):
            for row in ([0] * 480 + [1] * 768 + [2] * 700 + [-1] * 100, [0] * 2048):
                ids = jax.device_put(np.asarray([row], dtype=np.int32), NamedSharding(mesh, P()))
                expected = run(q, k, v, dout, ids, bounded=False)
                actual = run(q, k, v, dout, ids, bounded=True)
                for got, want in zip(actual, expected, strict=True):
                    np.testing.assert_allclose(
                        np.asarray(got, np.float32), np.asarray(want, np.float32), atol=7e-2, rtol=7e-2
                    )


@pytest.mark.parametrize(
    ("arch", "q_heads", "head_dim", "dtype"),
    [
        (90, 8, 128, jnp.bfloat16),
        (103, 8, 128, jnp.bfloat16),
        (100, 2, 128, jnp.bfloat16),
        (100, 8, 64, jnp.bfloat16),
        (100, 8, 128, jnp.float16),
    ],
)
def test_fa4_sm100_attention_rejects_unsupported_layouts(monkeypatch, arch, q_heads, head_dim, dtype):
    q = jnp.zeros((1, 1, q_heads, head_dim), dtype=dtype)
    kv = jnp.zeros((1, 1, 1, head_dim), dtype=dtype)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(fa4_cute, "gpu_compute_capability", lambda: arch)
    monkeypatch.setattr(fa4_cute, "fa4_cute_attention_forward", lambda q, *_args, **_kwargs: q)

    with pytest.raises(ValueError, match="gpu_fa4_cute_sm100"):
        attention(q, kv, kv, AttentionMask.causal(), implementation="gpu_fa4_cute_sm100")


def _assert_real_gpu_fa4_cute_matches_reference(
    q,
    k,
    v,
    mask,
    cotangent,
    *,
    valid_tokens=None,
    implementation: GrugAttentionImplementation = "gpu_fa4_cute",
    context_layout: ContextAttentionLayout = "zigzag",
):
    def fa4(q_arg, k_arg, v_arg):
        return attention(q_arg, k_arg, v_arg, mask, implementation=implementation, context_layout=context_layout)

    actual = jax.jit(fa4)(q, k, v)
    expected = reference_attention(q, k, v, mask, logits_dtype=jnp.float32)
    if valid_tokens is not None:
        actual = jnp.where(valid_tokens[..., None, None], actual, expected)

    np.testing.assert_allclose(actual, expected, atol=7e-2, rtol=7e-2)

    def ref_loss(q_arg, k_arg, v_arg):
        out = reference_attention(q_arg, k_arg, v_arg, mask, logits_dtype=jnp.float32)
        return jnp.sum(out.astype(jnp.float32) * cotangent.astype(jnp.float32))

    def fa4_loss(q_arg, k_arg, v_arg):
        out = attention(q_arg, k_arg, v_arg, mask, implementation=implementation, context_layout=context_layout)
        return jnp.sum(out.astype(jnp.float32) * cotangent.astype(jnp.float32))

    actual_grads = jax.jit(jax.grad(fa4_loss, argnums=(0, 1, 2)))(q, k, v)
    expected_grads = jax.jit(jax.grad(ref_loss, argnums=(0, 1, 2)))(q, k, v)

    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        np.testing.assert_allclose(actual_grad, expected_grad, atol=7e-2, rtol=7e-2)


def test_real_gpu_fa4_cute_sm100_attention_matches_reference():
    if jax.default_backend() != "gpu":
        pytest.skip("FA4/CuTe correctness requires a GPU backend.")
    if fa4_cute.gpu_compute_capability() != 100:
        pytest.skip("This FA4 backend requires SM100.")
    pytest.importorskip("cutlass")
    pytest.importorskip("cutlass.cute")
    pytest.importorskip("flash_attn.cute.flash_bwd_preprocess")
    key = jax.random.PRNGKey(7)
    q_key, k_key, v_key, cotangent_key = jax.random.split(key, 4)
    q = jax.random.normal(q_key, (1, 128, 4, 128), dtype=jnp.bfloat16)
    k = jax.random.normal(k_key, (1, 128, 1, 128), dtype=jnp.bfloat16)
    v = jax.random.normal(v_key, (1, 128, 1, 128), dtype=jnp.bfloat16)
    cotangent = jax.random.normal(cotangent_key, q.shape, dtype=jnp.bfloat16)

    _assert_real_gpu_fa4_cute_matches_reference(
        q,
        k,
        v,
        AttentionMask.causal(),
        cotangent,
        implementation="gpu_fa4_cute_sm100",
    )


@pytest.mark.parametrize(("q_heads", "kv_heads", "head_dim"), [(4, 1, 64), (2, 2, 64), (4, 1, 128), (2, 2, 128)])
def test_real_gpu_fa4_cute_attention_matches_reference_for_valid_dynamic_packed_segments(q_heads, kv_heads, head_dim):
    if jax.default_backend() != "gpu":
        pytest.skip("FA4/CuTe correctness requires a GPU backend.")
    pytest.importorskip("cutlass")
    pytest.importorskip("cutlass.cute")
    pytest.importorskip("flash_attn.cute.flash_bwd_preprocess")
    key = jax.random.PRNGKey(4)
    q_key, k_key, v_key, cotangent_key = jax.random.split(key, 4)
    q = jax.random.normal(q_key, (1, 64, q_heads, head_dim), dtype=jnp.bfloat16)
    k = jax.random.normal(k_key, (1, 64, kv_heads, head_dim), dtype=jnp.bfloat16)
    v = jax.random.normal(v_key, (1, 64, kv_heads, head_dim), dtype=jnp.bfloat16)
    segment_ids = jnp.array(
        [[37] * 17 + [42] * 23 + [43] * 21 + [-1] * 3],
        dtype=jnp.int32,
    )
    mask = AttentionMask.causal(sliding_window=5).with_segment_ids(segment_ids)
    valid = segment_ids >= 0
    cotangent = jax.random.normal(cotangent_key, q.shape, dtype=jnp.bfloat16)
    cotangent = cotangent * valid[..., None, None].astype(jnp.bfloat16)

    _assert_real_gpu_fa4_cute_matches_reference(q, k, v, mask, cotangent, valid_tokens=valid)


@pytest.mark.parametrize("sliding_window", [None, 31])
def test_real_gpu_fa4_cute_attention_matches_reference_with_leading_padding(sliding_window):
    if jax.default_backend() != "gpu":
        pytest.skip("FA4/CuTe correctness requires a GPU backend.")
    pytest.importorskip("cutlass")
    pytest.importorskip("cutlass.cute")
    pytest.importorskip("flash_attn.cute.flash_bwd_preprocess")
    key = jax.random.PRNGKey(6)
    q_key, k_key, v_key, cotangent_key = jax.random.split(key, 4)
    q = jax.random.normal(q_key, (1, 128, 20, 128), dtype=jnp.bfloat16)
    k = jax.random.normal(k_key, (1, 128, 5, 128), dtype=jnp.bfloat16)
    v = jax.random.normal(v_key, (1, 128, 5, 128), dtype=jnp.bfloat16)
    segment_ids = jnp.array([[-1] * 19 + [37] * 109], dtype=jnp.int32)
    mask = AttentionMask.causal(sliding_window=sliding_window).with_segment_ids(segment_ids)
    valid = segment_ids >= 0
    cotangent = jax.random.normal(cotangent_key, q.shape, dtype=jnp.bfloat16)
    cotangent = cotangent * valid[..., None, None].astype(jnp.bfloat16)

    _assert_real_gpu_fa4_cute_matches_reference(q, k, v, mask, cotangent, valid_tokens=valid)


_SEQUENCE_SHARDED_LAYOUTS = [(4, 1, 64), (8, 2, 128), (4, 4, 128), (6, 1, 128), (8, 1, 128)]
_SEQUENCE_SHARDED_CASES = [("gpu_fa4_cute", *layout) for layout in _SEQUENCE_SHARDED_LAYOUTS] + [
    ("gpu_fa4_cute_sm100", q_heads, kv_heads, head_dim)
    for q_heads, kv_heads, head_dim in _SEQUENCE_SHARDED_LAYOUTS
    if head_dim == SM100_HEAD_DIM and q_heads // kv_heads in SM100_GQA_RATIOS
]


@pytest.mark.timeout(180)
def test_real_gpu_fa4_cute_d64_backward_stays_finite_after_nan_cotangent():
    if jax.default_backend() != "gpu" or "H100" not in jax.local_devices()[0].device_kind:
        pytest.skip("The saved D64 backward regression uses the pinned Hopper schedule.")
    pytest.importorskip("cutlass")
    pytest.importorskip("cutlass.cute")
    pytest.importorskip("flash_attn.cute.flash_bwd_preprocess")

    # Saved Q/K/V and forward residuals reproduce stale shared-memory values
    # in the D64/MHA backward path. Recomputing OUT or LSE changes the inputs.
    fixture = Path(__file__).with_name("fixtures") / "fa4_d64_backward_history.npz"
    with np.load(fixture, allow_pickle=False) as packet:
        q, k, v, out, dout = (jnp.asarray(packet[name].view(jnp.bfloat16)) for name in ("q", "k", "v", "out", "dout"))
        lse, bounds, valid, q_offset = (jnp.asarray(packet[name]) for name in ("lse", "bounds", "valid", "q_offset"))
        healthy = tuple(packet[name] for name in ("dq", "dk", "dv"))
    config = flash4_cute_kernel_config(q.shape[-1], arch=90)

    def backward(q, k, v, out, dout, lse, bounds, valid, q_offset):
        return fa4_cute_backend.segmented_flash_attention_backward(
            q,
            k,
            v,
            out,
            dout,
            lse,
            bounds,
            valid,
            softmax_scale=q.shape[-1] ** -0.5,
            kernel_config=config,
            q_offset=q_offset,
        )

    finite_args = (q, k, v, out, dout, lse, bounds, valid, q_offset)
    poison_args = (q, k, v, out, jnp.full_like(dout, jnp.nan), lse, bounds, valid, q_offset)
    jax.block_until_ready((finite_args, poison_args))
    compiled = jax.jit(backward).lower(*finite_args).compile()
    outputs = []
    # Keep device outputs alive and reuse the exact arguments. Reference or
    # forward allocations between these calls can disturb the memory history.
    for args in (finite_args, finite_args, poison_args, finite_args, finite_args):
        outputs.append(jax.block_until_ready(compiled(*args)))
    for index in (0, 1, 3, 4):
        for gradient, expected in zip(outputs[index], healthy, strict=True):
            np.testing.assert_array_equal(np.asarray(gradient).view(np.uint16), expected)


@pytest.mark.parametrize(("implementation", "q_heads", "kv_heads", "head_dim"), _SEQUENCE_SHARDED_CASES)
@pytest.mark.parametrize(
    ("context_size", "sequence_axes"),
    [
        (1, ("context",)),
        (2, ("context",)),
        (4, ("context",)),
        (2, ("data",)),
        (4, ("context", "data")),
        (4, ("data", "context")),
    ],
)
@pytest.mark.parametrize("mask_kind", ["causal", "window", "packed"])
@pytest.mark.parametrize("context_layout", ["zigzag", "contiguous"])
def test_real_gpu_fa4_cute_attention_matches_reference_with_sequence_sharded_queries(
    q_heads, kv_heads, head_dim, context_size, sequence_axes, implementation, mask_kind, context_layout
):
    if jax.default_backend() != "gpu":
        pytest.skip("FA4/CuTe correctness requires a GPU backend.")
    if context_size == 1 and context_layout == "contiguous":
        pytest.skip("Without a context split both layouts run the same single kernel call.")
    if implementation == "gpu_fa4_cute_sm100" and fa4_cute.gpu_compute_capability() != 100:
        pytest.skip("Native SM100 requires SM100.")
    if jax.device_count() < context_size:
        pytest.skip(f"Context-parallel FA4/CuTe needs at least {context_size} devices.")
    pytest.importorskip("cutlass")
    pytest.importorskip("cutlass.cute")
    pytest.importorskip("flash_attn.cute.flash_bwd_preprocess")
    # Each balanced query block must span multiple query tiles at CP4 to exercise offset bounds in both
    # forward and backward kernels.
    seq_len = 2048
    if sequence_axes == ("context",):
        mesh = compact_grug_mesh(replica_axis_size=1, context_axis_size=context_size)
        batch_axes = ("replica_dcn", "data", "expert")
        head_axis = "model"
    else:
        sequence_shape = (context_size,) if len(sequence_axes) == 1 else (2, 2)
        # Fix mesh order so reversing sequence_axes tests PartitionSpec ordering.
        axis_names = ("batch", *sorted(sequence_axes))
        mesh = Mesh(
            np.asarray(jax.devices()).reshape(-1, *sequence_shape),
            axis_names,
            axis_types=(AxisType.Explicit,) * len(axis_names),
        )
        batch_axes = ("batch",)
        head_axis = None
    # Use one sequence per batch coordinate.
    batch = math.prod(mesh.shape[axis] for axis in batch_axes)
    key = jax.random.PRNGKey(7)
    q_key, k_key, v_key, cotangent_key = jax.random.split(key, 4)
    q = jax.random.normal(q_key, (batch, seq_len, q_heads, head_dim), dtype=jnp.bfloat16)
    k = jax.random.normal(k_key, (batch, seq_len, kv_heads, head_dim), dtype=jnp.bfloat16)
    v = jax.random.normal(v_key, (batch, seq_len, kv_heads, head_dim), dtype=jnp.bfloat16)
    segment_ids = jnp.broadcast_to(
        jnp.array([[11] * 213 + [12] * (seq_len - 221) + [-1] * 8], dtype=jnp.int32), (batch, seq_len)
    )
    mask = AttentionMask.causal(sliding_window=129 if mask_kind != "causal" else None)
    if mask_kind == "packed":
        mask = mask.with_segment_ids(segment_ids)
    valid = segment_ids >= 0 if mask_kind == "packed" else jnp.ones_like(segment_ids, dtype=jnp.bool_)
    cotangent = jax.random.normal(cotangent_key, q.shape, dtype=jnp.bfloat16)
    cotangent = cotangent * valid[..., None, None].astype(jnp.bfloat16)

    q_sharding = NamedSharding(mesh, P(batch_axes, sequence_axes, head_axis, None))
    kv_sharding = NamedSharding(mesh, P(batch_axes, None, head_axis, None))
    with jax.set_mesh(mesh):
        _assert_real_gpu_fa4_cute_matches_reference(
            jax.device_put(q, q_sharding),
            jax.device_put(k, kv_sharding),
            jax.device_put(v, kv_sharding),
            mask,
            jax.device_put(cotangent, q_sharding),
            valid_tokens=valid,
            implementation=implementation,
            context_layout=context_layout,
        )


def test_real_gpu_fa4_cute_attention_matches_reference_for_simple_sliding_mask():
    if jax.default_backend() != "gpu":
        pytest.skip("FA4/CuTe correctness requires a GPU backend.")
    pytest.importorskip("cutlass")
    pytest.importorskip("cutlass.cute")
    pytest.importorskip("flash_attn.cute.flash_bwd_preprocess")
    key = jax.random.PRNGKey(5)
    q_key, k_key, v_key, cotangent_key = jax.random.split(key, 4)
    q = jax.random.normal(q_key, (2, 64, 4, 64), dtype=jnp.bfloat16)
    k = jax.random.normal(k_key, (2, 64, 2, 64), dtype=jnp.bfloat16)
    v = jax.random.normal(v_key, (2, 64, 2, 64), dtype=jnp.bfloat16)
    mask = AttentionMask.causal(sliding_window=7)
    cotangent = jax.random.normal(cotangent_key, q.shape, dtype=jnp.bfloat16)

    _assert_real_gpu_fa4_cute_matches_reference(q, k, v, mask, cotangent)


@pytest.mark.parametrize("sliding_window", [None, 31])
@pytest.mark.slow
@pytest.mark.timeout(180)
def test_real_gpu_fa4_cute_zeroes_padding_tiles_before_reusing_query_storage(sliding_window):
    if jax.default_backend() != "gpu":
        pytest.skip("FA4/CuTe correctness requires a GPU backend.")
    pytest.importorskip("cutlass")
    pytest.importorskip("cutlass.cute")
    pytest.importorskip("flash_attn.cute.flash_bwd_preprocess")
    keys = jax.random.split(jax.random.PRNGKey(73), 4)
    sequence_length = 8520
    q = jax.random.normal(keys[0], (2, sequence_length, 20, 128), dtype=jnp.bfloat16)
    k = jax.random.normal(keys[1], (2, sequence_length, 5, 128), dtype=jnp.bfloat16)
    v = jax.random.normal(keys[2], (2, sequence_length, 5, 128), dtype=jnp.bfloat16)
    # The full query grid reproduces the asynchronous copy race; small grids may
    # finish their copies before O overwrites shared storage even without a wait.
    valid_prefix = [37] * 17 + [42] * 23
    ids = jnp.array(
        [valid_prefix + [-1] * (sequence_length - len(valid_prefix)), [-1] * sequence_length], dtype=jnp.int32
    )
    mask = AttentionMask.causal(sliding_window=sliding_window).with_segment_ids(ids)
    valid = ids >= 0

    def forward(q, k, v):
        return attention(q, k, v, mask, implementation="gpu_fa4_cute")

    compiled = jax.jit(forward)
    first = compiled(q, k, v)
    np.testing.assert_array_equal(np.asarray(first)[~np.asarray(valid)], 0)
    for _ in range(10):
        repeated = compiled(q, k, v)
        np.testing.assert_array_equal(repeated, first)
    cotangent = jax.random.normal(keys[3], q.shape, dtype=jnp.bfloat16)
    gradients = jax.jit(
        jax.grad(lambda q, k, v: jnp.sum(forward(q, k, v).astype(jnp.float32) * cotangent), argnums=(0, 1, 2))
    )(q, k, v)
    for gradient in gradients:
        np.testing.assert_array_equal(np.asarray(gradient)[~np.asarray(valid)], 0)
    # Only the first 40 tokens are valid. A bounded dense reference covers every
    # active output and gradient without constructing an 8520-squared score map.
    reference_mask = AttentionMask.causal(sliding_window=sliding_window).with_segment_ids(ids[:1, :40])
    short_qkv = (q[:1, :40], k[:1, :40], v[:1, :40])
    expected = reference_attention(*short_qkv, reference_mask, logits_dtype=jnp.float32)
    np.testing.assert_allclose(first[:1, :40], expected, atol=7e-2, rtol=7e-2)

    def reference_loss(q, k, v):
        output = reference_attention(q, k, v, reference_mask, logits_dtype=jnp.float32)
        return jnp.sum(output.astype(jnp.float32) * cotangent[:1, :40])

    expected_gradients = jax.jit(jax.grad(reference_loss, argnums=(0, 1, 2)))(*short_qkv)
    for actual, expected in zip(gradients, expected_gradients, strict=True):
        np.testing.assert_allclose(actual[:1, :40], expected, atol=7e-2, rtol=7e-2)


@pytest.mark.parametrize("mask_kind", ["causal", "window", "packed"])
@pytest.mark.slow
@pytest.mark.timeout(600)
def test_real_gpu_fa4_cute_cp2_matches_cp1_sm90(mask_kind):
    if jax.default_backend() != "gpu" or fa4_cute.gpu_compute_capability() != 90:
        pytest.skip("Native SM90 context parity requires H100 GPUs.")
    if jax.device_count() < 2:
        pytest.skip("CP2 parity requires two GPUs.")
    pytest.importorskip("cutlass.cute")
    sequence_length = 4096
    keys = jax.random.split(jax.random.PRNGKey(91), 4)
    shapes = [(1, sequence_length, 8, 128), (1, sequence_length, 2, 128), (1, sequence_length, 2, 128)]
    inputs = [np.asarray(jax.random.normal(key, shape, dtype=jnp.bfloat16)) for key, shape in zip(keys, shapes)]
    cotangent = np.asarray(jax.random.normal(keys[3], shapes[0], dtype=jnp.bfloat16))
    ids = np.array([[-1] * 7 + [11] * 1530 + [12] * 1536 + [13] * 1008 + [-1] * 15], dtype=np.int32)
    if mask_kind == "packed":
        cotangent = cotangent * (ids >= 0)[..., None, None]
    results = []
    for context_size in (1, 2):
        mesh = Mesh(
            np.asarray(jax.devices()[:context_size]).reshape(1, 1, 1, context_size, 1),
            ("replica_dcn", "data", "expert", "context", "model"),
            axis_types=(AxisType.Explicit,) * 5,
        )
        with jax.set_mesh(mesh):
            query_sharding = NamedSharding(mesh, P(None, "context", None, None))
            replicated = NamedSharding(mesh, P())
            q = jax.device_put(inputs[0], query_sharding)
            k, v = [jax.device_put(value, replicated) for value in inputs[1:]]
            ct = jax.device_put(cotangent, query_sharding)
            mask = AttentionMask.causal(sliding_window=None if mask_kind == "causal" else 2048)
            if mask_kind == "packed":
                mask = mask.with_segment_ids(jax.device_put(ids, NamedSharding(mesh, P(None, "context"))))

            def loss_with_output(q, k, v):
                out = attention(q, k, v, mask, implementation="gpu_fa4_cute")
                return jnp.sum(out.astype(jnp.float32) * ct.astype(jnp.float32)), out

            (_, output), gradients = jax.jit(jax.value_and_grad(loss_with_output, argnums=(0, 1, 2), has_aux=True))(
                q, k, v
            )
            results.append([np.asarray(value).astype(np.float32) for value in (output, *gradients)])
    for name, actual, expected in zip(("output", "dQ", "dK", "dV"), results[1], results[0], strict=True):
        error = np.abs(actual - expected)
        print(f"CP_SM90_PARITY mask={mask_kind} tensor={name} max_abs={error.max()} mean_abs={error.mean()}")
        np.testing.assert_allclose(actual, expected, atol=7e-2, rtol=7e-2)
        if mask_kind == "packed":
            np.testing.assert_array_equal(actual[ids < 0], 0)


@pytest.mark.parametrize(("query_heads", "kv_heads"), [(48, 6), (48, 12), (6, 1)])
@pytest.mark.parametrize(("sequence_length", "sliding_window"), [(257, None), (257, 31), (2305, 2048)])
@pytest.mark.timeout(300)
@pytest.mark.parametrize("implementation", ["gpu_fa4_cute", "gpu_fa4_cute_sm100", "gpu_fa4_cute_sm100_deterministic"])
def test_real_gpu_fa4_cute_sm100_gradients_with_changing_packed_segments(
    query_heads, kv_heads, sequence_length, sliding_window, implementation
):
    if jax.default_backend() != "gpu" or fa4_cute.gpu_compute_capability() != 100:
        pytest.skip("Native SM100 backward correctness requires an SM100 GPU.")
    pytest.importorskip("cutlass.cute")
    native = pytest.importorskip("flash_attn.cute.flash_bwd_sm100")
    native_scheduler = native.SingleTileLPTBwdScheduler

    def output_and_gradients(q, k, v, cotangent, ids, *, implementation):
        mask = AttentionMask.causal(sliding_window=sliding_window).with_segment_ids(ids)

        def loss(q, k, v):
            output = attention(q, k, v, mask, implementation=implementation)
            # Reference attention uses a finite softmax sentinel for fully masked
            # rows. Zero those outputs to match the packed attention contract.
            if implementation == "reference":
                output = jnp.where((ids >= 0)[..., None, None], output, 0)
            return jnp.sum(output.astype(jnp.float32) * cotangent.astype(jnp.float32)), output

        (_, output), gradients = jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True)(q, k, v)
        return (output, *gradients)

    actual_call = jax.jit(lambda *args: output_and_gradients(*args, implementation=implementation))
    reference_call = jax.jit(lambda *args: output_and_gradients(*args, implementation="reference"))
    batch = 2 if sequence_length == 257 else 1
    for iteration in range(3):
        positions = np.arange(sequence_length)
        boundaries = np.array([101] if sequence_length > 2048 else [31, 129, 193])
        ids = np.stack([np.searchsorted(boundaries + iteration + row * 7, positions) for row in range(batch)])
        ids[:, : 19 + iteration] = -1
        ids[:, -17:] = -1
        if batch == 2 and iteration == 2:
            ids[1, :] = -1
        query_shape = (batch, sequence_length, query_heads, 128)
        kv_shape = (batch, sequence_length, kv_heads, 128)
        keys = jax.random.split(jax.random.key(20260916 + iteration), 4)
        q, k, v, cotangent = (
            jax.random.normal(key, shape, dtype=jnp.bfloat16)
            for key, shape in zip(keys, (query_shape, kv_shape, kv_shape, query_shape), strict=True)
        )
        # Reuse each executable with changed masks and nonzero padded cotangents
        # to expose stale accumulator contents between invocations.
        args = (q, k, v, cotangent, jnp.asarray(ids, dtype=jnp.int32))
        actual = actual_call(*args)
        if implementation == "gpu_fa4_cute_sm100_deterministic":
            assert native.SingleTileLPTBwdScheduler is native_scheduler
            repeated = actual_call(*args)
            for first, second in zip(actual, repeated, strict=True):
                np.testing.assert_array_equal(np.asarray(first).view(np.uint16), np.asarray(second).view(np.uint16))
        expected = reference_call(*args)
        for name, got, want in zip(("out", "dq", "dk", "dv"), actual, expected, strict=True):
            got = np.asarray(got, dtype=np.float32)
            want = np.asarray(want, dtype=np.float32)
            difference = np.abs(got - want)
            error = f"{name}: max absolute error {difference.max()}, mean {difference.mean()}"
            np.testing.assert_allclose(got, want, atol=7e-2, rtol=7e-2, err_msg=error)
            np.testing.assert_array_equal(got[ids < 0], 0, err_msg=name)


@pytest.mark.timeout(300)
def test_real_gpu_fa4_cute_sm100_deterministic_short_halo():
    if jax.default_backend() != "gpu" or fa4_cute.gpu_compute_capability() != 100:
        pytest.skip("Native SM100 backward correctness requires an SM100 GPU.")
    pytest.importorskip("cutlass.cute")
    pytest.importorskip("flash_attn.cute.flash_bwd_sm100")

    # Model the second context shard on one GPU. The first segment crosses the
    # shard boundary, so its queries must contribute to gradients in the halo.
    offset = 256
    length = 2 * offset
    ids = (jnp.arange(length)[None, :] >= 385).astype(jnp.int32)
    mask = AttentionMask.causal().with_segment_ids(ids)
    bounds, valid = fa4_cute_segment_bounds(mask, batch_size=1, seq_len=length, sliding_window=None)
    config = sm100_flash4_cute_kernel_config(deterministic=True)

    def local_attention(q, k, v):
        return fa4_cute_backend.fa4_cute_attention_forward(
            q,
            k,
            v,
            bounds[:, offset:],
            valid[:, offset:],
            kernel_config=config,
            q_offset=jnp.array([offset], jnp.int32),
        )

    def reference(q, k, v):
        full_q = jnp.pad(q, ((0, 0), (offset, 0), (0, 0), (0, 0)))
        return attention(full_q, k, v, mask, implementation="reference")[:, offset:]

    @jax.jit(static_argnums=0)
    def evaluate(implementation, q, k, v, cotangent):
        output, backward = jax.vjp(implementation, q, k, v)
        return output, *backward(cotangent)

    query_shape = (1, offset, 6, 128)
    kv_shape = (1, length, 1, 128)
    inputs = tuple(
        jax.random.normal(key, shape, dtype=jnp.bfloat16)
        for key, shape in zip(
            jax.random.split(jax.random.key(42), 4), (query_shape, kv_shape, kv_shape, query_shape), strict=True
        )
    )
    actual = evaluate(local_attention, *inputs)
    repeated = evaluate(local_attention, *inputs)
    expected = evaluate(reference, *inputs)
    for name, first, second, want in zip(("out", "dq", "dk", "dv"), actual, repeated, expected, strict=True):
        np.testing.assert_array_equal(
            np.asarray(first).view(np.uint16), np.asarray(second).view(np.uint16), err_msg=name
        )
        np.testing.assert_allclose(
            np.asarray(first, np.float32), np.asarray(want, np.float32), atol=7e-2, rtol=7e-2, err_msg=name
        )
