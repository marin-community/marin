# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from functools import partial
from typing import NamedTuple

import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

from levanter.grug.attention._fa4_cute_backend import segmented_flash_attention_forward
from levanter.grug.attention._fa4_cute_config import flash4_cute_kernel_config
from levanter.grug.attention._fa4_cute_paged import hopper_paged_prefill_available
from levanter.inference.page_table import PageBatchInfo
from levanter.layers.paged_attention import _tpu_v3_available, ragged_paged_attention_append
from levanter.testing.devices import use_test_devices


class _PagedCase(NamedTuple):
    q: jax.Array
    kv_pages: jax.Array
    kv_lens: jax.Array
    page_indices: jax.Array
    cu_q_lens: jax.Array
    num_seqs: jax.Array

    def batch_info(self, destinations=None):
        if destinations is None:
            destinations = jnp.full(self.q.shape[0], -1, jnp.int32)
        return PageBatchInfo(
            slot_ids=hax.named(jnp.arange(self.kv_lens.size, dtype=jnp.int32), "seq"),
            page_indices=hax.named(self.page_indices, ("seq", "page")),
            seq_lens=hax.named(self.kv_lens, "seq"),
            cu_q_lens=hax.named(self.cu_q_lens, "seq"),
            num_seqs=self.num_seqs,
            new_token_dests=hax.named(destinations, "position"),
            page_size=self.kv_pages.shape[1],
        )


def _attend_cached(q, pages, lengths, indices, offsets, count, **kwargs):
    args = _PagedCase(q, pages, lengths, indices, offsets, count)
    return ragged_paged_attention_append(q, pages, args.batch_info(), **kwargs)


_SCALE = 0.17


def _mixed_case(dtype, kv_heads=2):
    rng = np.random.default_rng(12)
    q = rng.normal(size=(8, kv_heads, 3, 32)).astype(np.float32)
    pages = rng.normal(size=(7, 4, 2 * kv_heads, 32)).astype(np.float32)
    pages[0] = np.nan
    indices = np.array([[4, 2, -1], [6, 1, 3], [-1, -1, -1]], np.int32)
    lengths = np.array([7, 10, -1], np.int32)
    offsets = np.array([0, 3, 4, -1], np.int32)
    args = (q, pages, lengths, indices, offsets, np.array(2, np.int32))
    return _PagedCase(*(jnp.asarray(x, dtype if i < 2 else None) for i, x in enumerate(args)))


def _dense_reference(args, window, cap, scale):
    q, pages, lengths, indices, offsets, num_seqs = (np.asarray(x) for x in args)
    output = np.zeros_like(q, dtype=np.float32)
    for seq in range(int(num_seqs)):
        length = int(lengths[seq])
        tokens = pages[indices[seq, : (length + pages.shape[1] - 1) // pages.shape[1]]].reshape(
            -1, pages.shape[2], pages.shape[3]
        )
        for token in range(int(offsets[seq]), int(offsets[seq + 1])):
            position = length - int(offsets[seq + 1]) + token
            begin = 0 if window is None else max(0, position - window + 1)
            keys = tokens[begin : position + 1, 0::2]
            values = tokens[begin : position + 1, 1::2]
            for head in range(q.shape[1]):
                logits = q[token, head].astype(np.float32) @ keys[:, head].T * np.float32(scale)
                if cap is not None:
                    logits = np.float32(cap) * np.tanh(logits / np.float32(cap))
                logits -= np.max(logits, axis=-1, keepdims=True)
                probabilities = np.exp(logits)
                probabilities /= probabilities.sum(axis=-1, keepdims=True)
                output[token, head] = probabilities @ values[:, head]
    return output.astype(q.dtype)


@pytest.mark.parametrize("window,cap", [(None, None), (1, None), (5, 1.5)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_grug_paged_attention_mixed_prefixes_match_reference(window, cap, dtype):
    args = _mixed_case(dtype)
    fn = jax.jit(partial(_attend_cached, sliding_window=window, soft_cap=cap, implementation="reference"))
    actual, unchanged = fn(*args, sm_scale=jnp.array(_SCALE))
    np.testing.assert_array_equal(unchanged.astype(jnp.float32), args.kv_pages.astype(jnp.float32))
    expected = _dense_reference(args, window, cap, _SCALE)
    np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(expected, np.float32), atol=1e-5, rtol=1e-5)


def test_grug_paged_attention_empty_batch_returns_zeros():
    args = _mixed_case(jnp.float32)._replace(num_seqs=jnp.array(0, jnp.int32))
    fn = jax.jit(partial(_attend_cached, implementation="reference", sm_scale=_SCALE))
    empty, _ = fn(*args)
    np.testing.assert_array_equal(empty, jnp.zeros_like(args.q))


@pytest.mark.parametrize("num_devices,cache_head_axis", [(2, "model"), (1, None)])
def test_grug_paged_attention_explicit_head_sharding_matches_reference(num_devices, cache_head_axis):
    with use_test_devices(num_devices) as devices:
        args = _mixed_case(jnp.float32)
        mesh = Mesh(np.asarray(devices), ("model",), axis_types=(AxisType.Explicit,))
        specs = (P(None, "model", None, None), P(None, None, cache_head_axis, None), P(), P(), P(), P())
        with jax.set_mesh(mesh):
            sharded = tuple(
                jax.device_put(arg, NamedSharding(mesh, spec)) for arg, spec in zip(args, specs, strict=True)
            )
            actual, _ = jax.jit(
                partial(_attend_cached, sm_scale=_SCALE, sliding_window=5, implementation="reference")
            )(*sharded)
        np.testing.assert_allclose(actual, _dense_reference(args, 5, None, _SCALE), atol=1e-5, rtol=1e-5)
        assert actual.sharding == sharded[0].sharding


@pytest.mark.tpu
@pytest.mark.skipif(jax.default_backend() != "tpu", reason="TPU Pallas kernel")
@pytest.mark.parametrize("runtime_scale", [False, True])
@pytest.mark.parametrize("kv_heads", [2, 3])
def test_grug_tpu_paged_attention_matches_reference(runtime_scale, kv_heads):
    args = _mixed_case(jnp.float32, kv_heads)
    fn = partial(_attend_cached, sliding_window=5, implementation="tpu")
    actual, _ = (
        jax.jit(fn)(*args, sm_scale=jnp.array(_SCALE))
        if runtime_scale
        else jax.jit(partial(fn, sm_scale=_SCALE))(*args)
    )
    expected = _dense_reference(args, 5, None, _SCALE)
    np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(expected, np.float32), atol=1e-4, rtol=1e-4)


@pytest.mark.tpu
@pytest.mark.skipif(jax.default_backend() != "tpu", reason="TPU Pallas kernel")
def test_grug_tpu_paged_attention_fp32_64k():
    # Zero scores make the output the mean of visible cache values. Reverse the
    # page table so the expected logical positions differ from physical order.
    num_pages, page_size, head_dim = 1024, 64, 128
    num_queries = 129
    context = num_pages * page_size
    values = jnp.arange(context, dtype=jnp.float32).reshape(num_pages, page_size) / context
    pages = jnp.zeros((num_pages, page_size, 2, head_dim), dtype=jnp.float32)
    pages = pages.at[:, :, 1].set(values[::-1, :, None])
    q = jnp.zeros((num_queries, 1, 4, head_dim), dtype=jnp.float32)
    fn = jax.jit(partial(_attend_cached, sm_scale=head_dim**-0.5, implementation="tpu"))
    actual, _ = fn(
        q,
        pages,
        jnp.array([context], dtype=jnp.int32),
        jnp.arange(num_pages - 1, -1, -1, dtype=jnp.int32)[None],
        jnp.array([0, num_queries], dtype=jnp.int32),
        jnp.asarray(1, dtype=jnp.int32),
    )
    last_visible = np.arange(context - num_queries, context, dtype=np.float32)
    expected = np.broadcast_to((last_visible / (2 * context))[:, None, None, None], actual.shape)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.tpu
@pytest.mark.skipif(not _tpu_v3_available(), reason="v5p or v6e Pallas configuration")
@pytest.mark.parametrize(
    "width,window,offsets",
    [
        (256, None, [0, 1, 2, -1]),
        (256, None, [0, 129, 130, -1]),
        (256, 96, [0, 129, 130, -1]),
        (4, 96, [0, 1, 2, -1]),
        (32, 512, [0, 1, 2, -1]),
        (128, 96, [0, 93, 94, -1]),
    ],
)
def test_grug_tpu_v3_paged_attention_matches_dense(width, window, offsets):
    rng = np.random.default_rng(21)
    args = _PagedCase(
        q=jnp.asarray(rng.normal(size=(width, 5, 4, 128)), jnp.bfloat16),
        kv_pages=jnp.asarray(rng.normal(size=(32, 128, 10, 128)), jnp.bfloat16),
        kv_lens=jnp.array([643, 1191, -1], jnp.int32),
        page_indices=jnp.array([rng.choice(32, 16, replace=False) for _ in range(2)] + [[-1] * 16], jnp.int32),
        cu_q_lens=jnp.array(offsets, jnp.int32),
        num_seqs=jnp.array(2, jnp.int32),
    )
    scale = 128**-0.5
    attend = partial(_attend_cached, sm_scale=scale, sliding_window=window)
    actual, unchanged = jax.jit(attend)(*args)
    if width == 32:
        explicit, explicit_pages = jax.jit(partial(attend, implementation="tpu_rpa_v3"))(*args)
        np.testing.assert_array_equal(actual, explicit)
        np.testing.assert_array_equal(unchanged, explicit_pages)
    expected = _dense_reference(args, window, None, scale)
    assert actual.dtype == args.q.dtype
    np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(expected, np.float32), rtol=0.008, atol=2e-4)
    np.testing.assert_array_equal(actual[offsets[2] :], jnp.zeros_like(actual[offsets[2] :]))


@pytest.mark.parametrize("page_size,head_dim", [(4, 32), (128, 128)])
def test_grug_bf16_paged_attention_default_falls_back(page_size, head_dim):
    if page_size == 128 and _tpu_v3_available():
        pytest.skip("supported layout uses RPA v3 on this accelerator")
    args = _mixed_case(jnp.bfloat16)
    args = args._replace(
        q=jnp.tile(args.q, (1, 1, 1, head_dim // 32)),
        kv_pages=jnp.tile(args.kv_pages, (1, page_size // 4, 1, head_dim // 32)),
    )
    actual, _ = jax.jit(partial(_attend_cached, sm_scale=_SCALE, sliding_window=5))(*args)
    expected = _dense_reference(args, 5, None, _SCALE)
    np.testing.assert_array_equal(np.asarray(actual, np.float32), np.asarray(expected, np.float32))


def _append_destinations(args, queries):
    slots_per_page = args.kv_pages.shape[1]
    positions = jnp.concatenate(
        [jnp.arange(args.kv_lens[i] - count, args.kv_lens[i]) for i, count in enumerate(queries)]
    )
    logical_pages, slots = jnp.divmod(positions, slots_per_page)
    physical_pages = args.page_indices[np.repeat(np.arange(len(queries)), queries), logical_pages]
    destinations = physical_pages * slots_per_page + slots
    return jnp.pad(destinations, (0, args.q.shape[0] - destinations.size), constant_values=-1)


def _append_expected_pages(pages, destinations, k, v):
    physical_pages, slots = jnp.divmod(destinations, pages.shape[1])
    pages = pages.at[physical_pages, slots, 0::2].set(k[: destinations.size])
    return pages.at[physical_pages, slots, 1::2].set(v[: destinations.size])


@pytest.mark.parametrize("window", [None, 5])
def test_grug_append_uses_explicit_destinations_and_cache_dtype(window):
    args = _mixed_case(jnp.float32)
    destinations = _append_destinations(args, (3, 1)).at[:4].set(jnp.array([9, 8, 10, 15], jnp.int32))
    values = jnp.arange(8, dtype=jnp.bfloat16)[:, None, None]
    k = jnp.broadcast_to(values / 16, (8, 2, 32))
    v = jnp.broadcast_to(values + 1, k.shape)
    append = jax.jit(
        partial(ragged_paged_attention_append, sm_scale=_SCALE, sliding_window=window, implementation="reference")
    )
    actual, updated = append(args.q, args.kv_pages, args.batch_info(destinations), k=k, v=v)
    expected_pages = _append_expected_pages(args.kv_pages, destinations[:4], k, v)
    np.testing.assert_array_equal(updated, expected_pages)
    expected = _dense_reference(args._replace(kv_pages=expected_pages), window, None, _SCALE)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.tpu
@pytest.mark.skipif(not _tpu_v3_available(), reason="v5p or v6e Pallas configuration")
@pytest.mark.parametrize("window", [None, 2048])
@pytest.mark.parametrize(
    "width,queries,heads",
    [
        (4, (1,), 5),
        (16, (1, 1, 1), 5),
        (32, (1,) * 5, 5),
        (512, (361, 82), 5),
        (2048, (2048,), 5),
        (4096, (3207,), 5),
        pytest.param(16, (1, 1, 1), 1, id="single-kv-head"),
        pytest.param(16, (1, 1, 1), 2, id="two-kv-heads"),
    ],
)
def test_grug_tpu_fused_append_updates_only_addressed_tokens(window, width, queries, heads):
    rng = np.random.default_rng(25)
    q = jnp.asarray(rng.normal(size=(width, heads, 4, 128)), jnp.bfloat16)
    k = jnp.asarray(rng.normal(size=(width, heads, 128)), jnp.bfloat16)
    v = jnp.asarray(rng.normal(size=(width, heads, 128)), jnp.bfloat16)
    page_size = 128
    pages_per_seq, first_length = (64, 6208) if heads <= 2 else (32, 2208)
    active = len(queries)
    num_pages = active * pages_per_seq
    pages = jnp.asarray(rng.normal(size=(num_pages, page_size, 2 * heads, 128)), jnp.bfloat16)
    indices = jnp.asarray(rng.permutation(num_pages).reshape(active, pages_per_seq), jnp.int32)
    if heads == 2:
        indices = indices.at[1:, :4].set(indices[0, :4])
    lengths = jnp.maximum(first_length + 31 * jnp.arange(active, dtype=jnp.int32), jnp.asarray(queries) + 127)
    offsets = jnp.asarray(np.cumsum((0, *queries)), jnp.int32)
    num_seqs = jnp.array(active, jnp.int32)
    scale = 128**-0.5
    attention = jax.jit(
        partial(
            ragged_paged_attention_append,
            sm_scale=scale,
            sliding_window=window,
            implementation="tpu_rpa_v3",
            max_fused_append_tokens=None,
        )
    )
    args = _PagedCase(q, pages, lengths, indices, offsets, num_seqs)
    destinations = _append_destinations(args, queries)
    actual, updated = attention(q, pages, args.batch_info(destinations), k=k, v=v)
    expected_pages = _append_expected_pages(pages, destinations[: sum(queries)], k, v)
    np.testing.assert_array_equal(updated, expected_pages)
    expected = _dense_reference(args._replace(kv_pages=expected_pages), window, None, scale)
    np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(expected, np.float32), rtol=0.008, atol=2e-4)


@pytest.mark.tpu
@pytest.mark.skipif(not _tpu_v3_available(), reason="v5p or v6e Pallas configuration")
@pytest.mark.parametrize("dtype,page_size", [(jnp.float32, 128), (jnp.bfloat16, 4)])
def test_grug_tpu_append_falls_back_for_unsupported_fused_inputs(dtype, page_size):
    args = _mixed_case(dtype)
    pages = jnp.tile(args.kv_pages, (1, page_size // 4, 1, 4))
    args = args._replace(q=jnp.tile(args.q, (1, 1, 1, 4)), kv_pages=pages.at[0].set(0))
    destinations = _append_destinations(args, (3, 1))
    k = jnp.full((8, 2, 128), 0.125, dtype)
    v = jnp.full_like(k, -0.5)
    append = jax.jit(
        partial(
            ragged_paged_attention_append,
            sm_scale=_SCALE,
            sliding_window=5,
            implementation="tpu_rpa_v3",
            max_fused_append_tokens=None,
        )
    )
    actual, updated = append(args.q, args.kv_pages, args.batch_info(destinations), k=k, v=v)
    expected_pages = _append_expected_pages(args.kv_pages, destinations[:4], k, v)
    np.testing.assert_array_equal(updated, expected_pages)
    expected = _dense_reference(args._replace(kv_pages=expected_pages), 5, None, _SCALE)
    np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(expected, np.float32), rtol=1e-4, atol=1e-4)


@pytest.mark.tpu
@pytest.mark.skipif(jax.devices()[0].device_kind != "TPU v5", reason="wide fused prefill requires TPU v5p")
@pytest.mark.parametrize("window", [None, 2048])
def test_grug_tpu_wide_fused_prefill_matches_separate_append(window):
    width = 16_384
    valid = width - 3
    prefix = 129
    page_size = head_dim = 128
    length = prefix + valid
    pages_per_seq = (length + page_size - 1) // page_size
    q = jax.random.normal(jax.random.key(31), (width, 2, 4, head_dim), dtype=jnp.bfloat16)
    k = jax.random.normal(jax.random.key(32), (width, 2, head_dim), dtype=jnp.bfloat16)
    v = jax.random.normal(jax.random.key(33), (width, 2, head_dim), dtype=jnp.bfloat16)
    pages = jax.random.normal(jax.random.key(34), (pages_per_seq + 2, page_size, 4, head_dim), dtype=jnp.bfloat16)
    indices = jnp.arange(pages_per_seq - 1, -1, -1, dtype=jnp.int32)[None]
    lengths = jnp.array([length], dtype=jnp.int32)
    offsets = jnp.array([0, valid], dtype=jnp.int32)
    num_seqs = jnp.int32(1)
    scale = head_dim**-0.5

    args = _PagedCase(q, pages, lengths, indices, offsets, num_seqs)
    destinations = _append_destinations(args, (valid,))
    batch_info = args.batch_info(destinations)
    append = partial(ragged_paged_attention_append, sm_scale=scale, sliding_window=window, implementation="tpu_rpa_v3")
    with use_test_devices(2) as devices:
        mesh = Mesh(np.asarray(devices), ("model",), axis_types=(AxisType.Explicit,))
        with jax.set_mesh(mesh):
            q = jax.device_put(q, NamedSharding(mesh, P(None, "model", None, None)))
            k, v = (jax.device_put(x, NamedSharding(mesh, P(None, "model", None))) for x in (k, v))
            pages = jax.device_put(pages, NamedSharding(mesh, P(None, None, "model", None)))
            fused = jax.jit(partial(append, max_fused_append_tokens=None))
            actual, actual_pages = fused(q, pages, batch_info, k=k, v=v)
            expected, expected_pages = jax.jit(append)(q, pages, batch_info, k=k, v=v)
            np.testing.assert_array_equal(actual_pages, expected_pages)
            np.testing.assert_array_equal(actual, expected)
            assert actual_pages.sharding == pages.sharding
            assert actual.sharding == q.sharding


@pytest.mark.parametrize("window", [None, 129])
def test_hopper_prefill_matches_gathered_kv(window):
    if not hopper_paged_prefill_available():
        pytest.skip("Hopper paged prefill requires an SM90 GPU")
    pytest.importorskip("cutlass.jax")
    rng = np.random.default_rng(42)
    capacity, page_size, heads, groups, dim = 384, 128, 2, 4, 128
    q = jnp.asarray(rng.normal(size=(capacity, heads, groups, dim)), jnp.bfloat16)
    pages = jnp.asarray(rng.normal(size=(8, page_size, 2 * heads, dim)), jnp.bfloat16)
    key = jnp.asarray(rng.normal(size=(capacity, heads, dim)), jnp.bfloat16)
    value = jnp.asarray(rng.normal(size=key.shape), jnp.bfloat16)
    page_indices = np.array([[4, 6, 3], [4, 1, 7], [-1, -1, -1]], np.int32)
    offsets = np.array([0, 129, 288, 288], np.int32)
    lengths = np.array([257, 287, 0], np.int32)
    destinations = np.full(capacity, -1, np.int32)
    for seq in range(2):
        start, end = offsets[seq : seq + 2]
        positions = np.arange(page_size, lengths[seq])
        destinations[start:end] = page_indices[seq, positions // page_size] * page_size + positions % page_size
    args = _PagedCase(q, pages, jnp.asarray(lengths), jnp.asarray(page_indices), jnp.asarray(offsets), jnp.int32(2))
    batch = args.batch_info(jnp.asarray(destinations))
    scale = dim**-0.5

    expected_pages = np.array(pages).reshape(-1, 2 * heads, dim)
    interleaved = np.stack((np.asarray(key), np.asarray(value)), axis=2).reshape(capacity, 2 * heads, dim)
    expected_pages[destinations[: offsets[2]]] = interleaved[: offsets[2]]
    expected_pages = expected_pages.reshape(pages.shape)

    @jax.jit
    def prefill(query, cache, metadata, keys, values):
        return ragged_paged_attention_append(
            query,
            cache,
            metadata,
            k=keys,
            v=values,
            sm_scale=scale,
            sliding_window=window,
            implementation="gpu_prefill",
        )

    actual, updated = prefill(q, pages, batch, key, value)
    np.testing.assert_array_equal(updated, expected_pages)

    expected = np.zeros_like(q)
    positions = jnp.arange(capacity)
    for seq in range(2):
        start, end = offsets[seq : seq + 2]
        num_queries = end - start
        query = jnp.pad(q[start:end], ((0, capacity - num_queries), (0, 0), (0, 0), (0, 0)))
        keys_and_values = jnp.asarray(expected_pages[page_indices[seq]]).reshape(capacity, 2 * heads, dim)
        keys_and_values = jnp.where(positions[:, None, None] < lengths[seq], keys_and_values, 0)
        valid = positions < num_queries
        lower = jnp.zeros_like(positions) if window is None else jnp.maximum(0, page_size + positions + 1 - window)
        lower = jnp.where(valid, lower, capacity)
        attended, _ = segmented_flash_attention_forward(
            query.reshape(1, capacity, heads * groups, dim),
            keys_and_values[None, :, 0::2],
            keys_and_values[None, :, 1::2],
            lower[None],
            valid[None],
            softmax_scale=scale,
            kernel_config=flash4_cute_kernel_config(dim, arch=90),
            q_offset=jnp.array([page_size], jnp.int32),
            precise_values=True,
        )
        expected[start:end] = np.asarray(attended.reshape(q.shape)[:num_queries])
    np.testing.assert_array_equal(actual, expected)

    def attend_rank_local(query, cache, metadata):
        return ragged_paged_attention_append(
            query, cache, metadata, sm_scale=scale, sliding_window=window, implementation="gpu_prefill"
        )

    mesh = Mesh(np.array(jax.devices()[:1]), ("expert",), axis_types=(AxisType.Explicit,))
    mapped = jax.shard_map(
        attend_rank_local,
        mesh=mesh,
        in_specs=(P(), P("expert"), P()),
        out_specs=(P(), P("expert")),
        check_vma=False,
    )
    with jax.set_mesh(mesh):
        queries = jax.device_put(q, NamedSharding(mesh, P()))
        cache = jax.device_put(updated, NamedSharding(mesh, P("expert")))
        rank_output, rank_cache = jax.jit(mapped)(queries, cache, batch)
    np.testing.assert_array_equal(rank_output, expected)
    np.testing.assert_array_equal(rank_cache, expected_pages)
