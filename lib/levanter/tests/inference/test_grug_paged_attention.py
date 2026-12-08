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

from levanter.layers.paged_attention import _tpu_v3_available, ragged_paged_attention_append
from levanter.inference.page_table import PageBatchInfo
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
