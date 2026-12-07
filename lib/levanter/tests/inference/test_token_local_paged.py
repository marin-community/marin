# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from functools import partial

import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

from levanter.cutlass_kernel_cache import gpu_compute_capability
from levanter.grug.attention._token_local import token_local_paged_prefill
from levanter.inference.page_table import PageBatchInfo


@pytest.mark.parametrize("window", [None, 2])
def test_hopper_prefill_reads_and_appends_on_the_owning_rank(window):
    if jax.default_backend() != "gpu" or len(jax.devices()) < 2 or gpu_compute_capability() // 10 != 9:
        pytest.skip("The rank-local page translation test requires two Hopper GPUs")
    pytest.importorskip("cutlass.jax")

    page_size, dim, capacity = 128, 128, 256
    destinations = np.full(capacity, -1, np.int32)
    destinations[:4] = [3 * page_size + 127, page_size, 6 * page_size + 127, 4 * page_size]
    q = np.zeros((capacity, 1, 4, dim), np.float32)
    keys = np.broadcast_to(np.arange(capacity, dtype=np.float32)[:, None, None], (capacity, 1, dim))
    values = np.full((capacity, 1, dim), 11, np.float32)
    values[:2] = 2
    values[2:4] = 5
    pages = np.full((8, page_size, 2, dim), 13, np.float32)
    pages[3, :127, 1] = 2
    pages[6, :127, 1] = 5
    expected_pages = pages.copy().reshape(-1, 2, dim)
    expected_pages[destinations[:4], 0] = keys[:4, 0]
    expected_pages[destinations[:4], 1] = values[:4, 0]
    expected = np.zeros_like(q)
    expected[:2] = 2
    expected[2:4] = 5

    mesh = Mesh(np.array(jax.devices()[:2]), ("expert",), axis_types=(AxisType.Explicit,))
    replicated = NamedSharding(mesh, P())
    rank_pages = NamedSharding(mesh, P("expert"))
    with jax.set_mesh(mesh):
        batch = PageBatchInfo(
            slot_ids=hax.named(jnp.array([0, 64], jnp.int32), "seq"),
            page_indices=hax.named(jnp.array([[3, 1], [6, 4]], jnp.int32), ("seq", "page")),
            seq_lens=hax.named(jnp.array([129, 129], jnp.int32), "seq"),
            cu_q_lens=hax.named(jnp.array([0, 2, 4], jnp.int32), "seq"),
            num_seqs=jnp.int32(2),
            new_token_dests=hax.named(jnp.asarray(destinations), "position"),
            page_size=page_size,
        )
        prefill = jax.jit(
            partial(token_local_paged_prefill, scale=dim**-0.5, sliding_window=window, row_axes=("expert",))
        )
        actual, actual_pages = prefill(
            jax.device_put(jnp.asarray(q, jnp.bfloat16), replicated),
            jax.device_put(jnp.asarray(keys, jnp.bfloat16), replicated),
            jax.device_put(jnp.asarray(values, jnp.bfloat16), replicated),
            jax.device_put(jnp.asarray(pages, jnp.bfloat16), rank_pages),
            batch,
        )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_pages, expected_pages.reshape(pages.shape))
