# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from levanter.inference.jit_scheduler import SequenceTable
from levanter.inference.page_table import PageBatchInfo, PageTable
from levanter.inference.utils import INVALID
from levanter.inference.window_page_map import WindowPageMap


def test_window_pool_reuses_expired_page_and_preserves_live_suffix():
    page_size = 4
    logical_pages = 3
    state = SequenceTable.init(max_seqs=1, pages_per_seq=logical_pages, page_size=page_size)
    state = replace(state, used_mask=hax.named(jnp.array([True]), "seq"))
    compact = WindowPageMap.init(logical_pages=logical_pages, window_pages=2, window=page_size)
    remap = jax.jit(WindowPageMap.remap)
    count_available = jax.jit(WindowPageMap.num_available_window_pages)
    available = []
    translated = []
    for logical in range(logical_pages):
        pages = hax.named(
            jnp.where(jnp.arange(logical_pages)[None] <= logical, jnp.arange(logical_pages)[None], INVALID),
            ("seq", "page"),
        )
        total = (logical + 1) * page_size
        live = replace(state, seq_lens=hax.named(jnp.array([total]), "seq"), page_indices=pages)
        work = PageBatchInfo(
            slot_ids=hax.named(jnp.array([0]), "seq"),
            page_indices=pages,
            seq_lens=live.seq_lens,
            cu_q_lens=hax.named(jnp.array([0, page_size]), "seq"),
            num_seqs=jnp.asarray(1),
            new_token_dests=hax.named(logical * page_size + jnp.arange(page_size), "position"),
            page_size=page_size,
        )
        available.append(count_available(compact, live, work))
        compact, result = remap(compact, live, work)
        translated.append((result.page_indices.array, result.new_token_dests.array))

    # The final write can reuse one slot even though both slots already have owners.
    np.testing.assert_array_equal(available, [2, 1, 1])
    first_slot, second_slot, _ = np.asarray(translated[1][0])[0]
    assert first_slot != second_slot
    np.testing.assert_array_equal(translated[2][0], [[INVALID, second_slot, first_slot]])
    np.testing.assert_array_equal(translated[2][1], first_slot * page_size + np.arange(page_size))


def test_rank_local_pages_follow_slots_through_window_eviction():
    table = PageTable.init(max_pages=8, max_seqs=4, page_size=2, max_pages_per_seq=4, ranks=2)
    sequences = SequenceTable.init(max_seqs=4, pages_per_seq=4, page_size=2)
    compact = WindowPageMap.init(logical_pages=8, window_pages=4, window=2, ranks=2)
    allocate = jax.jit(SequenceTable.allocate_for_seq)
    remap = jax.jit(WindowPageMap.remap)
    for slot in (0, 2):
        sequences, _ = sequences.reserve_slot(slot)

    # The first row belongs to rank 1 even though rank 0 has the lowest free page.
    sequences, table, batch = allocate(
        sequences, table, hax.named(jnp.array([2, 2, 0]), "position"), hax.named(jnp.array([0, 1, 0]), "position")
    )
    compact, translated = remap(compact, sequences, batch)
    np.testing.assert_array_equal(batch.new_token_dests.array, [8, 9, 0])
    np.testing.assert_array_equal(translated.new_token_dests.array, [4, 5, 0])

    # Evict only rank 1's oldest page while rank 0 keeps its live tail.
    for start in (2, 4):
        sequences, table, batch = allocate(
            sequences,
            table,
            hax.named(jnp.array([2, 2]), "position"),
            hax.named(jnp.arange(start, start + 2), "position"),
        )
        compact, translated = remap(compact, sequences, batch)
    np.testing.assert_array_equal(translated.new_token_dests.array, [4, 5])
    np.testing.assert_array_equal(compact.logical_to_window, [0, INVALID, INVALID, INVALID, INVALID, 3, 2, INVALID])


def test_partial_page_clone_stays_on_the_request_rank():
    table = PageTable.init(max_pages=8, max_seqs=4, page_size=2, max_pages_per_seq=4, ranks=2)
    sequences = SequenceTable.init(max_seqs=4, pages_per_seq=4, page_size=2)
    for slot in (1, 2, 3):
        sequences, _ = sequences.reserve_slot(slot)
    sequences, table, _ = sequences.allocate_for_seq(
        table, hax.named(jnp.array([2]), "position"), hax.named(jnp.array([0]), "position")
    )
    copied, _ = sequences.clone_pages_from(table, 2, 3)
    np.testing.assert_array_equal(copied.page_indices.array[2:4, 0], [4, 5])
    with pytest.raises(RuntimeError, match="Cannot share KV pages"):
        sequences.clone_pages_from(table, 2, 1)
