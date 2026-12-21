# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import equinox as eqx
import haliax as hax
import haliax.haxtyping as ht
import jax
import jax.numpy as jnp
from haliax import NamedArray

from levanter.inference.utils import INVALID, is_valid

__all__ = ["PageTable", "PageTableSpec", "PageBatchInfo"]


def kv_pages_for_request(prompt_tokens: int, max_sequence_tokens: int, choices: int, page_size: int) -> int:
    """Bound KV usage across choices, which share only full prompt pages."""
    shared = prompt_tokens // page_size
    per_sequence = (max(prompt_tokens, max_sequence_tokens) + page_size - 1) // page_size
    return shared + choices * (per_sequence - shared)


@dataclasses.dataclass(frozen=True)
class PageTableSpec:
    """Lightweight description of the layout required for allocating paged KV caches."""

    num_pages: int
    page_size: int
    max_seqs: int


class PageTable(eqx.Module):
    """Global KV page allocator tracking only per-page reference counts."""

    page_ref_counts: NamedArray  # i32[Page]
    page_size: int = eqx.field(static=True)
    _max_seqs: int = eqx.field(static=True)
    _pages_per_seq: int = eqx.field(static=True)
    ranks: int = eqx.field(static=True, default=1)

    @staticmethod
    def init(max_pages: int, max_seqs: int, page_size: int, max_pages_per_seq: int, *, ranks: int = 1) -> "PageTable":
        if ranks < 1 or max_pages % ranks or max_seqs % ranks:
            raise ValueError("Page and sequence capacities must divide evenly across KV ranks")
        ref_counts = hax.full({"page": max_pages}, 0, dtype=jnp.int32)
        return PageTable(ref_counts, page_size, max_seqs, max_pages_per_seq, ranks)

    def reset(self) -> "PageTable":
        ref_counts = hax.full_like(self.page_ref_counts, 0)
        return dataclasses.replace(self, page_ref_counts=ref_counts)

    @property
    def num_pages(self) -> int:
        return self.page_ref_counts.axis_size("page")

    @property
    def pages_per_seq(self) -> int:
        return self._pages_per_seq

    @property
    def max_seqs(self) -> int:
        return self._max_seqs

    @property
    def max_len_per_seq(self) -> int:
        return self.page_size * self.pages_per_seq

    @property
    def pages_per_rank(self) -> int:
        return self.num_pages // self.ranks

    @property
    def slots_per_rank(self) -> int:
        return self.max_seqs // self.ranks

    def reserve_pages(
        self, slots: jax.Array, required: jax.Array, page_offsets: jax.Array, write: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Reserve free pages on each sequence slot's rank.

        Returns the assigned physical page IDs and the updated page reference counts.
        """
        count = self.pages_per_rank

        def available_pages(refs, needed):
            free = refs == 0
            available = jnp.nonzero(free, size=count, fill_value=count)[0]
            return eqx.error_if(available, needed > jnp.sum(free), "Out of free KV pages during allocation")

        refs = self.page_ref_counts.array
        if self.ranks == 1:
            scanned = jnp.cumsum(required)
            needed = scanned[-1]
            available = available_pages(refs, needed)
            offsets = (scanned - required)[:, None] + page_offsets
            physical = available.at[jnp.where(write, offsets, count)].get(mode="fill", fill_value=INVALID)
            assigned = jnp.where(jnp.arange(count) < needed, available, self.num_pages)
            return physical, refs.at[assigned].set(1, mode="drop")

        owners = slots // self.slots_per_rank
        ranks = jnp.arange(self.ranks, dtype=jnp.int32)
        used_by_rank = jnp.where(ranks[:, None] == owners[None, :], required, 0)
        scanned = jnp.cumsum(used_by_rank, axis=1)
        needed = scanned[:, -1]
        prefix = (scanned - used_by_rank)[owners, jnp.arange(slots.size)]
        available = jax.vmap(available_pages)(refs.reshape(self.ranks, count), needed)
        physical = available[owners[:, None], jnp.clip(prefix[:, None] + page_offsets, 0, count - 1)]
        physical = jnp.where(write, owners[:, None] * count + physical, INVALID)
        assigned = jnp.where(
            jnp.arange(count)[None, :] < needed[:, None], ranks[:, None] * count + available, self.num_pages
        )
        return physical, refs.at[assigned].set(1, mode="drop")

    def spec(self) -> PageTableSpec:
        return PageTableSpec(num_pages=self.num_pages, page_size=self.page_size, max_seqs=self.max_seqs)


class PageBatchInfo(eqx.Module):
    """
    Page and length information for a batch of sequences.

    NOTE: the "sequence" indices here are not the same as the sequence indices in DecodeState. That is,
    page_indices[0] does not in general correspond to the first sequence in DecodeState, but rather the first sequence
    that has tokens **in this batch**.

    To recover the mapping, use slot_ids to map from batch sequence index to DecodeState sequence index.
    """

    slot_ids: ht.i32[NamedArray, " seq"]  # type: ignore[name-defined]
    page_indices: ht.i32[NamedArray, " seq page"]  # type: ignore[name-defined]
    seq_lens: ht.i32[NamedArray, " seq"]  # type: ignore[name-defined]
    cu_q_lens: ht.i32[NamedArray, " seq"]  # type: ignore[name-defined]
    num_seqs: ht.i32[jnp.ndarray, ""]
    new_token_dests: ht.i32[NamedArray, "position"]  # type: ignore[name-defined]
    page_size: int = eqx.field(static=True)

    @property
    def num_new_tokens(self) -> jnp.ndarray:
        return self.cu_q_lens["seq", self.num_seqs].scalar()

    def __post_init__(self):
        assert isinstance(self.num_seqs, jnp.ndarray), "num_seqs must be a JAX ndarray"

    def with_seq_capacity(self, capacity: int) -> "PageBatchInfo":
        """Trim padding when the caller bounds the number of active sequences."""
        if capacity >= self.slot_ids.axis_size("seq"):
            return self
        return dataclasses.replace(
            self,
            slot_ids=self.slot_ids["seq", :capacity],
            page_indices=self.page_indices["seq", :capacity],
            seq_lens=self.seq_lens["seq", :capacity],
            cu_q_lens=self.cu_q_lens["seq", : capacity + 1],
        )

    def pages_and_slots(self):
        token_dests = self.new_token_dests

        t_pages = hax.where(is_valid(token_dests), token_dests // self.page_size, INVALID)
        t_slots = hax.where(is_valid(token_dests), token_dests % self.page_size, INVALID)

        return t_pages, t_slots
