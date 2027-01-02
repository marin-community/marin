# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import equinox as eqx
import haliax as hax
import haliax.haxtyping as ht
import jax.numpy as jnp
from haliax import NamedArray

from levanter.inference.utils import INVALID, is_valid

__all__ = ["PageTable", "PageTableSpec", "PageBatchInfo"]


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

    def free_pages_for_slot(self, refs: NamedArray, slot: int | jnp.ndarray) -> NamedArray:
        """Restrict both new allocations and partial-page copies to the slot's rank."""
        free = refs.array == 0
        if self.ranks > 1:
            page_ranks = jnp.arange(self.num_pages) // self.pages_per_rank
            free &= page_ranks == slot // self.slots_per_rank
        return hax.named(free, refs.axes)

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
    is_decode: bool = eqx.field(static=True, default=False)

    @property
    def num_new_tokens(self) -> jnp.ndarray:
        return self.cu_q_lens["seq", self.num_seqs].scalar()

    def __post_init__(self):
        assert isinstance(self.num_seqs, jnp.ndarray), "num_seqs must be a JAX ndarray"

    def pages_and_slots(self):
        token_dests = self.new_token_dests

        t_pages = hax.where(is_valid(token_dests), token_dests // self.page_size, INVALID)
        t_slots = hax.where(is_valid(token_dests), token_dests % self.page_size, INVALID)

        return t_pages, t_slots
