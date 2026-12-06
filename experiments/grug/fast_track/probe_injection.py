# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Probe-token injection for the S-expert study: every training batch ends with a fixed number of probe tokens.

The probe tokens fill the last ``tokens_per_batch`` positions of the flattened ``[B, S]`` batch (the tails of its
last rows), so the train step marks them with a static mask (``probe_token_mask``) and the data needs no extra field.
Each step reads its probe tokens from the next ``ceil(tokens_per_batch / S)`` probe sequences (wrapping around the
probe set). The probe span is its own attention segment, and the token before it carries no loss, so pretraining
context never predicts a probe token.
"""

import dataclasses
import math
from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np
from levanter.data.dataset import AsyncDataset
from levanter.data.text.examples import GrugLmExample

PROBE_COMPONENT = "sexpert_probe"
"""The data component the probe tokens come from (zero mixture weight)."""


def probe_token_mask(batch_size: int, seq_len: int, tokens_per_batch: int) -> np.ndarray:
    """``[B, S]`` bool: the probe positions of a batch (``ProbeInjectedDataset``)."""
    flat = np.arange(batch_size * seq_len).reshape(batch_size, seq_len)
    return flat >= batch_size * seq_len - tokens_per_batch


def _segment_ids(ex: GrugLmExample) -> np.ndarray:
    segment_ids = ex.attn_mask.segment_ids
    if segment_ids is None:
        raise ValueError("probe injection needs examples with segment ids")
    return np.asarray(segment_ids[0])


class ProbeInjectedDataset(AsyncDataset[GrugLmExample]):
    """``base`` with each batch's last ``tokens_per_batch`` token positions taken from ``probe``.

    Index ``i`` is row ``i % batch_size`` of step ``i // batch_size`` (the loader's global batch order).
    """

    def __init__(
        self,
        base: AsyncDataset[GrugLmExample],
        probe: AsyncDataset[GrugLmExample],
        *,
        batch_size: int,
        seq_len: int,
        tokens_per_batch: int,
    ):
        super().__init__()
        if not 0 < tokens_per_batch < batch_size * seq_len:
            raise ValueError(f"tokens_per_batch must be in (0, {batch_size * seq_len}), got {tokens_per_batch}")
        self.base = base
        self.probe = probe
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.tokens_per_batch = tokens_per_batch
        self.probe_rows = math.ceil(tokens_per_batch / seq_len)

    async def async_len(self) -> int:
        return await self.base.async_len()

    def is_finite(self) -> bool:
        return self.base.is_finite()

    async def get_batch(self, indices: Sequence[int]) -> Sequence[GrugLmExample]:
        examples = list(await self.base.get_batch(indices))
        b, p = self.batch_size, self.tokens_per_batch
        first_row = b - self.probe_rows
        targets = [(j, int(i)) for j, i in enumerate(indices) if int(i) % b >= first_row]
        if not targets:
            return examples
        steps = sorted({i // b for _, i in targets})
        probe_len = await self.probe.async_len()
        wanted = [(step * self.probe_rows + r) % probe_len for step in steps for r in range(self.probe_rows)]
        fetched = await self.probe.get_batch(wanted)
        spans = {}
        for n, step in enumerate(steps):
            exs = fetched[n * self.probe_rows : (n + 1) * self.probe_rows]
            spans[step] = (
                np.concatenate([np.asarray(e.tokens) for e in exs])[:p],
                np.concatenate([np.asarray(e.loss_weight) for e in exs])[:p],
                np.concatenate([_segment_ids(e) for e in exs])[:p],
            )
        for j, i in targets:
            examples[j] = self._inject(examples[j], spans[i // b], i % b)
        return examples

    def _inject(self, ex: GrugLmExample, span: tuple[np.ndarray, ...], row: int) -> GrugLmExample:
        b, s, p = self.batch_size, self.seq_len, self.tokens_per_batch
        start = max(row * s, b * s - p) - row * s  # first probe position in this row
        offset = row * s + start - (b * s - p)  # into the step's probe span
        probe_tokens, probe_weight, probe_segments = (x[offset : offset + s - start] for x in span)
        tokens = np.asarray(ex.tokens).copy()
        weight = np.asarray(ex.loss_weight).copy()
        segments = _segment_ids(ex).copy()
        new_segments = probe_segments + (segments[:start].max(initial=-1) + 1)
        tokens[start:] = probe_tokens
        weight[start:] = probe_weight
        segments[start:] = np.where(probe_segments >= 0, new_segments, -1)
        if start > 0:
            weight[start - 1] = 0.0  # pretraining context does not predict the probe's first token
        weight[-1] = 0.0  # the row's last position has no label
        return dataclasses.replace(
            ex,
            tokens=jnp.asarray(tokens, dtype=ex.tokens.dtype),
            loss_weight=jnp.asarray(weight, dtype=ex.loss_weight.dtype),
            attn_mask=ex.attn_mask.with_segment_ids(jnp.asarray(segments, dtype=jnp.int32)),
        )
