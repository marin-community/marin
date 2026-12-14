# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Single-document Mochi training at full context, independent of the DA7 replay bank."""

import argparse
import asyncio
import io
import json
from collections.abc import Sequence

import numpy as np
from levanter.data.text.length_bucket import load_bucket_length_stats
from levanter.store.cache import TreeCache
from marin.datakit.low_value.model import read_pinned_bytes
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.harrier_length_stats import _cell_cache_dir, harrier_length_statistics
from experiments.grug.moe_hero_ep.harrier_mix_2026_08_18 import HARRIER_MIX_2026_08_18_STORE
from experiments.grug.moe_hero_ep.model import GrugModelConfig
from experiments.post_training.mochi_levanter.replay import PackedBatch, ReplayRow, pack_replay
from experiments.post_training.mochi_levanter.replay_online import (
    CAPTURE_GROUPS,
    CAPTURE_REWARD,
    CAPTURE_TEMPERATURE,
    CONTEXT_LENGTH,
    PROMPT_LENGTH,
    RESPONSE_LENGTH,
    SAMPLES_PER_GROUP,
    LongDocument,
    OnlineBatch,
    generated_replay,
)

_CW_PREFIX = "s3://marin-us-east-02a/marin"
_STORE = HARRIER_MIX_2026_08_18_STORE.path(prefix=_CW_PREFIX)
_STATS = harrier_length_statistics().path(prefix=_CW_PREFIX)


async def load_long_documents(
    *, count: int, start: int = 0, store: str = _STORE, stats_path: str = _STATS
) -> list[LongDocument]:
    """Read distinct document prefixes from the Hero long-context mix.

    Order cells by long-token count and take rows in source order within each cell.
    The published index uses a strict length threshold. Read offsets only in chunks
    with eligible documents, then fetch exactly one context window per selected row.
    """
    if start < 0 or count < 1:
        raise ValueError("Expected a nonempty range of long documents")
    stats = load_bucket_length_stats(stats_path)
    cells = sorted(stats.buckets, key=lambda cell: (-stats.buckets[cell].tokens_above[CONTEXT_LENGTH], cell))
    documents = []
    skip = start
    for cell in cells:
        bucket = stats.buckets[cell]
        if not bucket.tokens_above[CONTEXT_LENGTH]:
            break
        cache = TreeCache.load(_cell_cache_dir(store, cell), {"input_ids": np.empty(0, dtype=np.int32)})
        if cache.flat_field_num_rows("input_ids") != bucket.num_documents:
            raise ValueError(f"Harrier document count disagrees with index for {cell}")
        for chunk, total in enumerate(bucket.chunk_tokens_above[CONTEXT_LENGTH]):
            if not total:
                continue
            first = chunk * stats.chunk_rows
            stop = min(first + stats.chunk_rows, bucket.num_documents)
            offsets = await cache.flat_field_document_offsets("input_ids", first, stop)
            lengths = np.diff(offsets)
            indices = np.flatnonzero(lengths > CONTEXT_LENGTH)
            if lengths[indices].sum() != total:
                raise ValueError(f"Harrier document lengths disagree with index for {cell}, chunk {chunk}")
            if skip >= len(indices):
                skip -= len(indices)
                continue
            selected = indices[skip : skip + count - len(documents)]
            skip = 0
            windows = await cache.get_flat_field_batch("input_ids", offsets[selected].tolist(), CONTEXT_LENGTH)
            for index, window in zip(selected, windows, strict=True):
                if window.shape != (CONTEXT_LENGTH,):
                    raise ValueError("Incomplete Harrier context window")
                documents.append(LongDocument(cell, first + int(index), window))
            if len(documents) == count:
                return documents
    raise ValueError(f"Harrier has fewer than {start + count} eligible long documents")


def _check_full_context(tokens: Sequence[np.ndarray], batch_multiple: int) -> None:
    if not tokens or batch_multiple <= 0 or len(tokens) % batch_multiple:
        raise ValueError("Full context requires complete microbatches without padded rows")
    if any(row.shape != (CONTEXT_LENGTH,) for row in tokens):
        raise ValueError(f"Every row must contain exactly {CONTEXT_LENGTH} tokens")


def pack_long_control(tokens: Sequence[np.ndarray], *, model: GrugModelConfig, batch_multiple: int) -> PackedBatch:
    """Run native next-token training on complete documents or on the same tokens as a PPO capture."""
    _check_full_context(tokens, batch_multiple)
    mask = np.ones(CONTEXT_LENGTH - 1, dtype=np.float32)
    rows = [ReplayRow(row, mask) for row in tokens]
    return pack_replay(rows, sequence_length=CONTEXT_LENGTH, batch_multiple=batch_multiple, model=model)


def pack_long_ppo(rows: Sequence[ReplayRow], *, model: GrugModelConfig, batch_multiple: int) -> PackedBatch:
    """Require a full, generated Mochi turn and complete replay captures for each long prompt."""
    _check_full_context([row.tokens for row in rows], batch_multiple)
    for row in rows:
        if row.loss_mask.shape != (RESPONSE_LENGTH,) or not (row.loss_mask == 1).all():
            raise ValueError(f"Expected {RESPONSE_LENGTH} generated tokens per long prompt")
        if row.advantages is None or row.rollout_logprobs is None:
            raise ValueError("Long PPO requires rollout scores and finalized advantages")
        if row.replay_experts is None or not row.replay_experts.any(axis=-1).all():
            raise ValueError("Long PPO requires captured routes at every response token and layer")
    return pack_replay(rows, sequence_length=CONTEXT_LENGTH, batch_multiple=batch_multiple, model=model)


def load_long_replay(archive_path: str, sha256: str, *, export_id: str, top_k: int) -> OnlineBatch:
    """Verify a systems-only RLOO-N capture before producing matched PPO and native training rows."""
    with np.load(io.BytesIO(read_pinned_bytes(archive_path, sha256)), allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if (
            metadata["export_id"] != export_id
            or metadata["temperature"] != CAPTURE_TEMPERATURE
            or metadata["reward"] != CAPTURE_REWARD
            or metadata["samples_per_group"] != SAMPLES_PER_GROUP
            or len(metadata["documents"]) != CAPTURE_GROUPS
        ):
            raise ValueError("Unexpected long replay model, sampling recipe or reward contract")
        source = archive["documents"]
        n = CAPTURE_GROUPS * SAMPLES_PER_GROUP
        if source.shape != (CAPTURE_GROUPS, CONTEXT_LENGTH):
            raise ValueError("Incomplete Harrier reference windows")
        prompts = [doc[:PROMPT_LENGTH] for doc in source for _ in range(SAMPLES_PER_GROUP)]
        output = {
            key: archive[key] for key in ("response_ids", "response_logprobs", "response_policy_steps", "routed_experts")
        }
        if output["response_ids"].shape != (n, RESPONSE_LENGTH):
            raise ValueError("Expected complete response rows")
        # One capture supplies both the ordinary PPO arm and its centered counterpart.
        if top_k:
            if metadata["top_k"] != top_k:
                raise ValueError("Score centering requires the captured top-k width")
            for key in ("student_topk_indices", "behavior_topk_logprobs"):
                output[key] = archive[key]
                if output[key].shape != (n, RESPONSE_LENGTH, top_k):
                    raise ValueError(f"Misaligned score capture: {key}")
        advantages = archive["advantages"]
        if not np.isfinite(advantages).all() or not advantages.any():
            raise ValueError("Invalid RLOO-N credit in long replay")
    return generated_replay(
        prompts, output, advantages=advantages, learner_step=metadata["policy_step"], max_staleness_steps=0
    )


def _extract() -> None:
    """Read Harrier windows in the learner environment on CPU for the SkyRL serving driver."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--start", type=int, required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    docs = asyncio.run(load_long_documents(count=args.count, start=args.start))
    np.savez(
        args.output,
        cells=[doc.cell for doc in docs],
        indices=[doc.index for doc in docs],
        tokens=np.stack([doc.tokens for doc in docs]),
    )


if __name__ == "__main__":
    _extract()
