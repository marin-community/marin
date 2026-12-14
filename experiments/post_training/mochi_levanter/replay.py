# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pack training rows in rollout order, keeping every target on its predicting token."""

from collections.abc import Sequence
from dataclasses import fields
from typing import NamedTuple

import numpy as np
from levanter.data.packing import pack_documents

from experiments.grug.moe_hero_ep.model import GrugModelConfig, validate_replay_experts
from experiments.post_training.mochi_levanter.replay_online import RankBatch, ReplayRow, ResponseSlice


class PackedBatch(NamedTuple):
    """Model inputs [batch, position, ...] with document-local positions and -1 padding segments."""

    tokens: np.ndarray
    segment_ids: np.ndarray
    position_ids: np.ndarray
    loss_mask: np.ndarray
    advantages: np.ndarray | None = None
    old_logprobs: np.ndarray | None = None
    rollout_logprobs: np.ndarray | None = None
    replay_experts: np.ndarray | None = None
    correction_weights: np.ndarray | None = None
    score_topk_indices: np.ndarray | None = None
    score_behavior_logprobs: np.ndarray | None = None
    score_old_logprobs: np.ndarray | None = None

    def require_replay_routes(self) -> None:
        """A missing layer makes the model use native routing for the entire token."""
        if self.replay_experts is None or not self.replay_experts.any(axis=-1)[self.loss_mask > 0].all():
            raise ValueError("Missing expert routes at a trainable position")


def _check_token_ids(ids: np.ndarray, vocab_size: int) -> None:
    if not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0) or np.any(ids >= vocab_size):
        raise ValueError("Token IDs must be integers in the model vocabulary")


def _check_row(row: ReplayRow, model: GrugModelConfig) -> None:
    size = len(row.loss_mask)
    if row.tokens.ndim != 1 or not size < len(row.tokens):
        raise ValueError("Each row needs both a prompt and a response")
    _check_token_ids(row.tokens, model.vocab_size)
    if row.loss_mask.ndim != 1 or not np.isfinite(row.loss_mask).all() or np.any(row.loss_mask < 0):
        raise ValueError("Invalid response loss mask")
    if (row.advantages is None) != (row.rollout_logprobs is None):
        raise ValueError("Policy replay requires both advantages and rollout log probabilities")
    topk = row.score_topk_indices
    if (topk is None) != (row.score_behavior_logprobs is None):
        raise ValueError("Score centering requires both candidate IDs and behavior scores")
    if (topk is not None and row.old_logprobs is not None) != (row.score_old_logprobs is not None):
        raise ValueError("Sampled and candidate old scores must come from the same pass")
    active = row.loss_mask > 0
    if topk is not None:
        if topk.ndim != 2 or topk.shape[0] != size or not topk.shape[1]:
            raise ValueError("Expected one vector of candidate IDs per response token")
        # Tool observations and masked prompts can carry sentinel IDs and scores.
        ids = topk[active]
        _check_token_ids(ids, model.vocab_size)
        ordered = np.sort(ids, axis=-1)
        if np.any(ordered[:, 1:] == ordered[:, :-1]):
            raise ValueError("Duplicate score candidate at an active response position")
    for channel in (row.advantages, row.old_logprobs, row.rollout_logprobs, row.correction_weights):
        if channel is not None and (channel.shape != (size,) or not np.isfinite(channel[active]).all()):
            raise ValueError("Expected finite scalar values at each active response position")
    for scores in (row.score_behavior_logprobs, row.score_old_logprobs):
        if scores is not None:
            if topk is None or scores.shape != topk.shape:
                raise ValueError("Candidate scores and candidate IDs must align")
            if not np.isfinite(scores[active]).all():
                raise ValueError("Expected finite candidate scores at each active response position")
    routes = row.replay_experts
    if routes is not None:
        if routes.ndim != 3 or len(routes) != size:
            raise ValueError("Expected response-aligned expert routes")
        validate_replay_experts(routes, model)


def pack_replay(
    rows: Sequence[ReplayRow],
    *,
    sequence_length: int,
    batch_multiple: int,
    model: GrugModelConfig,
    pad_id: int = 0,
) -> PackedBatch:
    """Pack whole documents, preserving row order and padding once to the learner batch axes."""
    if not rows or not 0 < sequence_length <= model.max_seq_len or batch_multiple <= 0:
        raise ValueError("Expected a nonempty replay with valid learner geometry")
    if not 0 <= pad_id < model.vocab_size:
        raise ValueError("Padding token outside the model vocabulary")
    lengths = np.asarray([len(row.tokens) for row in rows])
    packs = pack_documents(lengths, sequence_length)
    groups = []
    for pack in packs:
        end = 0
        docs = []
        for doc in pack:
            row = rows[doc]
            if not len(row.loss_mask):
                raise ValueError("Each row needs both a prompt and a response")
            end += len(row.tokens)
            docs.append(ResponseSlice(end - len(row.loss_mask) - 1, row))
        groups.append(tuple(docs))
    groups.extend([()] * (-len(packs) % batch_multiple))
    return _pack_groups(RankBatch(tuple(groups), sequence_length, 0, 1, rows[0]), model=model, pad_id=pad_id)


def pack_rank(shard: RankBatch, *, model: GrugModelConfig, context_rank: int, context_size: int) -> PackedBatch:
    """Materialize only this process's predictor channels, plus a full row of token IDs."""
    if (shard.context_rank, shard.context_size) != (context_rank, context_size):
        raise ValueError("Context shard routed to the wrong learner rank")
    if not 0 <= context_rank < context_size or shard.sequence_length % context_size:
        raise ValueError("Invalid context partition")
    if not 0 < shard.sequence_length <= model.max_seq_len:
        raise ValueError("Host packing width exceeds model context")
    batch = _pack_groups(shard, model=model, pad_id=0)
    batch.require_replay_routes()
    return PackedBatch(*(None if array is None else array[:, None] for array in batch))


def _pack_groups(shard: RankBatch, *, model: GrugModelConfig, pad_id: int) -> PackedBatch:
    packs = shard.packs
    first = shard.template
    width = shard.sequence_length // shard.context_size
    left = shard.context_rank * width
    shape = (len(packs), width)

    def channel(example: np.ndarray | None, dtype=np.float32):
        return None if example is None else np.zeros((*shape, *example.shape[1:]), dtype=dtype)

    batch = PackedBatch(
        tokens=np.full((len(packs), shard.sequence_length), pad_id, dtype=np.int32),
        segment_ids=np.full(shape, -1, dtype=np.int32),
        position_ids=np.zeros(shape, dtype=np.int32),
        loss_mask=np.zeros(shape, dtype=np.float32),
        advantages=channel(first.advantages),
        old_logprobs=channel(first.old_logprobs),
        rollout_logprobs=channel(first.rollout_logprobs),
        replay_experts=channel(first.replay_experts, np.uint16),
        correction_weights=channel(first.correction_weights),
        score_topk_indices=channel(first.score_topk_indices, np.int32),
        score_behavior_logprobs=channel(first.score_behavior_logprobs),
        score_old_logprobs=channel(first.score_old_logprobs),
    )
    channels = [field.name for field in fields(ReplayRow) if field.name != "tokens"]
    for index, docs in enumerate(packs):
        start = 0
        for segment, part in enumerate(docs):
            row = part.expanded()
            _check_row(row, model)
            end = start + len(row.tokens)
            batch.tokens[index, start:end] = row.tokens
            begin, stop = max(start, left), min(end, left + width)
            if begin < stop:
                positions = slice(begin - left, stop - left)
                batch.segment_ids[index, positions] = segment
                batch.position_ids[index, positions] = np.arange(begin - start, stop - start)
            targets = slice(part.predictor_start, part.predictor_start + len(row.loss_mask))
            for name in channels:
                source = getattr(row, name)
                output = getattr(batch, name)
                if source is None and output is None:
                    continue
                if source is None or output is None or source.shape != output[index, targets].shape:
                    raise ValueError(f"Inconsistent replay channel {name} at pack {index}, segment {segment}")
                output[index, targets] = source
            start = end
    return batch
