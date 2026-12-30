# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze SkyRL data for the learner process without loading JAX into a serving worker."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import batched
from typing import Any

import numpy as np

CONTEXT_LENGTH = 262_144
TRAINING_CONTEXT_SIZE = 16


@dataclass(frozen=True)
class ReplayRow:
    """An unpadded prompt and response with response-aligned training channels.

    The loss mask spans the whole response including tool observations. For full-token
    next-token loss the first token is the prompt and every subsequent token is a target.
    """

    tokens: np.ndarray
    loss_mask: np.ndarray
    advantages: np.ndarray | None = None
    old_logprobs: np.ndarray | None = None
    rollout_logprobs: np.ndarray | None = None
    replay_experts: np.ndarray | None = None
    correction_weights: np.ndarray | None = None
    score_topk_indices: np.ndarray | None = None
    score_behavior_logprobs: np.ndarray | None = None
    score_old_logprobs: np.ndarray | None = None


@dataclass(frozen=True)
class OnlineBatch:
    """An optimizer batch in rollout order with per-response-token policy ages."""

    rows: tuple[ReplayRow, ...]
    staleness: tuple[np.ndarray, ...]
    captured_tokens: int


def _frozen(value) -> np.ndarray:
    # Ray's read-only arrays are already immutable. Copy mutable inputs before releasing the batch.
    array = np.asarray(value)
    if array.flags.writeable:
        array = array.copy()
        array.flags.writeable = False
    return array


def _online_batch(rows: list[ReplayRow], ages: list[np.ndarray], max_staleness_steps: int) -> OnlineBatch:
    if not rows:
        raise ValueError("Expected a nonempty optimizer batch")
    captured_tokens = 0
    for row, age in zip(rows, ages, strict=True):
        n = len(row.loss_mask)
        if not 0 < n < len(row.tokens) or age.shape != (n,) or not np.issubdtype(age.dtype, np.integer):
            raise ValueError("Expected a prompt, a response and one policy age per response token")
        if np.any(age < 0) or np.any(age > max_staleness_steps):
            raise ValueError("Rollout policy age outside the allowed staleness window")
        if any(x is None or x.shape != (n,) for x in (row.advantages, row.rollout_logprobs)):
            raise ValueError("Each generated token requires finalized credit and a rollout score")
        routes = row.replay_experts
        if routes is None or routes.ndim != 3 or len(routes) != n:
            raise ValueError("Expected one route vector per response token and layer")
        captured = routes.any(axis=-1).all(axis=-1)
        if not captured[row.loss_mask > 0].all():
            raise ValueError("Replay requires every trainable token's expert routes")
        captured_tokens += int(np.count_nonzero(captured))
    return OnlineBatch(tuple(rows), tuple(ages), captured_tokens)


def generated_replay(
    prompts: Sequence[np.ndarray],
    output: Mapping[str, Any],
    *,
    advantages: Sequence[np.ndarray],
    learner_step: int,
    max_staleness_steps: int,
) -> OnlineBatch:
    """Convert token-in/token-out InferenceEngineOutput for single-pass PPO.

    The learner step uses the same numbering as resume_generation(policy_step=...).
    Supply finalized per-token advantages. SkyRL already removed the prefill routes.
    """
    required = ("response_ids", "response_logprobs", "routed_experts", "response_policy_steps")
    if any(output.get(key) is None or len(output[key]) != len(prompts) for key in required):
        raise ValueError("Generation requires tokens, behavior scores, routes and policy steps for every prompt")
    candidates = output.get("student_topk_indices")
    scores = output.get("behavior_topk_logprobs")
    if (candidates is None) != (scores is None) or (
        candidates is not None and (len(candidates) != len(prompts) or len(scores) != len(prompts))
    ):
        raise ValueError("Candidate IDs and scores must both align with the prompt batch")
    rows, ages = [], []
    for i, (prompt, credit) in enumerate(zip(prompts, advantages, strict=True)):
        response = np.asarray(output["response_ids"][i])
        steps = np.asarray(output["response_policy_steps"][i])
        if not np.issubdtype(steps.dtype, np.integer) or np.any(steps < 0) or np.any(steps > learner_step):
            raise ValueError("Expected explicit policy stamps no newer than the learner")
        ages.append(learner_step - steps.astype(np.int64))
        rows.append(
            ReplayRow(
                tokens=np.concatenate((prompt, response)),
                loss_mask=np.ones(len(response), np.float32),
                advantages=_frozen(credit),
                rollout_logprobs=_frozen(output["response_logprobs"][i]),
                replay_experts=_frozen(output["routed_experts"][i]),
                score_topk_indices=None if candidates is None else _frozen(candidates[i]),
                score_behavior_logprobs=None if scores is None else _frozen(scores[i]),
            )
        )
    return _online_batch(rows, ages, max_staleness_steps)


@dataclass(frozen=True)
class ResponseSlice:
    """Channels for the predictors on one context rank, with the complete IDs for labels."""

    predictor_start: int
    row: ReplayRow
    route_indices: np.ndarray | None = None

    def expanded(self) -> ReplayRow:
        if self.route_indices is None:
            return self.row
        routes = self.row.replay_experts
        assert routes is not None
        dense = np.zeros((len(self.row.loss_mask), *routes.shape[1:]), dtype=routes.dtype)
        dense[self.route_indices] = routes
        return replace(self.row, replay_experts=dense)


@dataclass(frozen=True)
class RankBatch:
    """One expert and context shard. Idle hosts keep the same optional channel shapes."""

    packs: tuple[tuple[ResponseSlice, ...], ...]
    sequence_length: int
    context_rank: int
    context_size: int
    template: ReplayRow


def _partition_pack(docs: Sequence[ReplayRow], left: int, right: int) -> tuple[ResponseSlice, ...]:
    parts = []
    end = 0
    for row in docs:
        end += len(row.tokens)
        length = len(row.loss_mask)
        if not 0 < length < len(row.tokens):
            raise ValueError("Each row needs both a prompt and a response")
        # A token belongs to the rank containing its predictor, including at shard boundaries.
        first = end - length - 1
        start = max(first, left)
        stop = min(end - 1, right)
        span = slice(start - first, max(start, stop) - first)
        channels = {}
        for name, values in vars(row).items():
            if name == "tokens" or values is None:
                continue
            if len(values) != length:
                raise ValueError(f"Misaligned replay channel {name}")
            channels[name] = values[span]
        routes = channels.get("replay_experts")
        indices = None
        if routes is not None and len(routes):
            # Tool observations have no route. Keep every capture, including masked model tokens.
            present = np.any(routes, axis=(1, 2))
            if not present.all():
                indices = np.flatnonzero(present).astype(np.int32)
                channels["replay_experts"] = routes[indices]
        parts.append(ResponseSlice(min(start, right) - left, ReplayRow(tokens=row.tokens, **channels), indices))
    return tuple(parts)


def split_online(
    batch: OnlineBatch, *, host_count: int, gpus_per_host: int, context_size: int, sequence_length: int
) -> tuple[tuple[RankBatch, ...], ...]:
    """Distribute packs over experts, then group consecutive context ranks by physical host."""
    if not batch.rows or min(host_count, gpus_per_host, sequence_length, context_size) < 1:
        raise ValueError("Expected nonempty rows and a positive dispatch geometry")
    expert_size, remainder = divmod(host_count * gpus_per_host, context_size)
    if remainder or sequence_length % context_size:
        raise ValueError("Context parallelism must tile the learner GPUs and sequence length")
    # Match Levanter pack_documents without lookahead. The SkyRL driver's runtime has no JAX.
    groups = []
    start = used = 0
    for index, row in enumerate(batch.rows):
        size = len(row.tokens)
        if size > sequence_length:
            raise ValueError(f"Document {index} exceeds the packing width")
        if used + size > sequence_length:
            groups.append(batch.rows[start:index])
            start, used = index, 0
        used += size
    groups.append(batch.rows[start:])
    groups.extend([()] * (-len(groups) % expert_size))
    template = ReplayRow(
        **{key: None if value is None else value[:0].copy() for key, value in vars(batch.rows[0]).items()}
    )
    width = sequence_length // context_size
    # compact_grug_mesh flattens [expert, context] with context varying fastest.
    ranks = (
        RankBatch(
            tuple(_partition_pack(pack, cp * width, (cp + 1) * width) for pack in groups[expert::expert_size]),
            sequence_length,
            cp,
            context_size,
            template,
        )
        for expert in range(expert_size)
        for cp in range(context_size)
    )
    return tuple(batched(ranks, gpus_per_host))
