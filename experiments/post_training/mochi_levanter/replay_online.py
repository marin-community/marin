# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze SkyRL data for the learner process without loading JAX into a serving worker."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import batched
from typing import Any, Protocol

import numpy as np

CONTEXT_LENGTH = 262_144
TRAINING_CONTEXT_SIZE = 16
RESPONSE_LENGTH = 16_384
PROMPT_LENGTH = CONTEXT_LENGTH - RESPONSE_LENGTH
CAPTURE_GROUPS = 2
SAMPLES_PER_GROUP = 8
CAPTURE_TEMPERATURE = 0.7
CAPTURE_REWARD = "token-bigram-overlap"


@dataclass(frozen=True)
class LongDocument:
    """One contiguous window at the start of an indexed Harrier document."""

    cell: str
    index: int
    tokens: np.ndarray

    @property
    def prompt(self) -> np.ndarray:
        return self.tokens[:PROMPT_LENGTH]

    @property
    def reference(self) -> np.ndarray:
        return self.tokens[PROMPT_LENGTH:]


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


class _CompactRoutes(Protocol):
    rows: tuple[np.ndarray, ...]


class _TrainingInput(Protocol):
    """CPU TrainingInputBatch with compact RoutedExpertRows after SkyRL finalizes credit."""

    metadata: Mapping[str, Any] | None
    routed_expert_rows: _CompactRoutes | None

    def get(self, key: str) -> Any: ...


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


def skyrl_replay(data: _TrainingInput, *, max_staleness_steps: int) -> OnlineBatch:
    """Consume a finalized SkyRL by-value optimizer batch before data-parallel dispatch.

    Prompt padding is on the left and response padding on the right. Keep masked
    response tokens in the context. Remove whole-row DP clones from the token ledger.
    """
    if data.get("rewards") is not None or data.get("loop_advantages") is not None:
        raise ValueError("SkyRL must finalize advantages and drop reward and loop inputs first")
    unsupported = (
        "teacher_action_log_probs",
        "teacher_topk_indices",
        "student_topk_indices",
        "ftpo_weights",
        "pair_roles",
    )
    if any(data.get(key) is not None for key in unsupported):
        raise ValueError("Mochi PPO does not support distillation, FTPO or preference targets")
    required = (
        "sequences",
        "attention_mask",
        "response_mask",
        "loss_mask",
        "advantages",
        "rollout_logprobs",
        "rollout_staleness",
    )
    if any(data.get(key) is None for key in required) or data.routed_expert_rows is None:
        raise ValueError("Missing finalized SkyRL tensors or compact expert routes")
    tokens, attention, response, mask, advantages, behavior, staleness = (np.asarray(data.get(key)) for key in required)
    routes = data.routed_expert_rows.rows
    meta = data.metadata or {}
    batch, width = tokens.shape
    prompt_width = width - response.shape[1]
    size = batch - int(meta.get("pad_size", 0))
    if not 0 < size <= batch or len(routes) != batch or np.any(mask[size:]):
        raise ValueError("Inconsistent batch size, route count or DP padding")
    if attention.shape != tokens.shape or response.shape != (batch, meta.get("response_length")) or prompt_width <= 0:
        raise ValueError("Expected one prompt and response per SkyRL row")
    prompts = attention[:, :prompt_width]
    if (
        not np.array_equal(response, attention[:, prompt_width:])
        or not np.all((attention == 0) | (attention == 1))
        or np.any(prompts[:, 1:] < prompts[:, :-1])
        or np.any(response[:, 1:] > response[:, :-1])
    ):
        raise ValueError("Expected left-padded prompts and right-padded responses")
    if any(x.shape != response.shape for x in (advantages, behavior, staleness, mask)) or np.any(mask[response == 0]):
        raise ValueError("Invalid response channels or nonzero loss on padding")

    def channel(key: str, i: int, n: int) -> np.ndarray | None:
        values = data.get(key)
        if values is None:
            return None
        if values.shape[:2] != response.shape:
            raise ValueError(f"Misaligned SkyRL channel {key}")
        return _frozen(values[i, :n])

    rows, ages = [], []
    for i in range(size):
        start = prompt_width - int(prompts[i].sum())
        n = int(response[i].sum())
        ages.append(_frozen(staleness[i, :n]))
        rows.append(
            ReplayRow(
                tokens=_frozen(tokens[i, start : prompt_width + n]),
                loss_mask=_frozen(mask[i, :n]),
                advantages=_frozen(advantages[i, :n]),
                old_logprobs=channel("action_log_probs", i, n),
                rollout_logprobs=_frozen(behavior[i, :n]),
                replay_experts=_frozen(routes[i]),
                correction_weights=channel("correction_weights", i, n),
                score_topk_indices=channel("score_topk_indices", i, n),
                score_behavior_logprobs=channel("score_behavior_logprobs", i, n),
                score_old_logprobs=channel("score_old_logprobs", i, n),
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
