"""Keep exact behavior-policy top-K IDs without relying on decoded token strings."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import NamedTuple, Protocol

import numpy as np


# These fields travel only over the native Python/Ray chat boundary.
CHAT_TOPK_WIDTH_KEY = "response_topk_width"
CHOICE_TOPK_KEY = "response_topk"


class FlatResponseLogprobs(Protocol):
    """Row t spans [start_indices[t], end_indices[t]) in both flat arrays.

    Each generated token contributes its sampled ID and log probability,
    then K candidate IDs and their full-vocabulary log probabilities.
    """

    start_indices: list[int]
    end_indices: list[int]
    token_ids: list[int]
    logprobs: list[float]


class ResponseTopK(NamedTuple):
    """Sampled scores [T] and candidate IDs and scores [T, K] in response token order."""

    sampled_logprobs: list[float]
    topk_indices: np.ndarray
    topk_logprobs: np.ndarray

    def aligned(self, tokens: int, width: int) -> bool:
        return (
            len(self.sampled_logprobs) == tokens
            and self.topk_indices.shape == (tokens, width)
            and self.topk_logprobs.shape == (tokens, width)
        )


def select_flat_response_topk(
    flat: FlatResponseLogprobs | None,
    response_ids: list[int],
    top_k: int,
    requested_ids: list[int] | None = None,
) -> ResponseTopK:
    """Read vLLM's sampled column and K candidates, preserving explicit ID order.

    For natural top K, sort ties by token ID within vLLM's candidate set.
    """
    if flat is None:
        if response_ids:
            raise ValueError("vLLM omitted sampled response logprobs")
        # Publication can abort the request before the first token.
        return ResponseTopK([], np.empty((0, top_k), np.int32), np.empty((0, top_k), np.float32))
    stride = top_k + 1
    starts = np.arange(len(response_ids), dtype=np.int64) * stride
    if (
        top_k <= 0
        or len(flat.token_ids) != len(response_ids) * stride
        or len(flat.logprobs) != len(flat.token_ids)
        or not np.array_equal(flat.start_indices, starts)
        or not np.array_equal(flat.end_indices, starts + stride)
    ):
        raise ValueError("vLLM flat response logprobs do not match the requested candidate width")
    ids = np.asarray(flat.token_ids, dtype=np.int64).reshape(-1, stride)
    scores = np.asarray(flat.logprobs, dtype=np.float32).reshape(-1, stride)
    if not np.array_equal(ids[:, 0], response_ids):
        raise ValueError("vLLM flat sampled token IDs do not match the response")
    if np.any(ids < 0) or not np.isfinite(scores).all() or np.any(scores > 0):
        raise ValueError("vLLM flat response requires nonnegative IDs and finite nonpositive logprobs")
    if requested_ids is not None:
        if len(requested_ids) != top_k or not np.all(ids[:, 1:] == np.asarray(requested_ids)):
            raise ValueError("vLLM flat response omitted requested token IDs or changed their order")
        head_ids, head_scores = ids[:, 1:], scores[:, 1:]
    else:
        # Skip the sampled column even when its score ties the cutoff.
        order = np.lexsort((ids[:, 1:], -scores[:, 1:]), axis=-1) + 1
        head_ids = np.take_along_axis(ids, order, axis=1)
        head_scores = np.take_along_axis(scores, order, axis=1)
    dtype = np.int32 if ids.size == 0 or ids.max() <= np.iinfo(np.int32).max else np.int64
    return ResponseTopK(
        scores[:, 0].tolist(), np.ascontiguousarray(head_ids, dtype=dtype), np.ascontiguousarray(head_scores)
    )


def select_response_topk(logprobs: Mapping[int, float], top_k: int, sampled_id: int) -> tuple[list[int], list[float]]:
    """Select the actual top K even when serving also reports the sampled token."""
    if top_k <= 0:
        raise ValueError("response top-K width must be positive")
    candidates = []
    for token_id, value in logprobs.items():
        if not isinstance(token_id, int) or token_id < 0:
            raise ValueError("response top-K requires exact non-negative token IDs")
        score = float(value)
        if not math.isfinite(score) or score > 0:
            raise ValueError("response top-K requires finite non-positive log probabilities")
        # The dictionary has K+1 entries only when the sample fell outside the head.
        if len(logprobs) == top_k + 1 and token_id == sampled_id:
            continue
        candidates.append((token_id, score))
    if len(candidates) != top_k:
        raise ValueError("vLLM response candidates do not match the requested top-K")
    selected = sorted(candidates, key=lambda item: (-item[1], item[0]))
    return [token_id for token_id, _ in selected], [score for _, score in selected]
