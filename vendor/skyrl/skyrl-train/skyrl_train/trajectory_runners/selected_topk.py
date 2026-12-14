"""Align generated behavior-policy candidates with admitted training tokens."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch

from skyrl_train.distillation import INVALID_TOPK_INDEX
from skyrl_train.trajectory_runners.types import TrajectoryBatch

PROBABILITY_TOLERANCE = 1e-4


class AlignedStudentTopK(NamedTuple):
    indices: np.ndarray
    topk_logprobs: np.ndarray


def _check_token_ids(ids: np.ndarray) -> None:
    if not np.issubdtype(ids.dtype, np.integer) or not np.can_cast(ids.dtype, np.int64):
        raise ValueError("candidate IDs must be integers representable as int64")


def align_student_topk(
    response_ids: Sequence[int],
    loss_mask: Sequence[int],
    generated_ids: Sequence[int],
    candidate_ids: Sequence[Sequence[int]] | None,
    candidate_scores: Sequence[Sequence[float]] | None,
) -> AlignedStudentTopK | None:
    """Return aligned rows, or no evidence if candidates cannot be trusted."""
    if (candidate_ids is None) != (candidate_scores is None):
        raise ValueError("student top-K IDs and behavior scores must be provided together")
    if candidate_ids is None:
        return None
    if len(response_ids) != len(loss_mask):
        raise ValueError("student top-K alignment requires response IDs and loss mask to have equal length")
    if len(generated_ids) != len(candidate_ids) or len(candidate_scores) != len(candidate_ids):
        raise ValueError("student top-K candidate rows must align with generated IDs")
    if len(candidate_ids) == 0:
        return None
    if list(generated_ids) != [token_id for token_id, keep in zip(response_ids, loss_mask, strict=True) if keep]:
        return None
    candidate_ids_array = np.asarray(candidate_ids)
    candidate_scores_array = np.asarray(candidate_scores, dtype=np.float32)
    if candidate_ids_array.ndim != 2 or candidate_scores_array.shape != candidate_ids_array.shape:
        raise ValueError("student top-K candidate widths must agree across tokens")
    width = candidate_ids_array.shape[1]
    if not width:
        raise ValueError("student top-K candidate width must be positive")
    _check_token_ids(candidate_ids_array)
    id_dtype = (
        np.int32
        if candidate_ids_array.min() >= np.iinfo(np.int32).min and candidate_ids_array.max() <= np.iinfo(np.int32).max
        else np.int64
    )
    # A single-turn response usually already has aligned contiguous numeric
    # rows. Only masked or tool positions need padding.
    if len(response_ids) == len(generated_ids):
        return AlignedStudentTopK(
            np.ascontiguousarray(candidate_ids_array, dtype=id_dtype),
            np.ascontiguousarray(candidate_scores_array),
        )
    aligned_ids = np.full((len(response_ids), width), INVALID_TOPK_INDEX, dtype=id_dtype)
    aligned_scores = np.zeros((len(response_ids), width), dtype=np.float32)
    generated_positions = np.flatnonzero(loss_mask)
    aligned_ids[generated_positions] = candidate_ids_array
    aligned_scores[generated_positions] = candidate_scores_array
    return AlignedStudentTopK(aligned_ids, aligned_scores)


def collate_response_topk(
    batch: TrajectoryBatch, response_mask: torch.Tensor, top_k: int | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad exact candidate IDs and sampler logprobs to [batch, response, K].

    Tool observations occupy response offsets but never contribute candidates.
    The returned selection mask excludes both observations and response padding.
    """
    if top_k is None or top_k <= 0:
        raise ValueError("student-selected scoring requires a positive top_k")
    responses = batch["response_ids"]
    masks = batch["loss_masks"]
    ids = batch.get("student_topk_indices")
    scores = batch.get("behavior_topk_logprobs")
    sampled = batch.get("rollout_logprobs")
    if ids is None or scores is None:
        raise ValueError("student-selected scoring requires rollout top-K indices and behavior logprobs")
    size, width = response_mask.shape
    if any(len(rows) != size for rows in (responses, masks, ids, scores)) or (
        sampled is not None and len(sampled) != size
    ):
        raise ValueError("student-selected rollout fields must align with trajectories")

    index_dtype = torch.int32 if all(np.can_cast(row.dtype, np.int32) for row in ids) else torch.long
    indices = torch.full((size, width, top_k), INVALID_TOPK_INDEX, dtype=index_dtype)
    behavior = torch.full_like(indices, torch.nan, dtype=torch.float32)
    selected = torch.zeros_like(response_mask, dtype=torch.bool)
    for row, tokens in enumerate(responses):
        length = len(tokens)
        if ids[row].shape != (length, top_k) or scores[row].shape != (length, top_k):
            raise ValueError("candidate width and response length must match the training request")
        _check_token_ids(ids[row])
        mask = np.asarray(masks[row])
        if length > width or mask.shape != (length,) or not np.isin(mask, (0, 1)).all():
            raise ValueError("student-selected loss masks must align with response tokens")
        # Keep validation scratch space to one response even for long packed batches.
        active = mask.astype(bool)
        candidates = ids[row][active]
        values = scores[row][active].astype(np.float32, copy=False)
        ordered = np.sort(candidates, axis=-1)
        if (candidates < 0).any() or (ordered[:, 1:] == ordered[:, :-1]).any():
            raise ValueError("trainable candidate IDs must be nonnegative and unique")
        if not np.isfinite(values).all() or (values > 0).any():
            raise ValueError("trainable candidate scores must be finite and nonpositive")
        if (np.exp(values).sum(-1) > 1 + PROBABILITY_TOLERANCE).any():
            raise ValueError("candidate scores must be finite full-vocabulary log probabilities")
        if sampled is not None:
            rows, cols = np.nonzero(candidates == np.asarray(tokens)[active, None])
            chosen = np.asarray(sampled[row])
            if chosen.shape != (length,):
                raise ValueError("sampled scores must align with response tokens")
            if not np.allclose(values[rows, cols], chosen[active][rows], rtol=0, atol=PROBABILITY_TOLERANCE):
                raise ValueError("behavior top-k and sampled scores disagree for the same token IDs")
        positions = torch.from_numpy(np.flatnonzero(active))
        selected[row, positions] = True
        indices[row, positions] = torch.as_tensor(candidates, dtype=index_dtype)
        behavior[row, positions] = torch.from_numpy(values)
    return indices, behavior, selected
