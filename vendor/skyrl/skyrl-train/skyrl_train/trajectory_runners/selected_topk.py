"""Align generated behavior-policy candidates with admitted training tokens."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch

from skyrl_train.distillation import INVALID_TOPK_INDEX
from skyrl_train.group_admission import validate_response_topk
from skyrl_train.trajectory_runners.types import TrajectoryBatch


class AlignedStudentTopK(NamedTuple):
    indices: np.ndarray
    topk_logprobs: np.ndarray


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
    if candidate_ids_array.dtype.kind not in "iu" or not np.can_cast(candidate_ids_array.dtype, np.int64):
        raise ValueError("candidate IDs must be integers representable as int64")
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


class ResponseTopKBatch(NamedTuple):
    indices: torch.Tensor
    logprobs: torch.Tensor
    mask: torch.Tensor


def collate_response_topk(
    batch: TrajectoryBatch, response_shape: tuple[int, int], top_k: int | None
) -> ResponseTopKBatch:
    """Pad exact candidate IDs and sampler logprobs to [batch, response, K].

    Each response needs [length, K] arrays for IDs and scores. Include rows
    for masked tool tokens. On loss tokens, observed sampled scores must
    agree with matching candidates. An omitted token may tie the lowest
    candidate. Their combined probability cannot exceed one. A shape or
    score mismatch raises ValueError.

    The output mask selects loss tokens. Outside the mask, IDs (int32 or
    int64) are -1 and scores (float32) are NaN.
    """
    validate_response_topk(batch, top_k)
    ids = batch["student_topk_indices"]
    scores = batch["behavior_topk_logprobs"]
    size, width = response_shape
    if len(ids) != size or any(len(row) > width for row in ids):
        raise ValueError("candidate rows must fit the padded responses")
    index_dtype = torch.int32 if all(np.can_cast(row.dtype, np.int32) for row in ids) else torch.long
    indices = torch.full((size, width, top_k), INVALID_TOPK_INDEX, dtype=index_dtype)
    behavior = torch.full_like(indices, torch.nan, dtype=torch.float32)
    selected = torch.zeros(response_shape, dtype=torch.bool)
    for row, mask in enumerate(batch["loss_masks"]):
        length = len(mask)
        selected[row, :length] = torch.as_tensor(mask, dtype=torch.bool)
        indices[row, :length] = torch.from_numpy(ids[row])
        behavior[row, :length] = torch.from_numpy(scores[row])
    indices.masked_fill_(~selected.unsqueeze(-1), INVALID_TOPK_INDEX)
    behavior.masked_fill_(~selected.unsqueeze(-1), torch.nan)
    return ResponseTopKBatch(indices, behavior, selected)
