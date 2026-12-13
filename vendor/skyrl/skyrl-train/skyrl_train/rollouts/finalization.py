"""Finalize trajectory metadata, rewards, and token alignment metrics."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from skyrl_train.metric_names import (
    TIS_ALIGNED_TOKENS_METRIC,
    TIS_ALIGNMENT_ALERT_METRIC,
    TIS_ALIGNMENT_FAIL_COUNT_METRIC,
    TIS_EXACT_MATCH_FRACTION_METRIC,
    TIS_UNALIGNED_FRACTION_METRIC,
)
from skyrl_train.trajectory_runners.types import TrajectoryBatch, TrajectoryRequestBatch
from skyrl_train.trajectory_runners.trajectory_reward_shaping import shape_trajectory_rewards
from skyrl_train.rollouts.loop_judge import LoopJudgeCallback
from skyrl_train.rollout_observability import rollout_phase


def propagate_teacher_routes(input_batch: TrajectoryRequestBatch, output: TrajectoryBatch) -> None:
    """Carry explicit dataset routing through a trajectory-runner boundary."""
    route_keys = [row.teacher_route for row in input_batch.metadata]
    if not any(key is not None for key in route_keys):
        return
    if any(key is None for key in route_keys):
        raise ValueError("teacher_route must be present on every request row when teacher routing is used")

    if any(not isinstance(route_key, str) or not route_key.strip() for route_key in route_keys):
        raise ValueError("teacher_route must be a non-empty string on every request row")
    request_ids = input_batch.trajectory_ids
    output_ids = output.get("trajectory_ids")
    if request_ids is not None and output_ids is not None:
        if len(request_ids) != len(route_keys):
            raise ValueError("request trajectory IDs must align with teacher routes")
        routes_by_id = {(item.instance_id, item.repetition_id): key for item, key in zip(request_ids, route_keys)}
        if len(routes_by_id) != len(request_ids):
            raise ValueError("request trajectory IDs must be unique to map teacher routes")
        route_keys = [routes_by_id[(item.instance_id, item.repetition_id)] for item in output_ids]
    if len(route_keys) != len(output["response_ids"]):
        raise ValueError("teacher_route rows must align with trajectory runner output rows")

    output_route_keys = output.get("teacher_route_keys")
    if output_route_keys is not None and output_route_keys != route_keys:
        raise ValueError("trajectory runner output teacher_route_keys do not match request metadata")
    output["teacher_route_keys"] = route_keys


def propagate_data_sources(input_batch: TrajectoryRequestBatch, output: TrajectoryBatch) -> None:
    """Keep request source labels aligned with whole or step-wise rollout rows."""
    sources = [row.data_source for row in input_batch.metadata]

    request_ids = input_batch.trajectory_ids
    output_ids = output.get("trajectory_ids")
    if request_ids is None or output_ids is None:
        if len(sources) == len(output["response_ids"]):
            output["data_sources"] = sources
        return
    if len(request_ids) != len(sources) or len(output_ids) != len(output["response_ids"]):
        raise ValueError("trajectory IDs and source labels must align with their rows")
    sources_by_id = {(item.instance_id, item.repetition_id): source for item, source in zip(request_ids, sources)}
    if len(sources_by_id) != len(request_ids):
        raise ValueError("request trajectory IDs must be unique to map source labels")
    try:
        output["data_sources"] = [sources_by_id[(item.instance_id, item.repetition_id)] for item in output_ids]
    except KeyError as error:
        raise ValueError("output trajectory ID has no matching request source label") from error


def finalize_trajectory_batch(
    input_batch: TrajectoryRequestBatch,
    output: TrajectoryBatch,
    config: Mapping[str, Any],
) -> TrajectoryBatch:
    """Attach request identity, apply rewards, and record token alignment."""
    trajectory_ids = input_batch.trajectory_ids
    if trajectory_ids is not None and output.get("trajectory_ids") is None:
        if len(trajectory_ids) != len(output["response_ids"]):
            raise ValueError("trajectory runner output rows must align with request trajectory IDs")
        output["trajectory_ids"] = list(trajectory_ids)
    propagate_teacher_routes(input_batch, output)
    metrics = output.get("rollout_metrics") or {}
    for row in input_batch.metadata:
        for key in row.metric_tags:
            metrics[key] = metrics.get(key, 0) + 1
    output["rollout_metrics"] = metrics
    with rollout_phase("finalize"):
        shape_trajectory_rewards(output, config.get("trajectory_reward_shaping"))
        add_alignment_metrics(output)
    return output


async def judge_trajectory_batch(
    input_batch: TrajectoryRequestBatch,
    output: TrajectoryBatch,
    loop_judge: LoopJudgeCallback,
) -> None:
    """Apply the loop judge after shaping, before the batch is admitted.

    Judging charges terminal rewards of verified failures, so it runs after
    static shaping and before any consumer reads the rewards.
    """
    await loop_judge.apply(input_batch, output)


def retain_score_probe(batch: TrajectoryBatch, limit: int) -> None:
    """Replace dense candidates with evenly spaced, loss-eligible response positions after judging."""
    indices = batch.pop("student_topk_indices", None)
    scores = batch.pop("behavior_topk_logprobs", None)
    positions, selected_ids, selected_scores = [], [], []
    for row, mask in enumerate(batch["loss_masks"]):
        valid = np.flatnonzero(mask)
        count = min(len(valid), limit)
        chosen = valid[np.linspace(0, len(valid) - 1, count, dtype=np.int64)] if count else valid
        if count and (indices is None or scores is None):
            raise ValueError("Score-centering probe omitted behavior evidence for trainable tokens")
        positions.append(chosen.astype(np.int32))
        selected_ids.append(None if indices is None else indices[row][chosen])
        selected_scores.append(None if scores is None else scores[row][chosen])
    batch["score_probe_positions"] = positions
    batch["score_probe_indices"] = selected_ids
    batch["score_probe_logprobs"] = selected_scores


def add_alignment_metrics(output: TrajectoryBatch) -> None:
    """Expose alignment health implied by the ``TrajectoryBatch`` contract.

    A runner that returns rollout logprobs promises they are position-aligned
    with its response IDs. That direct token-in/token-out path is exact by
    construction. Preserve metrics that a runner supplied.
    """
    rollout_logprobs = output.get("rollout_logprobs")
    if rollout_logprobs is None:
        return

    rollout_metrics = output.get("rollout_metrics") or {}
    if TIS_ALIGNED_TOKENS_METRIC in rollout_metrics:
        return

    response_ids = output["response_ids"]
    loss_masks = output["loss_masks"]
    if not (len(response_ids) == len(loss_masks) == len(rollout_logprobs)):
        raise ValueError("response IDs, loss masks, and rollout logprobs must have the same batch size")

    aligned_tokens = 0
    for sample_response_ids, sample_loss_mask, sample_logprobs in zip(response_ids, loss_masks, rollout_logprobs):
        if not (len(sample_response_ids) == len(sample_loss_mask) == len(sample_logprobs)):
            raise ValueError("rollout logprobs must align one-for-one with response IDs and loss masks")
        aligned_tokens += sum(bool(value) for value in sample_loss_mask)

    rollout_metrics.update(
        {
            TIS_ALIGNED_TOKENS_METRIC: float(aligned_tokens),
            TIS_EXACT_MATCH_FRACTION_METRIC: 1.0 if aligned_tokens else 0.0,
            TIS_UNALIGNED_FRACTION_METRIC: 0.0,
            TIS_ALIGNMENT_FAIL_COUNT_METRIC: 0.0,
            TIS_ALIGNMENT_ALERT_METRIC: 0.0,
        }
    )
    output["rollout_metrics"] = rollout_metrics
