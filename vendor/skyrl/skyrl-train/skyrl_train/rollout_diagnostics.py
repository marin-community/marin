"""Small admission diagnostics that survive discarding a rollout's token payload."""

import collections
from collections.abc import Sequence
from dataclasses import dataclass

from rigging.telemetry.serialization import MAX_STRING_LENGTH
from skyrl_train.group_admission import AdmissionRejection
from skyrl_train.trajectory_runners.types import TrajectoryBatch


CONSUMED_DISPOSITION = "consumed"


@dataclass(frozen=True)
class TrajectorySummary:
    uid: str
    row_index: int
    task_id: str | None
    source: str | None
    exception_type: str | None
    grade_reason: str | None
    grade_reason_truncated: bool
    grade_status: str | None
    verifier_status: str | None
    stop_reason: str | None
    has_loss_tokens: bool
    baseline_eligible: bool
    is_last_step: bool
    response_tokens: int


@dataclass(frozen=True)
class GroupDisposition:
    """One group's recorded fate, including diagnostics independent of its payload."""

    uid: str
    disposition: str
    tokens: int
    dwell_seconds: float | None
    source: str | None
    batch_id: int
    policy_step: int
    trajectory_count: int
    primary_rejection: AdmissionRejection | None
    masked_reasons: tuple[tuple[str, int], ...]
    trajectories: tuple[TrajectorySummary, ...]


def prompt_data_source(prompt: dict) -> str | None:
    task_input = prompt.get("input")
    return task_input.metadata.data_source if task_input is not None else None


def summarize_trajectories(batch: TrajectoryBatch, *, uid: str, source: str | None) -> tuple[TrajectorySummary, ...]:
    """Keep verdict metadata without retaining prompts, responses, or logprob arrays."""
    task_ids = batch.get("task_ids")
    exceptions = batch.get("exception_types")
    verifications = batch.get("verification_results")
    outcomes = batch.get("task_outcomes")
    stops = batch.get("stop_reasons")
    excluded = batch.get("exclude_from_baseline")
    final_rows = batch.get("is_last_step")
    summaries = []
    for index, (response, mask) in enumerate(zip(batch["response_ids"], batch["loss_masks"], strict=True)):
        verification = verifications[index] if verifications is not None else None
        reason = verification.reason if verification is not None else None
        # Bound summaries before the buffer RPC; they outlive the token payload.
        reason_bytes = reason.encode() if reason else b""
        summaries.append(
            TrajectorySummary(
                uid=uid,
                row_index=index,
                task_id=task_ids[index] if task_ids is not None else None,
                source=source,
                exception_type=exceptions[index] if exceptions is not None else None,
                grade_reason=reason_bytes[:MAX_STRING_LENGTH].decode(errors="ignore") or None,
                grade_reason_truncated=len(reason_bytes) > MAX_STRING_LENGTH,
                grade_status=outcomes[index].value if outcomes is not None else None,
                verifier_status=verification.status.value if verification is not None else None,
                stop_reason=stops[index] if stops is not None else None,
                has_loss_tokens=any(mask),
                baseline_eligible=not excluded[index] if excluded is not None else True,
                is_last_step=final_rows[index] if final_rows is not None else True,
                response_tokens=len(response),
            )
        )
    return tuple(summaries)


def baseline_exclusion_metrics(summaries: Sequence[TrajectorySummary]) -> dict[str, float]:
    """Count a trained batch's rows excluded from their group's baseline by exception type, and compare lengths.

    Excluded and included rows each report their mean response length when there are any. Summaries are recorded
    only with ``trainer.rollout_spans``; without them nothing is reported, so a zero count is always a measured one.
    """
    if not summaries:
        return {}
    excluded = [summary for summary in summaries if not summary.baseline_eligible]
    included = [summary for summary in summaries if summary.baseline_eligible]
    reasons = collections.Counter(summary.exception_type or "_unknown" for summary in excluded)
    metrics = {
        "async/baseline_excluded_count": len(excluded),
        **{f"async/baseline_excluded_count/{reason}": count for reason, count in sorted(reasons.items())},
    }
    for side, rows in (("excluded", excluded), ("included", included)):
        if rows:
            tokens = sum(row.response_tokens for row in rows)
            metrics[f"async/baseline_{side}_response_tokens_mean"] = tokens / len(rows)
    return metrics
