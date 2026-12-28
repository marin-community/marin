"""Small admission diagnostics that survive discarding a rollout's token payload."""

from dataclasses import dataclass

from rigging.telemetry.serialization import MAX_STRING_LENGTH
from skyrl_train.group_admission import AdmissionRejection
from skyrl_train.trajectory_runners.types import ERROR_IDENTITIES_KEY, TrajectoryBatch


CONSUMED_DISPOSITION = "consumed"


@dataclass(frozen=True)
class RowFailure:
    """A row's recorded exception type, with the category and operation of an error identity for that exception."""

    exception_type: str
    category: str | None
    operation: str | None


@dataclass(frozen=True)
class TrajectorySummary:
    uid: str
    row_index: int
    rollout_id: str | None
    task_id: str | None
    source: str | None
    exception_type: str | None
    failure_category: str | None
    failure_operation: str | None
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
    family: str | None
    batch_id: int
    policy_step: int
    trajectory_count: int
    primary_rejection: AdmissionRejection | None
    masked_reasons: tuple[tuple[str, int], ...]
    trajectories: tuple[TrajectorySummary, ...]


def prompt_data_source(prompt: dict) -> str | None:
    task_input = prompt.get("input")
    return task_input.metadata.data_source if task_input is not None else None


def _optional(value: str | None) -> str | None:
    """Map empty strings to None so record_event keeps the summary row.

    Rigging's telemetry drops ``None`` attributes but rejects empty strings, and a rejected
    attribute drops the whole ``rollout_rejected_trajectory`` event.
    """
    return value or None


def row_failure(batch: TrajectoryBatch, index: int) -> RowFailure | None:
    """Return a row's recorded failure, or None when the row recorded no exception."""
    exceptions = batch.get("exception_types")
    exception_type = _optional(exceptions[index]) if exceptions is not None else None
    if exception_type is None:
        return None
    identities = batch.get(ERROR_IDENTITIES_KEY)
    identity = identities[index] if identities is not None else None
    if identity is None or identity.exception_type != exception_type:
        return RowFailure(exception_type, None, None)
    return RowFailure(exception_type, identity.category.value, identity.operation)


def summarize_trajectories(batch: TrajectoryBatch, *, uid: str, source: str | None) -> tuple[TrajectorySummary, ...]:
    """Keep verdict metadata without retaining prompts, responses, or logprob arrays."""
    task_ids = batch.get("task_ids")
    rollout_ids = batch.get("rollout_ids")
    verifications = batch.get("verification_results")
    outcomes = batch.get("task_outcomes")
    stops = batch.get("stop_reasons")
    excluded = batch.get("exclude_from_baseline")
    final_rows = batch.get("is_last_step")
    summaries = []
    for index, (response, mask) in enumerate(zip(batch["response_ids"], batch["loss_masks"], strict=True)):
        verification = verifications[index] if verifications is not None else None
        failure = row_failure(batch, index)
        reason = verification.reason if verification is not None else None
        # Bound summaries before the buffer RPC; they outlive the token payload.
        reason_bytes = reason.encode() if reason else b""
        summaries.append(
            TrajectorySummary(
                uid=uid,
                row_index=index,
                rollout_id=rollout_ids[index] if rollout_ids is not None else None,
                task_id=_optional(task_ids[index]) if task_ids is not None else None,
                source=source,
                exception_type=failure.exception_type if failure is not None else None,
                failure_category=failure.category if failure is not None else None,
                failure_operation=failure.operation if failure is not None else None,
                grade_reason=reason_bytes[:MAX_STRING_LENGTH].decode(errors="ignore") or None,
                grade_reason_truncated=len(reason_bytes) > MAX_STRING_LENGTH,
                grade_status=_optional(outcomes[index].value) if outcomes is not None else None,
                verifier_status=_optional(verification.status.value) if verification is not None else None,
                stop_reason=_optional(stops[index]) if stops is not None else None,
                has_loss_tokens=any(mask),
                baseline_eligible=not excluded[index] if excluded is not None else True,
                is_last_step=final_rows[index] if final_rows is not None else True,
                response_tokens=len(response),
            )
        )
    return tuple(summaries)
