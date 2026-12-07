# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Async enrichment: qc_drop (known-defective task pruning via TaskKey).

Supports two drop-QC approaches:
- ``qc_panel``: reads the stored Stage 7 ``qc_review`` (SAMPLE or FULL) panel
  verdicts, joins each evidence row to its task row by canonical ``TaskKey``
  (``<source_id>::<task_id>``), and drops rows matching ``drop_verdicts``
  (default ``bad`` / ``some_issues``).
- ``math_grader_replies``: runs PR #12956 per-task math-grader reply checks
  over eligible in-process Verifyit math tasks in ``tasks.parquet`` and drops
  rows whose grader fails any control check.

Both approaches hand off to the canonical ``atlas-improve`` flow: selective
revocation of ``dedup`` + downstream, a fresh ``dedup`` receipt over the pruned
tasks (prompts, answers, and graders never edited), and a re-queue of the
remaining stages while the prior frozen Available load keeps serving.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.task_key import parse_task_key

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.enrichment.math_grader_qc import evaluate_math_grader_replies
from experiments.post_training.atlas_v2.models import (
    DEFAULT_STORAGE_ROOT,
    IntegrityError,
    PrerequisiteMissingError,
    RevocationEvent,
    SourceStatus,
    StageName,
    StageReceipt,
    TaskSpec,
    slug,
)
from experiments.post_training.atlas_v2.stages.dedup import (
    DEFAULT_DEDUP_VERSION,
    dedup_fingerprint_and_tag,
    dedup_output_ref,
    write_dedup_outputs,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

QC_DROP_LEASE_TTL = 300
DEFAULT_DROP_VERDICTS: tuple[str, ...] = ("bad", "some_issues")


class QcDropApproach(StrEnum):
    """Drop-QC strategy used to identify defective task rows for pruning."""

    QC_PANEL = "qc_panel"
    MATH_GRADER_REPLIES = "math_grader_replies"


@dataclass(frozen=True)
class QcDropResult:
    source_id: str
    dropped_task_keys: list[str]
    retained_tasks: int
    parent_tasks: int
    new_dedup_receipt: StageReceipt
    drop_list_uri: str
    drop_list_sha256: str
    revocation_event: RevocationEvent
    approach: QcDropApproach = QcDropApproach.QC_PANEL
    check_failure_counts: dict[str, int] = field(default_factory=dict)


def _panel_row_verdict(row: dict[str, Any]) -> str:
    """Resolve a panel row's effective verdict, requiring a verdict or defective column."""
    verdict = row.get("verdict")
    if isinstance(verdict, str) and verdict.strip():
        return verdict.strip().lower()
    defective = row.get("defective")
    if defective is not None:
        return "bad" if bool(defective) else "good"
    raise IntegrityError(
        f"QC panel row for task {row.get('task_id')!r} has neither a 'verdict' nor a 'defective' column"
    )


def compute_qc_drop_keys(
    *,
    source_id: str,
    panel_rows: list[dict[str, Any]],
    drop_verdicts: tuple[str, ...] = DEFAULT_DROP_VERDICTS,
) -> list[str]:
    """Compute the exact canonical TaskKey drop list from stored QC panel evidence rows."""
    drop_verdicts = tuple(v.strip().lower() for v in drop_verdicts)
    if not drop_verdicts or any(not v for v in drop_verdicts):
        raise ValueError("drop_verdicts must be non-empty and contain no blank values")

    dropped: list[str] = []
    seen_keys: set[str] = set()
    for row in panel_rows:
        raw_key = row.get("task_key")
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise IntegrityError(f"QC panel row for task {row.get('task_id')!r} is missing its task_key column")
        # Strict canonical TaskKey round-trip: parse -> re-format -> equal.
        try:
            key = parse_task_key(raw_key)
        except ValueError as exc:
            raise IntegrityError(f"QC panel task_key {raw_key!r} is not a canonical TaskKey: {exc}") from exc
        if key.format() != raw_key:
            raise IntegrityError(f"QC panel task_key {raw_key!r} is not canonically formatted")
        if key.source_id != source_id:
            raise IntegrityError(f"QC panel task_key {raw_key!r} does not belong to source {source_id!r}")
        row_task_id = str(row.get("task_id", ""))
        if row_task_id != key.task_id:
            raise IntegrityError(f"QC panel task_key {raw_key!r} does not match its row task_id {row_task_id!r}")
        if key.format() in seen_keys:
            raise IntegrityError(f"QC panel contains duplicate task_key {raw_key!r}")
        seen_keys.add(key.format())

        if _panel_row_verdict(row) in drop_verdicts:
            dropped.append(key.format())
    return dropped


def verify_pruned_subset_integrity(
    *,
    parent_tasks: list[TaskSpec],
    retained_tasks: list[TaskSpec],
    dropped_task_ids: set[str],
) -> None:
    """Assert retained == parent minus the dropped ids, with every row byte-identical to its parent row.

    Guards both directions: no dropped row may survive in the pruned output and no retained
    row may be a new or edited (prompt/answer/grader) row.
    """
    expected = [t for t in parent_tasks if t.task_id not in dropped_task_ids]
    if not expected:
        raise IntegrityError("qc_drop would drop 100% of the source's tasks; refusing to prune an empty retained set")
    if [t.task_id for t in retained_tasks] != [t.task_id for t in expected]:
        leaked = sorted({t.task_id for t in retained_tasks} & dropped_task_ids)
        missing = sorted({t.task_id for t in expected} - {t.task_id for t in retained_tasks})
        extra = sorted({t.task_id for t in retained_tasks} - {t.task_id for t in expected})
        raise IntegrityError(
            f"qc_drop retained set diverges from parent minus drop list "
            f"(leaked={leaked}, missing={missing}, extra={extra})"
        )

    parent_by_id = {t.task_id: t for t in parent_tasks}
    if len(parent_by_id) != len(parent_tasks):
        raise IntegrityError("Parent tasks.parquet contains duplicate task_ids")

    for retained in retained_tasks:
        parent = parent_by_id[retained.task_id]
        if retained.prompt != parent.prompt:
            raise IntegrityError(f"Retained task {retained.task_id!r} modified prompt text (forbidden in qc_drop)")
        if retained.reference_solution != parent.reference_solution:
            raise IntegrityError(
                f"Retained task {retained.task_id!r} modified reference_solution (forbidden in qc_drop)"
            )
        if retained.grader_type != parent.grader_type or retained.grader_config != parent.grader_config:
            raise IntegrityError(f"Retained task {retained.task_id!r} modified grader contract (forbidden in qc_drop)")


def run_qc_drop(
    *,
    db: AtlasDb,
    store: ObjectStore,
    source_id: str,
    stage_commit_sha: str,
    approach: QcDropApproach = QcDropApproach.QC_PANEL,
    drop_verdicts: tuple[str, ...] = DEFAULT_DROP_VERDICTS,
    run_id: UUID | None = None,
    iris_job_id: str | None = None,
    storage_root: str = DEFAULT_STORAGE_ROOT,
) -> QcDropResult:
    """Prune known-defective task rows from an Available source's tasks.parquet and hand off to atlas-improve.

    The pruned parquet replaces the Stage 4 dedup output: the old dedup receipt is revoked
    (cascading through commit_db and demoting the source to Pending) and a fresh dedup
    receipt pointing at the pruned output is recorded with full qc_drop provenance plus an
    immutable audit event. The prior frozen load keeps serving; stages 5..9 are left due
    for the next improve/worker pass over the source.
    """
    effective_run_id = run_id or uuid4()

    row = db.get_registry_row(source_id)
    if row is None:
        raise PrerequisiteMissingError(f"Unknown source_id: {source_id!r}")
    if row.status != SourceStatus.AVAILABLE:
        raise PrerequisiteMissingError(f"qc_drop requires source {source_id!r} to be Available")

    receipts = db.get_valid_receipts(source_id)
    required: tuple[StageName, ...] = (
        (StageName.DEDUP, StageName.QC_REVIEW, StageName.COMMIT_DB)
        if approach == QcDropApproach.QC_PANEL
        else (StageName.DEDUP, StageName.COMMIT_DB)
    )
    missing = [s.value for s in required if s not in receipts]
    if missing:
        raise PrerequisiteMissingError(f"Source {source_id!r} missing valid receipts: {missing}")

    parent_receipt = receipts[StageName.DEDUP]
    parent_tasks = [
        TaskSpec.from_row(r)
        for r in store.read_parquet_verified(
            str(parent_receipt.output_ref["tasks_uri"]),
            expected_sha256=str(parent_receipt.output_ref["tasks_sha256"]),
        )
    ]

    check_failure_counts: dict[str, int] = {}
    drop_list_extra: dict[str, Any] = {}
    input_pin_extra: dict[str, Any] = {}
    output_ref_extra: dict[str, Any] = {}

    if approach == QcDropApproach.QC_PANEL:
        qc_receipt = receipts[StageName.QC_REVIEW]
        panel_rows = store.read_parquet_verified(
            str(qc_receipt.output_ref["panel_uri"]),
            expected_sha256=str(qc_receipt.output_ref["panel_sha256"]),
        )
        dropped_keys = compute_qc_drop_keys(source_id=source_id, panel_rows=panel_rows, drop_verdicts=drop_verdicts)
        if not dropped_keys:
            raise ValueError(
                f"QC panel for {source_id!r} flagged no tasks under drop verdicts "
                f"{list(drop_verdicts)}; nothing to drop"
            )
        drop_list_extra = {
            "drop_verdicts": list(drop_verdicts),
            "qc_receipt_id": str(qc_receipt.receipt_id),
            "qc_tier": qc_receipt.output_ref.get("qc_tier"),
        }
        input_pin_extra = {"qc_receipt_id": str(qc_receipt.receipt_id)}
        revoked_reason = (
            f"qc_drop pruning {len(dropped_keys)} task(s) with QC verdicts "
            f"{list(drop_verdicts)} @ {stage_commit_sha[:10]}"
        )
        audit_reason = (
            f"dropped {len(dropped_keys)}/{len(parent_tasks)} task(s) with QC verdicts "
            f"{list(drop_verdicts)}; dedup receipt replaced, stages 5..9 due for re-run"
        )
    elif approach == QcDropApproach.MATH_GRADER_REPLIES:
        report = evaluate_math_grader_replies(source_id=source_id, tasks=parent_tasks)
        if report.checked_math_tasks == 0:
            raise ValueError(
                f"Source {source_id!r} has no eligible in-process math tasks for math_grader_replies drop-QC"
            )
        dropped_keys = report.dropped_task_keys
        if not dropped_keys:
            raise ValueError(
                f"math_grader_replies checked {report.checked_math_tasks} task(s) for {source_id!r} "
                "and found no defective math graders; nothing to drop"
            )
        check_failure_counts = report.check_failure_counts
        drop_list_extra = {
            "math_grader_qc": {
                "checked_math_tasks": report.checked_math_tasks,
                "skipped_non_math_tasks": report.skipped_non_math_tasks,
                "check_failure_counts": check_failure_counts,
                "task_failures": {f.task_key: list(f.failed_checks) for f in report.failures},
            }
        }
        input_pin_extra = {
            "math_grader_checked_tasks": report.checked_math_tasks,
            "math_grader_check_failure_counts": check_failure_counts,
        }
        if (qc_receipt := receipts.get(StageName.QC_REVIEW)) is not None:
            input_pin_extra["qc_receipt_id"] = str(qc_receipt.receipt_id)
        output_ref_extra = {"qc_drop_check_failure_counts": check_failure_counts}
        revoked_reason = (
            f"qc_drop ({approach.value}) pruning {len(dropped_keys)} task(s) "
            f"({check_failure_counts}) @ {stage_commit_sha[:10]}"
        )
        audit_reason = (
            f"dropped {len(dropped_keys)}/{len(parent_tasks)} task(s) via {approach.value} "
            f"({check_failure_counts}); dedup receipt replaced, stages 5..9 due for re-run"
        )
    else:
        raise ValueError(f"Unsupported qc_drop approach: {approach!r}")

    dropped_task_ids = {parse_task_key(k).task_id for k in dropped_keys}
    unknown = sorted(dropped_task_ids - {t.task_id for t in parent_tasks})
    if unknown:
        raise IntegrityError(f"QC panel drop list references task_ids absent from parent tasks.parquet: {unknown}")

    retained_tasks = [t for t in parent_tasks if t.task_id not in dropped_task_ids]
    verify_pruned_subset_integrity(
        parent_tasks=parent_tasks,
        retained_tasks=retained_tasks,
        dropped_task_ids=dropped_task_ids,
    )

    dedup_out = dedup_fingerprint_and_tag(retained_tasks)
    out_prefix = str(StoragePath.parse(storage_root) / "qc_drop" / slug(source_id) / str(effective_run_id))
    tasks_uri, tasks_sha256, fp_uri, fp_sha256 = write_dedup_outputs(store, out_prefix=out_prefix, dedup_out=dedup_out)
    drop_list_payload = {
        "source_id": source_id,
        "approach": approach.value,
        "dropped_task_keys": sorted(dropped_keys),
        "dropped_count": len(dropped_keys),
        "parent_dedup_receipt_id": str(parent_receipt.receipt_id),
        "parent_tasks_sha256": str(parent_receipt.output_ref["tasks_sha256"]),
        "parent_task_count": len(parent_tasks),
        "run_id": str(effective_run_id),
        **drop_list_extra,
    }
    drop_list_uri, drop_list_sha256 = store.write_json_immutable(
        prefix_join(out_prefix, "drop-list.json"), drop_list_payload
    )

    with db.stage_lease(
        source_id=source_id,
        stage=StageName.DEDUP,
        run_id=effective_run_id,
        iris_job_id=iris_job_id,
        ttl=QC_DROP_LEASE_TTL,
    ) as lock:
        with db.transaction() as tx:
            revocation_event = tx.revoke_stages(
                source_id=source_id,
                stages=[StageName.DEDUP],
                revoked_by_stage="qc_drop",
                revoked_reason=revoked_reason,
            )
            base_ref = dedup_output_ref(
                dedup_out,
                source_id=source_id,
                tasks_uri=tasks_uri,
                tasks_sha256=tasks_sha256,
                fp_uri=fp_uri,
                fp_sha256=fp_sha256,
                input_tasks=len(retained_tasks),
            )
            new_receipt = tx.insert_stage_receipt(
                source_id=source_id,
                stage=StageName.DEDUP,
                stage_commit_sha=stage_commit_sha,
                input_pin={
                    "qc_drop": True,
                    "qc_drop_approach": approach.value,
                    "drop_list_uri": drop_list_uri,
                    "drop_list_sha256": drop_list_sha256,
                    "dropped_task_keys": sorted(dropped_keys),
                    "dropped_count": len(dropped_keys),
                    "parent_dedup_receipt_id": str(parent_receipt.receipt_id),
                    "dedup_version": DEFAULT_DEDUP_VERSION,
                    **input_pin_extra,
                },
                output_ref=base_ref
                | {
                    "qc_drop_approach": approach.value,
                    "qc_drop_dropped_count": len(dropped_keys),
                    "qc_drop_parent_tasks": len(parent_tasks),
                    "qc_drop_parent_tasks_sha256": str(parent_receipt.output_ref["tasks_sha256"]),
                    **output_ref_extra,
                },
            )
            tx.record_source_audit_event(
                event_type="qc_drop",
                source_id=source_id,
                previous_status=SourceStatus.AVAILABLE.value,
                new_status=SourceStatus.PENDING.value,
                reason=audit_reason,
            )
            tx.release_source_lock(lock)

    return QcDropResult(
        source_id=source_id,
        dropped_task_keys=sorted(dropped_keys),
        retained_tasks=len(retained_tasks),
        parent_tasks=len(parent_tasks),
        new_dedup_receipt=new_receipt,
        drop_list_uri=drop_list_uri,
        drop_list_sha256=drop_list_sha256,
        revocation_event=revocation_event,
        approach=approach,
        check_failure_counts=check_failure_counts,
    )
