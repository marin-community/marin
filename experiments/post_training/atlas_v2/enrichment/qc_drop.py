# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Async enrichment: qc_drop (known-defective task pruning via TaskKey).

Reads the stored Stage 7 ``qc_review`` (SAMPLE or FULL) panel verdicts, joins each
evidence row to its task row by canonical ``TaskKey`` (``<source_id>::<task_id>``),
drops exactly the task rows whose verdict matches the configured drop policy
(default ``bad`` / ``some_issues``), and hands off to the canonical ``atlas-improve``
flow: selective revocation of ``dedup`` + downstream, a fresh ``dedup`` receipt over
the pruned tasks (prompts, answers, and graders never edited), and a re-queue of the
remaining stages while the prior frozen Available load keeps serving.
"""

from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.task_key import parse_task_key

from experiments.post_training.atlas_v2.db import AtlasDb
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
    DedupOutput,
    compute_grading_environment_evidence,
    dedup_fingerprint_and_tag,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

QC_DROP_LEASE_TTL = 300
DEFAULT_DROP_VERDICTS: tuple[str, ...] = ("bad", "some_issues")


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
    """Assert every retained row's task_key + prompt/answer/grader is an exact member of the parent."""
    if not retained_tasks:
        raise IntegrityError(
            "qc_drop would drop 100% of the source's tasks; refusing to prune an empty retained set"
        )

    parent_by_id = {t.task_id: t for t in parent_tasks}
    if len(parent_by_id) != len(parent_tasks):
        raise IntegrityError("Parent tasks.parquet contains duplicate task_ids")

    retained_ids = {t.task_id for t in retained_tasks}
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

    leaked = sorted(retained_ids & dropped_task_ids)
    if leaked:
        raise IntegrityError(f"qc_drop retained dropped task rows: {leaked}")


def _pruned_dedup_output_ref(
    *,
    dedup_out: DedupOutput,
    tasks_uri: str,
    tasks_sha256: str,
    fp_uri: str,
    fp_sha256: str,
    parent_tasks: int,
    dropped_count: int,
    parent_tasks_sha256: str,
) -> dict[str, Any]:
    meta = dedup_out.metadata
    return {
        "disposition": "pass",
        "tasks_uri": tasks_uri,
        "tasks_sha256": tasks_sha256,
        "fingerprints_uri": fp_uri,
        "fingerprints_sha256": fp_sha256,
        "input_tasks": parent_tasks - dropped_count,
        "unique_tasks": len(dedup_out.unique_tasks),
        "within_source_duplicates": dedup_out.duplicate_count,
        "shape_tags": meta.shape_tags,
        "requires_image": meta.requires_image,
        "grader_type": meta.grader_type,
        "shared_vs_separate_grader": meta.shared_vs_separate_grader,
        "grading_environment": compute_grading_environment_evidence(
            dedup_out.unique_tasks,
            evidence_url=tasks_uri,
        ).model_dump(mode="json"),
        "has_oracle": meta.has_oracle,
        "backend_capabilities": meta.backend_capabilities,
        "assigned_backend": meta.assigned_backend,
        "qc_drop_dropped_count": dropped_count,
        "qc_drop_parent_tasks": parent_tasks,
        "qc_drop_parent_tasks_sha256": parent_tasks_sha256,
    }


def run_qc_drop(
    *,
    db: AtlasDb,
    store: ObjectStore,
    source_id: str,
    stage_commit_sha: str,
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
    required = (StageName.DEDUP, StageName.QC_REVIEW, StageName.COMMIT_DB)
    missing = [s.value for s in required if s not in receipts]
    if missing:
        raise PrerequisiteMissingError(f"Source {source_id!r} missing valid receipts: {missing}")

    qc_receipt = receipts[StageName.QC_REVIEW]
    panel_rows = store.read_parquet_verified(
        str(qc_receipt.output_ref["panel_uri"]),
        expected_sha256=str(qc_receipt.output_ref["panel_sha256"]),
    )
    dropped_keys = compute_qc_drop_keys(source_id=source_id, panel_rows=panel_rows, drop_verdicts=drop_verdicts)
    if not dropped_keys:
        raise ValueError(
            f"QC panel for {source_id!r} flagged no tasks under drop verdicts {list(drop_verdicts)}; nothing to drop"
        )

    parent_receipt = receipts[StageName.DEDUP]
    parent_tasks = [
        TaskSpec.from_row(r)
        for r in store.read_parquet_verified(
            str(parent_receipt.output_ref["tasks_uri"]),
            expected_sha256=str(parent_receipt.output_ref["tasks_sha256"]),
        )
    ]
    dropped_task_ids = {parse_task_key(k).task_id for k in dropped_keys}
    unknown = sorted(dropped_task_ids - {t.task_id for t in parent_tasks})
    if unknown:
        raise IntegrityError(
            f"QC panel drop list references task_ids absent from parent tasks.parquet: {unknown}"
        )

    retained_tasks = [t for t in parent_tasks if t.task_id not in dropped_task_ids]
    verify_pruned_subset_integrity(
        parent_tasks=parent_tasks,
        retained_tasks=retained_tasks,
        dropped_task_ids=dropped_task_ids,
    )

    dedup_out = dedup_fingerprint_and_tag(retained_tasks)
    out_prefix = str(StoragePath.parse(storage_root) / "qc_drop" / slug(source_id) / str(effective_run_id))
    tasks_uri, tasks_sha256 = store.write_parquet_immutable(
        prefix_join(out_prefix, "tasks.parquet"),
        [t.to_row() for t in dedup_out.unique_tasks],
    )
    fp_uri, fp_sha256 = store.write_parquet_immutable(
        prefix_join(out_prefix, "fingerprints.parquet"),
        [fp.to_row() for fp in dedup_out.fingerprints],
    )
    drop_list_payload = {
        "source_id": source_id,
        "drop_verdicts": list(drop_verdicts),
        "dropped_task_keys": sorted(dropped_keys),
        "dropped_count": len(dropped_keys),
        "parent_dedup_receipt_id": str(parent_receipt.receipt_id),
        "parent_tasks_sha256": str(parent_receipt.output_ref["tasks_sha256"]),
        "parent_task_count": len(parent_tasks),
        "qc_receipt_id": str(qc_receipt.receipt_id),
        "qc_tier": qc_receipt.output_ref.get("qc_tier"),
        "run_id": str(effective_run_id),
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
                revoked_reason=(
                    f"qc_drop pruning {len(dropped_keys)} task(s) with QC verdicts "
                    f"{list(drop_verdicts)} @ {stage_commit_sha[:10]}"
                ),
            )
            new_receipt = tx.insert_stage_receipt(
                source_id=source_id,
                stage=StageName.DEDUP,
                stage_commit_sha=stage_commit_sha,
                input_pin={
                    "qc_drop": True,
                    "drop_list_uri": drop_list_uri,
                    "drop_list_sha256": drop_list_sha256,
                    "dropped_task_keys": sorted(dropped_keys),
                    "dropped_count": len(dropped_keys),
                    "parent_dedup_receipt_id": str(parent_receipt.receipt_id),
                    "qc_receipt_id": str(qc_receipt.receipt_id),
                    "dedup_version": DEFAULT_DEDUP_VERSION,
                },
                output_ref=_pruned_dedup_output_ref(
                    dedup_out=dedup_out,
                    tasks_uri=tasks_uri,
                    tasks_sha256=tasks_sha256,
                    fp_uri=fp_uri,
                    fp_sha256=fp_sha256,
                    parent_tasks=len(parent_tasks),
                    dropped_count=len(dropped_keys),
                    parent_tasks_sha256=str(parent_receipt.output_ref["tasks_sha256"]),
                ),
            )
            tx.record_source_audit_event(
                event_type="qc_drop",
                source_id=source_id,
                previous_status=SourceStatus.AVAILABLE.value,
                new_status=SourceStatus.PENDING.value,
                reason=(
                    f"dropped {len(dropped_keys)}/{len(parent_tasks)} task(s) with QC verdicts "
                    f"{list(drop_verdicts)}; dedup receipt replaced, stages 5..9 due for re-run"
                ),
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
    )
