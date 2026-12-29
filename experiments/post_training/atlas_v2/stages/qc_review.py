# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 7: qc_review (LLM content QC over SAMPLE or FULL panel; never excludes a source)."""

from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import UUID

from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.qc_record import qc_findings, require_complete_qc_record
from taskcompendium.task_key import format_task_key

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    ExecutionMode,
    PrerequisiteMissingError,
    QcTier,
    StageName,
    StageReceipt,
    TaskSpec,
    normalize_qc_result,
    seeded_sample,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

QC_LEASE_TTL = 1800
DEFAULT_QC_SAMPLE_SIZE = 100


@dataclass(frozen=True)
class QcPanelJudgment:
    verdict: str  # "Good" | "Some issues" | "Bad"
    defective_task_ids: list[str] = field(default_factory=list)
    defect_counts: dict[str, int] = field(default_factory=dict)
    rows: list[dict[str, Any]] = field(default_factory=list)
    unavailable_count: int = 0
    uncertain_count: int = 0


class QcJudgeClient(Protocol):
    """LLM content quality judge over a SAMPLE or FULL panel, pinned to one JudgeSpec."""

    @property
    def model_id(self) -> str: ...

    @property
    def judge_spec_id(self) -> str:
        """The stable id of the ``verifyit.spec.JudgeSpec`` this judge runs."""
        ...

    def review_panel(self, tasks: list[TaskSpec]) -> QcPanelJudgment: ...


def qc_panel(retained: list[TaskSpec], *, qc_tier: QcTier, sample_size: int = DEFAULT_QC_SAMPLE_SIZE) -> list[TaskSpec]:
    """Select the reviewed panel: the whole retained set for FULL, a seeded SAMPLE otherwise."""
    if qc_tier == QcTier.FULL:
        return retained
    return seeded_sample(retained, n=min(sample_size, len(retained)), seed=0)


def build_qc_record(
    *,
    store: ObjectStore,
    judge: QcJudgeClient,
    source_id: str,
    panel: list[TaskSpec],
    judgment: QcPanelJudgment,
    run_id: UUID,
    qc_tier: QcTier,
    qc_mode: ExecutionMode,
    storage_root: str,
) -> dict[str, Any]:
    """Assemble the QC record and evidence panel for one reviewed panel, with its completeness gate.

    Shared by the ingestion stage and the QC repair lane so a repaired receipt is byte-for-byte
    the record the stage would have written for the same panel.
    """
    qc_result = normalize_qc_result(judgment.verdict)
    defective_unique = sorted(set(judgment.defective_task_ids))
    reviewed = len(panel) - judgment.unavailable_count - judgment.uncertain_count
    if reviewed <= 0 or len(defective_unique) > reviewed:
        raise ValueError(f"Invalid QC review counts for {source_id!r}")
    if not judgment.rows:
        raise ValueError(f"qc_review for {source_id!r} requires one findings row per reviewed task")
    evidence_rows = [
        {
            **row,
            "task_key": format_task_key(source_id, str(row["task_id"])),
        }
        for row in judgment.rows
    ]
    # One finding per non-good reviewed task, with the reviewer's note; the record gate
    # below refuses a panel whose rows do not account for every defective task.
    findings = [finding.to_dict() for finding in qc_findings(evidence_rows)]
    issue_rate = round(len(defective_unique) / reviewed, 6)
    panel_path = str(
        StoragePath.parse(storage_root) / "qc" / slug(source_id) / qc_tier.value.lower() / f"{run_id}.parquet"
    )
    panel_uri, panel_sha256 = store.write_parquet_immutable(panel_path, evidence_rows)

    dropped_ids = defective_unique if qc_mode == ExecutionMode.STRICT else []

    record = {
        "disposition": "pass",
        "qc_tier": qc_tier.value,
        "qc_mode": qc_mode.value,
        "verdict": judgment.verdict,
        "qc_result": qc_result,
        "issue_rate": issue_rate,
        "judge_model": judge.model_id,
        "judge_spec": judge.judge_spec_id,
        "panel_size": len(panel),
        "reviewed": reviewed,
        "issue_count": len(defective_unique),
        "findings": findings,
        "unavailable_count": judgment.unavailable_count,
        "uncertain_count": judgment.uncertain_count,
        "defect_counts": judgment.defect_counts,
        "dropped_task_ids": dropped_ids,
        "panel_uri": panel_uri,
        "panel_sha256": panel_sha256,
    }
    require_complete_qc_record(record, source_id=source_id)
    return record


def run_qc_review(
    *,
    db: AtlasDb,
    store: ObjectStore,
    judge: QcJudgeClient,
    source_id: str,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    qc_tier: QcTier = QcTier.SAMPLE,
    qc_mode: ExecutionMode = ExecutionMode.PERMISSIVE,
    sample_size: int = DEFAULT_QC_SAMPLE_SIZE,
    storage_root: str,
) -> StageReceipt:
    """Execute Stage 7 (qc_review) atomically. Hard rule: QC never excludes a source."""
    with db.stage_lease(
        source_id=source_id,
        stage=StageName.QC_REVIEW,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=QC_LEASE_TTL,
    ) as lock:
        existing = db.get_valid_receipt(source_id, StageName.QC_REVIEW)
        if existing is not None and (
            existing.output_ref.get("qc_tier") == QcTier.FULL.value or qc_tier == QcTier.SAMPLE
        ):
            return existing

        rt = db.get_valid_receipt(source_id, StageName.RUNTIME_CHECK)
        dedup = db.get_valid_receipt(source_id, StageName.DEDUP)
        env = db.get_valid_receipt(source_id, StageName.BUILD_ENV)
        if rt is None or dedup is None or env is None or rt.output_ref.get("disposition") != "pass":
            raise PrerequisiteMissingError("valid runtime_check, dedup, and build_env receipts required")

        raw_rows = store.read_parquet_verified(
            dedup.output_ref["tasks_uri"],
            expected_sha256=dedup.output_ref["tasks_sha256"],
        )
        prior_dropped = set(env.output_ref.get("dropped_task_ids") or ()) | set(
            rt.output_ref.get("dropped_task_ids") or ()
        )
        retained = [TaskSpec.from_row(r) for r in raw_rows if str(r["task_id"]) not in prior_dropped]
        panel = qc_panel(retained, qc_tier=qc_tier, sample_size=sample_size)
        if not panel:
            raise ValueError(f"qc_review for {source_id!r} requires a non-empty retained task panel")
        if not judge.model_id or not judge.model_id.strip():
            raise ValueError(f"qc_review for {source_id!r} requires a non-empty judge.model_id")

        judgment = judge.review_panel(panel)
        record = build_qc_record(
            store=store,
            judge=judge,
            source_id=source_id,
            panel=panel,
            judgment=judgment,
            run_id=run_id,
            qc_tier=qc_tier,
            qc_mode=qc_mode,
            storage_root=storage_root,
        )
        with db.transaction() as tx:
            if existing is not None:
                tx.revoke_stages(
                    source_id=source_id,
                    stages=[StageName.QC_REVIEW],
                    revoked_by_stage=StageName.QC_REVIEW.value,
                    revoked_reason=f"upgraded qc_tier {existing.output_ref.get('qc_tier')} -> {qc_tier.value}",
                )
            receipt = tx.insert_stage_receipt(
                source_id=source_id,
                stage=StageName.QC_REVIEW,
                stage_commit_sha=stage_commit_sha,
                input_pin={
                    "dedup_receipt_id": str(dedup.receipt_id),
                    "qc_tier": qc_tier.value,
                    "qc_mode": qc_mode.value,
                    "judge_model": judge.model_id,
                    "judge_spec": judge.judge_spec_id,
                },
                output_ref=record,
            )
            tx.release_source_lock(lock)
        return receipt
