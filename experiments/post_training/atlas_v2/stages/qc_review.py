# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 7: qc_review (LLM content QC over SAMPLE or FULL panel; never excludes a source)."""

import random
from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import UUID

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    ExecutionMode,
    PrerequisiteMissingError,
    QcTier,
    StageName,
    StageReceipt,
    TaskSpec,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

QC_BUCKET_PREFIX = "s3://marin-us-east-02a/marin/rl-data/atlas/qc"
DEFAULT_QC_SAMPLE_SIZE = 100


@dataclass(frozen=True)
class QcPanelJudgment:
    verdict: str  # "Good" | "Some issues" | "Bad"
    defective_task_ids: list[str] = field(default_factory=list)
    defect_counts: dict[str, int] = field(default_factory=dict)
    rows: list[dict[str, Any]] = field(default_factory=list)


class QcJudgeClient(Protocol):
    """LLM content quality judge over a SAMPLE or FULL panel."""

    @property
    def model_id(self) -> str: ...

    def review_panel(self, tasks: list[TaskSpec]) -> QcPanelJudgment: ...


def _sample_panel(tasks: list[TaskSpec], n: int, seed: int = 0) -> list[TaskSpec]:
    if len(tasks) <= n:
        return list(tasks)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(tasks)), n))
    return [tasks[i] for i in indices]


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
) -> StageReceipt:
    """Execute Stage 7 (qc_review) atomically. Hard rule: QC never excludes a source."""
    lock = db.acquire_source_lock(
        source_id=source_id,
        stage=StageName.QC_REVIEW,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=1800,
    )
    try:
        with db.source_lock_heartbeat(lock, interval=60.0, ttl=1800):
            existing = db.get_valid_receipt(source_id, StageName.QC_REVIEW)
            if existing is not None and (
                existing.output_ref.get("qc_tier") == QcTier.FULL.value or qc_tier == QcTier.SAMPLE
            ):
                db.release_source_lock(lock)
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
            panel = (
                retained
                if qc_tier == QcTier.FULL
                else _sample_panel(retained, n=min(sample_size, len(retained)), seed=0)
            )

            judgment = judge.review_panel(panel)
            evidence_rows = judgment.rows or [
                {"task_id": t.task_id, "defective": t.task_id in judgment.defective_task_ids} for t in panel
            ]
            panel_uri, panel_sha256 = store.write_parquet_immutable(
                f"{QC_BUCKET_PREFIX}/{slug(source_id)}/{qc_tier.value.lower()}/{run_id}.parquet",
                evidence_rows,
            )

            dropped_ids = sorted(set(judgment.defective_task_ids)) if qc_mode == ExecutionMode.STRICT else []

            with db.transaction() as tx:
                # If upgrading SAMPLE -> FULL, revoke the prior SAMPLE receipt in the same tx.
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
                    },
                    output_ref={
                        "disposition": "pass",
                        "qc_tier": qc_tier.value,
                        "qc_mode": qc_mode.value,
                        "verdict": judgment.verdict,
                        "panel_size": len(panel),
                        "defect_counts": judgment.defect_counts,
                        "dropped_task_ids": dropped_ids,
                        "panel_uri": panel_uri,
                        "panel_sha256": panel_sha256,
                    },
                )
                tx.release_source_lock(lock)
            return receipt
    except Exception:
        db.release_source_lock(lock)
        raise
