# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply pinned benchmark decontamination to retained Atlas tasks."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol
from uuid import UUID

from finestore.rl.status_taxonomy import ExclusionReason
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.atlas_v2.db import AtlasDb, commit_stage_exclusion
from experiments.post_training.atlas_v2.models import (
    DEFAULT_STORAGE_ROOT,
    ExecutionMode,
    PrerequisiteMissingError,
    StageName,
    StageReceipt,
    TaskSpec,
    sha256_json,
    slug,
)
from experiments.post_training.atlas_v2.stages.dedup import compute_grading_environment_evidence
from experiments.post_training.atlas_v2.storage import ObjectStore

DECONTAM_LEASE_TTL = 1200
MATCH_SAMPLE_SIZE = 25


@dataclass(frozen=True)
class DecontaminationHit:
    task_id: str
    matched_items: list[str]
    max_score: float


class Decontaminator(Protocol):
    """A pinned benchmark matcher for the retained task rows."""

    @property
    def pin(self) -> dict[str, str | int | float]: ...

    def scan(self, rows: Sequence[Mapping[str, Any]], *, output_path: str) -> list[DecontaminationHit]: ...


class LocalSmokeDecontaminator:
    """Fixture-only pass through for local pipeline smoke tests."""

    @property
    def pin(self) -> dict[str, str | int | float]:
        return {"method": "local-smoke"}

    def scan(self, rows: Sequence[Mapping[str, Any]], *, output_path: str) -> list[DecontaminationHit]:
        return []


def decontamination_is_current(receipt: StageReceipt, decontaminator: Decontaminator, mode: ExecutionMode) -> bool:
    return (
        receipt.input_pin.get("decontamination") == decontaminator.pin
        and receipt.input_pin.get("decontam_mode") == mode.value
    )


def run_decontaminate(
    *,
    db: AtlasDb,
    store: ObjectStore,
    source_id: str,
    decontaminator: Decontaminator,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    decontam_mode: ExecutionMode = ExecutionMode.PERMISSIVE,
    storage_root: str = DEFAULT_STORAGE_ROOT,
) -> StageReceipt:
    """Scan retained tasks and commit the configured exclusion or remediation."""
    with db.stage_lease(
        source_id=source_id,
        stage=StageName.DECONTAMINATE,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=DECONTAM_LEASE_TTL,
    ) as lock:
        if existing := db.get_valid_receipt(source_id, StageName.DECONTAMINATE):
            if decontamination_is_current(existing, decontaminator, decontam_mode):
                return existing
            with db.transaction() as tx:
                tx.revoke_stages(
                    source_id=source_id,
                    stages=[StageName.DECONTAMINATE],
                    revoked_by_stage=StageName.DECONTAMINATE.value,
                    revoked_reason="decontamination input changed",
                )

        qc = db.get_valid_receipt(source_id, StageName.QC_REVIEW)
        runtime = db.get_valid_receipt(source_id, StageName.RUNTIME_CHECK)
        dedup = db.get_valid_receipt(source_id, StageName.DEDUP)
        env = db.get_valid_receipt(source_id, StageName.BUILD_ENV)
        if qc is None or runtime is None or dedup is None or env is None or qc.output_ref.get("disposition") != "pass":
            raise PrerequisiteMissingError("valid runtime_check, dedup, and build_env receipts required")

        raw_rows = store.read_parquet_verified(
            dedup.output_ref["tasks_uri"], expected_sha256=dedup.output_ref["tasks_sha256"]
        )
        prior_dropped = {
            task_id for receipt in (env, runtime, qc) for task_id in receipt.output_ref.get("dropped_task_ids") or ()
        }
        retained = [row for row in raw_rows if str(row["task_id"]) not in prior_dropped]
        input_pin = {
            "dedup_receipt_id": str(dedup.receipt_id),
            "build_env_receipt_id": str(env.receipt_id),
            "runtime_check_receipt_id": str(runtime.receipt_id),
            "qc_receipt_id": str(qc.receipt_id),
            "decontamination": decontaminator.pin,
            "decontam_mode": decontam_mode.value,
        }
        output_path = (
            StoragePath(storage_root) / "decontamination" / slug(source_id) / str(run_id) / sha256_json(input_pin)
        )
        hits = decontaminator.scan(retained, output_path=str(output_path))
        contaminated_ids = {hit.task_id for hit in hits}
        clean_rows = [row for row in retained if str(row["task_id"]) not in contaminated_ids]
        match_counts = Counter(item for hit in hits for item in hit.matched_items)
        output = {
            "decontam_mode": decontam_mode.value,
            "input_tasks": len(retained),
            "contaminated_tasks": len(contaminated_ids),
            "matched_item_counts": dict(sorted(match_counts.items())),
            "matches_sample": [asdict(hit) for hit in hits[:MATCH_SAMPLE_SIZE]],
        }

        if (decontam_mode == ExecutionMode.STRICT and contaminated_ids) or not clean_rows:
            return commit_stage_exclusion(
                db=db,
                lock=lock,
                source_id=source_id,
                stage=StageName.DECONTAMINATE,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={
                    **output,
                    "contamination_status": "CONTAMINATED",
                    "retained_tasks": 0,
                    "remediated_uri": None,
                    "remediated_sha256": None,
                },
                exclusion_reason=ExclusionReason.CONTAMINATION_RISK,
            )

        remediated_uri: str | None = None
        remediated_sha256: str | None = None
        if contaminated_ids or prior_dropped:
            remediated_uri, remediated_sha256 = store.write_parquet_immutable(
                str(output_path / "remediated.parquet"), clean_rows
            )

        grading_environment = compute_grading_environment_evidence(
            (TaskSpec.from_row(row) for row in clean_rows),
            evidence_url=remediated_uri or dedup.output_ref["tasks_uri"],
        )
        with db.transaction() as tx:
            receipt = tx.insert_stage_receipt(
                source_id=source_id,
                stage=StageName.DECONTAMINATE,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={
                    **output,
                    "disposition": "pass",
                    "contamination_status": "REMEDIATED" if contaminated_ids else "NO ISSUES",
                    "retained_tasks": len(clean_rows),
                    "remediated_uri": remediated_uri,
                    "remediated_sha256": remediated_sha256,
                    "grading_environment": grading_environment.model_dump(mode="json"),
                },
            )
            tx.release_source_lock(lock)
        return receipt
