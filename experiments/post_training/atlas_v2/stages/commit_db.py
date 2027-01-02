# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 9: commit_db (verify Stages 1..8 valid + origin/main ancestor -> promote Available)."""

import subprocess
from collections.abc import Callable
from uuid import UUID

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    REQUIRED_COMMIT_STAGES,
    PrerequisiteMissingError,
    PromotionBlockedError,
    RLSource,
    StageName,
    StageReceipt,
    is_blocked_receipt,
)

COMMIT_LEASE_TTL = 60
GitAncestorFn = Callable[[str, str], bool]


def git_is_ancestor(commit_sha: str, main_commit_sha: str) -> bool:
    """Return True if commit_sha is an ancestor of main_commit_sha in git."""
    if commit_sha == main_commit_sha:
        return True
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit_sha, main_commit_sha],
        check=False,
        capture_output=True,
    )
    return result.returncode == 0


def run_commit_db(
    *,
    db: AtlasDb,
    source: RLSource,
    main_commit_sha: str,
    run_id: UUID,
    stage_commit_sha: str,
    git_ancestor_fn: GitAncestorFn = git_is_ancestor,
) -> StageReceipt:
    """Execute Stage 9 (commit_db) atomically, promoting Pending -> Available."""
    with db.stage_lease(
        source_id=source.source_id,
        stage=StageName.COMMIT_DB,
        run_id=run_id,
        iris_job_id=None,
        ttl=COMMIT_LEASE_TTL,
    ) as lock:
        if existing := db.get_valid_receipt(source.source_id, StageName.COMMIT_DB):
            return existing

        if not git_ancestor_fn(source.spec_commit_sha, main_commit_sha):
            raise PromotionBlockedError(
                f"{source.source_id}: RLSource commit {source.spec_commit_sha[:10]} "
                f"is not an ancestor of origin/main ({main_commit_sha[:10]})"
            )

        try:
            source_type = source.resolve_source_type()
        except ValueError as exc:
            raise PromotionBlockedError(str(exc)) from exc

        with db.transaction() as tx:
            receipts = tx.get_valid_receipts(source.source_id, stages=REQUIRED_COMMIT_STAGES)
            missing = [s.value for s in REQUIRED_COMMIT_STAGES if s not in receipts]
            if missing:
                raise PrerequisiteMissingError(f"missing valid receipts: {missing}")

            failed = [s.value for s, r in receipts.items() if is_blocked_receipt(r)]
            if failed:
                raise PromotionBlockedError(f"non-passing receipts: {failed}")

            decontam = receipts[StageName.DECONTAMINATE].output_ref
            dedup = receipts[StageName.DEDUP].output_ref
            final_tasks_uri = str(decontam["remediated_uri"] or dedup["tasks_uri"])
            final_tasks_sha256 = str(decontam["remediated_sha256"] or dedup["tasks_sha256"])
            final_task_count = int(decontam["retained_tasks"])

            receipt = tx.insert_stage_receipt(
                source_id=source.source_id,
                stage=StageName.COMMIT_DB,
                stage_commit_sha=stage_commit_sha,
                input_pin={s.value: str(receipts[s].receipt_id) for s in REQUIRED_COMMIT_STAGES},
                output_ref={
                    "disposition": "pass",
                    "source_type": source_type.value,
                    "final_tasks_uri": final_tasks_uri,
                    "final_tasks_sha256": final_tasks_sha256,
                    "final_task_count": final_task_count,
                    "main_commit_sha": main_commit_sha,
                    "intended_use": source.intended_use,
                    "declared_tags": source.tags,
                },
            )
            tx.promote_registry_available(
                source_id=source.source_id,
                final_tasks_uri=final_tasks_uri,
                final_tasks_sha256=final_tasks_sha256,
                final_task_count=final_task_count,
                commit_receipt_id=receipt.receipt_id,
                intended_use=source.intended_use,
                declared_tags=source.declared_tags,
            )
            tx.release_source_lock(lock)
        return receipt
