# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Release Stage 1: snapshot_db (single-transaction immutable load_id freeze)."""

from collections.abc import Sequence
from uuid import UUID

from experiments.post_training.atlas_v2.db import AtlasDb, compute_load_id
from experiments.post_training.atlas_v2.models import (
    ReleaseReceipt,
    ReleaseStageName,
    RLSource,
)
from experiments.post_training.atlas_v2.stages.spec_sync import run_spec_sync


def run_snapshot_db(
    *,
    db: AtlasDb,
    specs: Sequence[RLSource],
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    main_commit_sha: str,
) -> ReleaseReceipt:
    """Reconcile origin/main specs via Stage 0, then freeze an immutable load_id in 1 transaction."""
    if specs:
        run_spec_sync(
            db,
            specs=specs,
            git_commit_sha=main_commit_sha,
            on_main=True,
            reconcile_removals=True,
        )

    lock = db.acquire_release_lock(
        stage=ReleaseStageName.SNAPSHOT_DB,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=300,
    )
    try:
        with db.transaction() as tx:
            snapshot_inputs = tx.query_snapshot_inputs()
            load_id = compute_load_id(snapshot_inputs)

            if existing := tx.get_valid_release_receipt(
                load_id=load_id,
                stage=ReleaseStageName.SNAPSHOT_DB,
            ):
                tx.release_release_lock(lock)
                return existing

            counts = tx.create_immutable_load_snapshot(
                load_id=load_id,
                snapshot_inputs=snapshot_inputs,
                main_commit_sha=main_commit_sha,
                run_id=run_id,
            )
            receipt = tx.insert_release_receipt(
                load_id=load_id,
                stage=ReleaseStageName.SNAPSHOT_DB,
                stage_commit_sha=stage_commit_sha,
                input_pin={"main_commit_sha": main_commit_sha},
                output_ref={
                    "load_id": load_id,
                    "main_commit_sha": main_commit_sha,
                    **counts,
                },
            )
            tx.release_release_lock(lock)
        return receipt
    except Exception:
        db.release_release_lock(lock)
        raise
