# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Release Stage 3: flip_live (atomic data pointer flip + post-flip smoke + auto-rollback).

Per marina-app conventions, Atlas code releases (`marina release`) are separate from
catalog data pointer flips. This stage owns only the `atlas_v2_current` data pointer.
"""

from uuid import UUID

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    PLAYWRIGHT_ROUTES,
    PostFlipSmokeFailedError,
    PrerequisiteMissingError,
    ReleaseReceipt,
    ReleaseStageName,
    SourceStatus,
)
from experiments.post_training.atlas_v2.release.compat_probe import (
    ApiProber,
    PlaywrightSmokeRunner,
    validate_available_sources_consistency,
)

LIVE_BASE_HOST = "https://atlas.oa.dev"


def _rollback_pointer(db: AtlasDb, *, prev_load_id: str | None, failed_load_id: str, run_id: UUID) -> None:
    with db.transaction() as tx:
        if prev_load_id is None:
            tx.delete_atlas_current()
        else:
            tx.update_atlas_current(
                load_id=prev_load_id,
                previous_load_id=failed_load_id,
                flipped_by_run_id=run_id,
            )


def run_flip_live(
    *,
    db: AtlasDb,
    playwright: PlaywrightSmokeRunner,
    load_id: str,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    live_base_url: str = LIVE_BASE_HOST,
    api_prober: ApiProber | None = None,
) -> ReleaseReceipt:
    """Atomically flip atlas_v2_current to load_id, smoke-test live, and roll back on failure.

    The `flip_live` receipt is committed only after live smoke (and optional live API consistency
    probe) succeeds, so a failed smoke leaves no stale receipt blocking retries. On a first-release
    failure (`previous_load_id` is None), the live pointer row is removed cleanly.
    """
    lock = db.acquire_release_lock(
        stage=ReleaseStageName.FLIP_LIVE,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=600,
    )
    try:
        snap = db.get_valid_release_receipt(load_id=load_id, stage=ReleaseStageName.SNAPSHOT_DB)
        probe = db.get_valid_release_receipt(load_id=load_id, stage=ReleaseStageName.COMPAT_PROBE)
        if snap is None or probe is None:
            raise PrerequisiteMissingError(f"valid snapshot_db and compat_probe receipts required for {load_id}")

        current = db.get_atlas_current()
        if current is not None and current.load_id == load_id:
            if existing := db.get_valid_release_receipt(load_id=load_id, stage=ReleaseStageName.FLIP_LIVE):
                db.release_release_lock(lock)
                return existing

        prev_load_id = current.load_id if current is not None else None
        expected_available_ids = {
            rec.source_id for rec in db.list_load_sources(load_id) if rec.status == SourceStatus.AVAILABLE
        }
        with db.transaction() as tx:
            tx.update_atlas_current(
                load_id=load_id,
                previous_load_id=prev_load_id,
                flipped_by_run_id=run_id,
            )

        base = live_base_url.rstrip("/")
        if api_prober is not None:
            live_api = api_prober.probe(base_url=base, live_counts={"available_sources": len(expected_available_ids)})
            consistency_errors = validate_available_sources_consistency(
                expected_available_ids=expected_available_ids,
                api_report=live_api,
            )
            if not live_api.ok or consistency_errors:
                _rollback_pointer(db, prev_load_id=prev_load_id, failed_load_id=load_id, run_id=run_id)
                all_errors = [*live_api.errors, *consistency_errors]
                raise PostFlipSmokeFailedError(
                    f"post-flip API consistency check failed on {live_base_url}: {all_errors}; "
                    f"rolled back pointer to {prev_load_id or '<unset>'}"
                )

        live_smoke = playwright.run_smoke(base_url=base, routes=PLAYWRIGHT_ROUTES)
        if not live_smoke.ok:
            _rollback_pointer(db, prev_load_id=prev_load_id, failed_load_id=load_id, run_id=run_id)
            raise PostFlipSmokeFailedError(
                f"post-flip Playwright smoke failed on {live_base_url}; "
                f"rolled back pointer to {prev_load_id or '<unset>'}"
            )

        with db.transaction() as tx:
            receipt = tx.insert_release_receipt(
                load_id=load_id,
                stage=ReleaseStageName.FLIP_LIVE,
                stage_commit_sha=stage_commit_sha,
                input_pin={
                    "snapshot_receipt_id": str(snap.receipt_id),
                    "compat_probe_receipt_id": str(probe.receipt_id),
                },
                output_ref={
                    "load_id": load_id,
                    "previous_load_id": prev_load_id,
                },
            )
            tx.release_release_lock(lock)
        return receipt
    except Exception:
        db.release_release_lock(lock)
        raise
