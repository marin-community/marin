# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Release Stage 3: flip_live (atomic atlas_current flip + Marina deploy + auto-rollback)."""

from typing import Protocol
from uuid import UUID

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    PLAYWRIGHT_ROUTES,
    PostFlipSmokeFailedError,
    PrerequisiteMissingError,
    ReleaseReceipt,
    ReleaseStageName,
)
from experiments.post_training.atlas_v2.release.compat_probe import PlaywrightSmokeRunner

ATLAS_APP_NAME = "rl_data_catalog"
LIVE_BASE_HOST = "https://atlas.oa.dev"


class MarinaClient(Protocol):
    """Publishes or rolls back the Marina web app bundle when app_sha changes."""

    def release_app(self, *, app: str, app_sha: str) -> str: ...

    def rollback_app(self, *, app: str, revision: str) -> None: ...


def run_flip_live(
    *,
    db: AtlasDb,
    marina: MarinaClient,
    playwright: PlaywrightSmokeRunner,
    load_id: str,
    candidate_app_sha: str,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    live_base_host: str = LIVE_BASE_HOST,
) -> ReleaseReceipt:
    """Execute Release Stage 3 (flip_live) with automatic rollback if post-flip smoke fails."""
    lock = db.acquire_release_lock(
        stage=ReleaseStageName.FLIP_LIVE,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=600,
    )
    try:
        snap = db.get_valid_release_receipt(
            load_id=load_id,
            stage=ReleaseStageName.SNAPSHOT_DB,
        )
        probe = db.get_valid_release_receipt(
            load_id=load_id,
            stage=ReleaseStageName.COMPAT_PROBE,
            app_sha=candidate_app_sha,
        )
        if snap is None or probe is None:
            raise PrerequisiteMissingError(
                f"valid snapshot_db and compat_probe receipts required for ({load_id}, {candidate_app_sha})"
            )

        current = db.get_atlas_current()
        if current is not None and current.load_id == load_id and current.app_sha == candidate_app_sha:
            existing = db.get_valid_release_receipt(
                load_id=load_id,
                stage=ReleaseStageName.FLIP_LIVE,
                app_sha=candidate_app_sha,
            )
            if existing is not None:
                db.release_release_lock(lock)
                return existing

        prev_load_id = current.load_id if current is not None else None
        prev_app_sha = current.app_sha if current is not None else None
        prev_marina_rev = current.marina_revision if current is not None else None

        # Publish a new Marina revision ONLY if app code changed (or initial deploy).
        if prev_app_sha == candidate_app_sha and prev_marina_rev is not None:
            new_marina_rev = prev_marina_rev
        else:
            new_marina_rev = marina.release_app(app=ATLAS_APP_NAME, app_sha=candidate_app_sha)

        with db.transaction() as tx:
            tx.update_atlas_current(
                load_id=load_id,
                previous_load_id=prev_load_id,
                app_sha=candidate_app_sha,
                marina_revision=new_marina_rev,
                flipped_by_run_id=run_id,
            )
            receipt = tx.insert_release_receipt(
                load_id=load_id,
                stage=ReleaseStageName.FLIP_LIVE,
                app_sha=candidate_app_sha,
                stage_commit_sha=stage_commit_sha,
                input_pin={
                    "snapshot_receipt_id": str(snap.receipt_id),
                    "compat_probe_receipt_id": str(probe.receipt_id),
                },
                output_ref={
                    "load_id": load_id,
                    "previous_load_id": prev_load_id,
                    "app_sha": candidate_app_sha,
                    "marina_revision": new_marina_rev,
                },
            )

        live_url = f"{live_base_host.rstrip('/')}/v/{new_marina_rev}"
        live_smoke = playwright.run_smoke(base_url=live_url, routes=PLAYWRIGHT_ROUTES)
        if not live_smoke.ok:
            if prev_load_id is not None and prev_app_sha is not None and prev_marina_rev is not None:
                with db.transaction() as tx:
                    tx.update_atlas_current(
                        load_id=prev_load_id,
                        previous_load_id=load_id,
                        app_sha=prev_app_sha,
                        marina_revision=prev_marina_rev,
                        flipped_by_run_id=run_id,
                    )
                if new_marina_rev != prev_marina_rev:
                    marina.rollback_app(app=ATLAS_APP_NAME, revision=prev_marina_rev)
            raise PostFlipSmokeFailedError(
                f"post-flip Playwright smoke failed on {live_url}; "
                f"auto-rolled back to load={prev_load_id} rev={prev_marina_rev}"
            )

        db.release_release_lock(lock)
        return receipt
    except Exception:
        db.release_release_lock(lock)
        raise
