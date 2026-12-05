# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Release Stage 2: compat_probe (static asset check + bidirectional API + 4-route Playwright)."""

from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, field
from typing import Protocol
from uuid import UUID

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    PLAYWRIGHT_ROUTES,
    CompatProbeFailedError,
    PrerequisiteMissingError,
    ReleaseReceipt,
    ReleaseStageName,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

RELEASE_BUCKET_PREFIX = "s3://marin-us-east-02a/marin/rl-data/atlas/releases"


@dataclass(frozen=True)
class StaticAssetReport:
    ok: bool
    checked_files: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ApiProbeReport:
    ok: bool
    routes_checked: list[str] = field(default_factory=list)
    available_sources: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PlaywrightSmokeReport:
    ok: bool
    routes_verified: list[str] = field(default_factory=list)
    row_counts: dict[str, int] = field(default_factory=dict)
    http_errors: list[str] = field(default_factory=list)
    js_errors: list[str] = field(default_factory=list)
    error_banners: list[str] = field(default_factory=list)


class StaticAssetValidator(Protocol):
    """Validates dist/measurements/*.json static assets for the candidate app SHA."""

    def validate(self, app_sha: str) -> StaticAssetReport: ...


class EphemeralServerFactory(Protocol):
    """Starts an ephemeral Atlas server pinned to a staged load_id against read-only DB."""

    def start(self, *, db_dsn: str, pinned_load_id: str, app_sha: str) -> AbstractContextManager[str]: ...


class ApiProber(Protocol):
    """Probes all Atlas API endpoints against the ephemeral server and compares with live counts."""

    def probe(self, *, base_url: str, live_counts: dict[str, int]) -> ApiProbeReport: ...


class PlaywrightSmokeRunner(Protocol):
    """Runs headless Chromium smoke across the 4 canonical Atlas routes."""

    def run_smoke(
        self,
        *,
        base_url: str,
        routes: Sequence[str],
    ) -> PlaywrightSmokeReport: ...


def run_compat_probe(
    *,
    db: AtlasDb,
    store: ObjectStore,
    asset_validator: StaticAssetValidator,
    server_factory: EphemeralServerFactory,
    api_prober: ApiProber,
    playwright: PlaywrightSmokeRunner,
    load_id: str,
    candidate_app_sha: str,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
) -> ReleaseReceipt:
    """Execute Release Stage 2 (compat_probe) atomically."""
    lock = db.acquire_release_lock(
        stage=ReleaseStageName.COMPAT_PROBE,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=600,
    )
    try:
        if existing := db.get_valid_release_receipt(
            load_id=load_id,
            stage=ReleaseStageName.COMPAT_PROBE,
            app_sha=candidate_app_sha,
        ):
            db.release_release_lock(lock)
            return existing

        snap = db.get_valid_release_receipt(
            load_id=load_id,
            stage=ReleaseStageName.SNAPSHOT_DB,
        )
        if snap is None:
            raise PrerequisiteMissingError(f"valid snapshot_db receipt required for {load_id}")

        asset_report = asset_validator.validate(candidate_app_sha)
        if not asset_report.ok:
            raise CompatProbeFailedError(f"static asset validation failed: {asset_report.errors}")

        live_counts = db.get_current_live_counts()
        with server_factory.start(
            db_dsn=db.readonly_dsn,
            pinned_load_id=load_id,
            app_sha=candidate_app_sha,
        ) as base_url:
            api_report = api_prober.probe(base_url=base_url, live_counts=live_counts)
            browser_report = playwright.run_smoke(base_url=base_url, routes=PLAYWRIGHT_ROUTES)

        report_uri, report_sha256 = store.write_json_immutable(
            f"{RELEASE_BUCKET_PREFIX}/{load_id}/compat-probe-{run_id}.json",
            {
                "assets": asdict(asset_report),
                "api": asdict(api_report),
                "browser": asdict(browser_report),
            },
        )

        if not (api_report.ok and browser_report.ok):
            raise CompatProbeFailedError(f"compat_probe failed; report={report_uri}")

        with db.transaction() as tx:
            receipt = tx.insert_release_receipt(
                load_id=load_id,
                stage=ReleaseStageName.COMPAT_PROBE,
                app_sha=candidate_app_sha,
                stage_commit_sha=stage_commit_sha,
                input_pin={
                    "snapshot_receipt_id": str(snap.receipt_id),
                    "candidate_app_sha": candidate_app_sha,
                },
                output_ref={
                    "load_id": load_id,
                    "candidate_app_sha": candidate_app_sha,
                    "routes_verified": len(browser_report.routes_verified),
                    "rendered_row_counts": browser_report.row_counts,
                    "report_uri": report_uri,
                    "report_sha256": report_sha256,
                },
            )
            tx.release_release_lock(lock)
        return receipt
    except Exception:
        db.release_release_lock(lock)
        raise
