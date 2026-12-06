# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Release Stage 2: compat_probe (static asset check + API + 4-route Playwright smoke)."""

from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, field
from typing import Protocol
from uuid import UUID

from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    DEFAULT_STORAGE_ROOT,
    PLAYWRIGHT_ROUTES,
    CompatProbeFailedError,
    PrerequisiteMissingError,
    ReleaseReceipt,
    ReleaseStageName,
    SourceStatus,
)
from experiments.post_training.atlas_v2.storage import ObjectStore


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
    sources_ids: list[str] = field(default_factory=list)
    status_available_ids: list[str] = field(default_factory=list)
    missing_from_sources: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def validate_available_sources_consistency(
    *,
    expected_available_ids: set[str],
    api_report: ApiProbeReport,
) -> list[str]:
    """Assert every Available source in the candidate load and /api/source-statuses appears in /api/sources."""
    errors: list[str] = []
    sources_id_set = set(api_report.sources_ids)
    status_avail_set = set(api_report.status_available_ids)

    if status_avail_set:
        missing_status = sorted(status_avail_set - sources_id_set)
        if missing_status:
            msg = f"Available sources in /api/source-statuses missing from /api/sources: {missing_status}"
            if msg not in api_report.errors:
                errors.append(msg)

    if expected_available_ids:
        if sources_id_set:
            missing_load = sorted(expected_available_ids - sources_id_set)
            if missing_load:
                errors.append(f"Available sources in candidate load missing from /api/sources: {missing_load}")
        if api_report.available_sources < len(expected_available_ids):
            errors.append(
                f"/api/sources reported {api_report.available_sources} available sources, "
                f"expected at least {len(expected_available_ids)}"
            )

    return errors


@dataclass(frozen=True)
class PlaywrightSmokeReport:
    ok: bool
    routes_verified: list[str] = field(default_factory=list)
    row_counts: dict[str, int] = field(default_factory=dict)
    http_errors: list[str] = field(default_factory=list)
    js_errors: list[str] = field(default_factory=list)
    error_banners: list[str] = field(default_factory=list)


class StaticAssetValidator(Protocol):
    """Validates dist/measurements/*.json static assets."""

    def validate(self) -> StaticAssetReport: ...


class EphemeralServerFactory(Protocol):
    """Starts an ephemeral Atlas server pinned to a staged load_id."""

    def start(self, *, pinned_load_id: str) -> AbstractContextManager[str]: ...


class ApiProber(Protocol):
    """Probes all Atlas API endpoints against the ephemeral server and compares with live counts."""

    def probe(self, *, base_url: str, live_counts: dict[str, int]) -> ApiProbeReport: ...


class PlaywrightSmokeRunner(Protocol):
    """Runs headless Chromium smoke across the 4 canonical Atlas routes."""

    def run_smoke(self, *, base_url: str, routes: Sequence[str]) -> PlaywrightSmokeReport: ...


def run_compat_probe(
    *,
    db: AtlasDb,
    store: ObjectStore,
    asset_validator: StaticAssetValidator,
    server_factory: EphemeralServerFactory,
    api_prober: ApiProber,
    playwright: PlaywrightSmokeRunner,
    load_id: str,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    storage_root: str = DEFAULT_STORAGE_ROOT,
) -> ReleaseReceipt:
    """Execute Release Stage 2 (compat_probe) atomically for a staged load_id."""
    lock = db.acquire_release_lock(
        stage=ReleaseStageName.COMPAT_PROBE,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=600,
    )
    try:
        if existing := db.get_valid_release_receipt(load_id=load_id, stage=ReleaseStageName.COMPAT_PROBE):
            db.release_release_lock(lock)
            return existing

        snap = db.get_valid_release_receipt(load_id=load_id, stage=ReleaseStageName.SNAPSHOT_DB)
        if snap is None:
            raise PrerequisiteMissingError(f"valid snapshot_db receipt required for {load_id}")

        asset_report = asset_validator.validate()
        if not asset_report.ok:
            raise CompatProbeFailedError(f"static asset validation failed: {asset_report.errors}")

        live_counts = db.get_current_live_counts()
        expected_available_ids = {
            rec.source_id for rec in db.list_load_sources(load_id) if rec.status == SourceStatus.AVAILABLE
        }
        with server_factory.start(pinned_load_id=load_id) as base_url:
            api_report = api_prober.probe(base_url=base_url, live_counts=live_counts)
            browser_report = playwright.run_smoke(base_url=base_url, routes=PLAYWRIGHT_ROUTES)

        consistency_errors = validate_available_sources_consistency(
            expected_available_ids=expected_available_ids,
            api_report=api_report,
        )
        if consistency_errors:
            api_report = ApiProbeReport(
                ok=False,
                routes_checked=list(api_report.routes_checked),
                available_sources=api_report.available_sources,
                sources_ids=list(api_report.sources_ids),
                status_available_ids=list(api_report.status_available_ids),
                missing_from_sources=sorted(
                    set(api_report.missing_from_sources)
                    | (expected_available_ids - set(api_report.sources_ids) if api_report.sources_ids else set())
                    | (set(api_report.status_available_ids) - set(api_report.sources_ids))
                ),
                errors=[*api_report.errors, *consistency_errors],
            )

        report_path = str(StoragePath.parse(storage_root) / "releases" / load_id / f"compat-probe-{run_id}.json")
        report_uri, report_sha256 = store.write_json_immutable(
            report_path,
            {
                "assets": asdict(asset_report),
                "api": asdict(api_report),
                "browser": asdict(browser_report),
            },
        )

        if not (api_report.ok and browser_report.ok):
            detail = f"; errors={api_report.errors}" if api_report.errors else ""
            raise CompatProbeFailedError(f"compat_probe failed; report={report_uri}{detail}")

        with db.transaction() as tx:
            receipt = tx.insert_release_receipt(
                load_id=load_id,
                stage=ReleaseStageName.COMPAT_PROBE,
                stage_commit_sha=stage_commit_sha,
                input_pin={"snapshot_receipt_id": str(snap.receipt_id)},
                output_ref={
                    "load_id": load_id,
                    "routes_verified": list(browser_report.routes_verified),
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
