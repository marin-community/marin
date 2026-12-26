# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Release Stage 2 (compat_probe) adapters: static asset validator and HTTP API prober."""

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

from finestore.rl.status_taxonomy import USABLE_SOURCE_STATUSES

from experiments.post_training.atlas_v2.models import CANONICAL_QC_RESULTS, GraderType
from experiments.post_training.atlas_v2.release.compat_probe import (
    ApiProbeReport,
    PlaywrightSmokeReport,
    StaticAssetReport,
)

DEFAULT_API_ROUTES: tuple[str, ...] = (
    "/api/sources",
    "/api/status",
    "/api/source-statuses",
    "/api/difficulty",
    "/api/curriculum",
    "/api/load-meta",
)

REQUIRED_FILTRATION_FIELDS: tuple[str, ...] = (
    "population_count",
    "admitted_count",
    "excluded_count",
)

MAIN_VIEW_METRIC_SELECTORS: tuple[str, ...] = (
    "#metric-sources",
    "#metric-examples",
    "#metric-quality",
    "#origin-tabs",
    "#visible-count",
)

INVALID_METRIC_TOKENS: tuple[str, ...] = ("NaN", "undefined")
CANONICAL_GRADER_TYPES: frozenset[str] = frozenset({*(g.value for g in GraderType), "script", "mixed"})
USABLE_STATUS_VALUES: frozenset[str] = frozenset(status.value for status in USABLE_SOURCE_STATUSES)


def _is_finite_number(val: object) -> bool:
    if isinstance(val, bool) or not isinstance(val, int | float):
        return False
    return math.isfinite(val)


HttpGetFn = Callable[[str], tuple[int, bytes]]


def _default_http_get(url: str) -> tuple[int, bytes]:
    try:
        with urlopen(url, timeout=15) as resp:
            return int(resp.status), resp.read()
    except HTTPError as exc:
        return int(exc.code), exc.read()


class DistMeasurementAssetValidator:
    """Validates static dist/measurements/*.json assets (blocking HTML/401 corruption)."""

    def __init__(
        self,
        dist_dir: Path,
        *,
        required_keys_by_file: dict[str, Sequence[str]] | None = None,
    ) -> None:
        self._dist_dir = dist_dir
        self._required_keys = required_keys_by_file or {}

    def validate(self) -> StaticAssetReport:
        measurements_dir = self._dist_dir / "measurements"
        if not measurements_dir.exists():
            return StaticAssetReport(ok=True, checked_files=0, errors=[])

        json_files = sorted(measurements_dir.glob("*.json"))
        errors: list[str] = []
        for path in json_files:
            raw = path.read_text(encoding="utf-8", errors="replace").lstrip()
            if raw.lower().startswith(("<!doctype", "<html")):
                errors.append(f"{path.name}: HTML error body detected instead of JSON")
                continue
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"{path.name}: invalid JSON ({exc})")
                continue
            if not isinstance(parsed, dict):
                errors.append(f"{path.name}: expected top-level JSON object")
                continue
            for req_key in self._required_keys.get(path.name, ()):
                if req_key not in parsed:
                    errors.append(f"{path.name}: missing required key {req_key!r}")

        return StaticAssetReport(ok=not errors, checked_files=len(json_files), errors=errors)


def _extract_source_id(row: Any) -> str | None:
    if not isinstance(row, dict):
        return None
    raw = row.get("id") or row.get("source_id")
    return str(raw) if raw is not None else None


def _advertises_assessment(row: dict[str, Any]) -> bool:
    """Return True if a /api/sources row claims a completed assessment or a non-blank QC result."""
    assessment = row.get("assessment")
    if isinstance(assessment, dict) and assessment.get("status") == "complete":
        return True
    result = row.get("result")
    return isinstance(result, str) and bool(result.strip())


class HttpApiProber:
    """Probes Atlas API routes against an ephemeral server pinned to a staged load_id."""

    def __init__(
        self,
        *,
        http_get: HttpGetFn = _default_http_get,
        routes: Sequence[str] = DEFAULT_API_ROUTES,
    ) -> None:
        self._http_get = http_get
        self._routes = tuple(routes)

    def probe(self, *, base_url: str, live_counts: dict[str, int]) -> ApiProbeReport:
        errors: list[str] = []
        checked: list[str] = []
        available_sources = 0
        sources_ids: list[str] = []
        status_available_ids: list[str] = []
        assessment_probe_ids: list[str] = []

        for route in self._routes:
            url = f"{base_url.rstrip('/')}{route}"
            try:
                status, body = self._http_get(url)
            except Exception as exc:
                errors.append(f"{route}: request error ({exc})")
                continue
            checked.append(route)
            if status != 200:
                errors.append(f"{route}: HTTP {status}")
                continue
            try:
                payload: Any = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors.append(f"{route}: invalid JSON response ({exc})")
                continue
            if route == "/api/sources" and isinstance(payload, dict):
                rows = payload.get("sources")
                if isinstance(rows, list):
                    sources_ids = [sid for row in rows if (sid := _extract_source_id(row)) is not None]
                    has_status_field = any(isinstance(row, dict) and "status" in row for row in rows)
                    if has_status_field:
                        usable_rows = [
                            row for row in rows if isinstance(row, dict) and row.get("status") in USABLE_STATUS_VALUES
                        ]
                        available_sources = len(usable_rows)
                        for row in usable_rows:
                            sid = _extract_source_id(row) or "<unknown>"
                            row_status = row.get("status")
                            filtration = row.get("filtration")
                            if not isinstance(filtration, dict):
                                errors.append(f"/api/sources: {row_status} source {sid!r} missing 'filtration' object")
                            else:
                                missing_fields = [
                                    field
                                    for field in REQUIRED_FILTRATION_FIELDS
                                    if not _is_finite_number(filtration.get(field))
                                ]
                                if missing_fields:
                                    errors.append(
                                        f"/api/sources: {row_status} source {sid!r} has null/missing filtration "
                                        f"fields: {missing_fields}"
                                    )
                            grader_type = row.get("grader_type")
                            if not isinstance(grader_type, str) or grader_type not in CANONICAL_GRADER_TYPES:
                                errors.append(
                                    f"/api/sources: {row_status} source {sid!r} has invalid/blank grader_type: "
                                    f"{grader_type!r}"
                                )
                            grading_env = row.get("grading_environment")
                            req_counts = grading_env.get("required_counts") if isinstance(grading_env, dict) else None
                            status_counts = grading_env.get("status_counts") if isinstance(grading_env, dict) else None
                            if (
                                not isinstance(req_counts, dict)
                                or not req_counts
                                or not isinstance(status_counts, dict)
                                or not status_counts
                            ):
                                errors.append(
                                    f"/api/sources: {row_status} source {sid!r} missing non-empty "
                                    f"grading_environment.required_counts/status_counts (would render NOT MEASURED)"
                                )
                            task_count = row.get("task_count")
                            if not _is_finite_number(task_count):
                                errors.append(
                                    f"/api/sources: {row_status} source {sid!r} has invalid/NaN task_count: "
                                    f"{task_count!r}"
                                )
                            result_val = row.get("result")
                            if not isinstance(result_val, str) or result_val not in CANONICAL_QC_RESULTS:
                                errors.append(
                                    f"/api/sources: {row_status} source {sid!r} has missing/invalid QC result "
                                    f"{result_val!r} (expected one of {sorted(CANONICAL_QC_RESULTS)}; "
                                    f"'Not assessed' is forbidden)"
                                )
                            # A Drifted row serves a release admitted before its declaration changed; it
                            # may have no frozen assessment of its own yet.
                            assessment = row.get("assessment")
                            if row_status == "Available" and (
                                not isinstance(assessment, dict) or assessment.get("status") != "complete"
                            ):
                                errors.append(
                                    f"/api/sources: Available source {sid!r} has incomplete assessment status "
                                    f"{assessment!r} (expected status='complete')"
                                )
                            if sid not in assessment_probe_ids:
                                assessment_probe_ids.append(sid)
                    else:
                        available_sources = len(rows)
                        for row in rows:
                            if (
                                isinstance(row, dict)
                                and _advertises_assessment(row)
                                and (sid := _extract_source_id(row)) is not None
                                and sid not in assessment_probe_ids
                            ):
                                assessment_probe_ids.append(sid)
            elif route == "/api/source-statuses" and isinstance(payload, dict):
                rows = payload.get("sources")
                if isinstance(rows, list):
                    status_available_ids = [
                        sid
                        for row in rows
                        if isinstance(row, dict)
                        and row.get("status") in USABLE_STATUS_VALUES
                        and (sid := _extract_source_id(row)) is not None
                    ]

        for sid in assessment_probe_ids:
            assessment_route = f"/api/assessment?source_id={quote(sid, safe='')}"
            url = f"{base_url.rstrip('/')}{assessment_route}"
            try:
                status, body = self._http_get(url)
            except Exception as exc:
                errors.append(
                    f"{assessment_route}: request error ({exc}) for source {sid!r} advertising completed assessment"
                )
                continue
            checked.append(assessment_route)
            if status != 200:
                errors.append(
                    f"{assessment_route}: HTTP {status} (source {sid!r} advertised completed assessment/result "
                    f"in /api/sources without a served assessment)"
                )
                continue
            try:
                assessment_payload: Any = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors.append(f"{assessment_route}: invalid JSON response ({exc})")
                continue
            if not isinstance(assessment_payload, dict):
                errors.append(f"{assessment_route}: expected JSON object for source {sid!r}")

        missing_from_sources = sorted(set(status_available_ids) - set(sources_ids))
        if missing_from_sources:
            errors.append(f"Available sources in /api/source-statuses missing from /api/sources: {missing_from_sources}")

        live_avail = int(live_counts.get("available_sources", 0))
        if available_sources == 0 and live_avail > 0:
            errors.append(f"/api/sources returned 0 sources while live has {live_avail}")

        return ApiProbeReport(
            ok=not errors,
            routes_checked=checked,
            available_sources=available_sources,
            sources_ids=sources_ids,
            status_available_ids=status_available_ids,
            missing_from_sources=missing_from_sources,
            errors=errors,
        )


class HeadlessPlaywrightSmokeRunner:
    """Runs headless Chromium across the 4 Atlas routes, asserting zero HTTP/JS/banner errors."""

    def __init__(self, *, timeout_ms: int = 15_000) -> None:
        self._timeout_ms = timeout_ms

    def run_smoke(self, *, base_url: str, routes: Sequence[str]) -> PlaywrightSmokeReport:
        http_errors: list[str] = []
        js_errors: list[str] = []
        error_banners: list[str] = []
        row_counts: dict[str, int] = {}
        verified: list[str] = []

        # Optional dependency: playwright is installed in browser-smoke environments, not minimal unit-test images.
        from playwright.sync_api import sync_playwright  # noqa: PLC0415

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                page = browser.new_page()
                page.on(
                    "response",
                    lambda resp: (http_errors.append(f"{resp.status} {resp.url}") if resp.status >= 400 else None),
                )
                page.on(
                    "console",
                    lambda msg: js_errors.append(msg.text) if msg.type == "error" else None,
                )
                page.on("pageerror", lambda err: js_errors.append(str(err)))

                for route in routes:
                    url = f"{base_url.rstrip('/')}{route}"
                    resp = page.goto(url, wait_until="networkidle", timeout=self._timeout_ms)
                    if resp is None or resp.status >= 400:
                        http_errors.append(f"{resp.status if resp else 'no-response'} {url}")
                    banners = page.locator("[data-atlas-error]").all_inner_texts()
                    error_banners.extend(b.strip() for b in banners if b.strip())
                    if route == "/":
                        for selector in MAIN_VIEW_METRIC_SELECTORS:
                            locator = page.locator(selector)
                            if locator.count() > 0:
                                text = locator.first.inner_text()
                                for bad_token in INVALID_METRIC_TOKENS:
                                    if bad_token in text:
                                        error_banners.append(
                                            f"main view metric {selector} rendered invalid token {bad_token!r}: "
                                            f"{text!r}"
                                        )
                        for idx, cell_text in enumerate(page.locator("#rows tr .grader-cell").all_inner_texts()):
                            cleaned = cell_text.strip()
                            if not cleaned or cleaned == "Pending":
                                error_banners.append(f"main view row {idx} rendered invalid .grader-cell: {cleaned!r}")
                        for idx, chip_text in enumerate(page.locator("#rows tr .grading-chips").all_inner_texts()):
                            cleaned = chip_text.strip()
                            if not cleaned or cleaned == "NOT MEASURED":
                                error_banners.append(f"main view row {idx} rendered invalid .grading-chips: {cleaned!r}")
                    row_counts[route] = page.locator("tbody tr").count()
                    verified.append(route)
            finally:
                browser.close()

        ok = not http_errors and not js_errors and not error_banners and all(c > 0 for c in row_counts.values())
        return PlaywrightSmokeReport(
            ok=ok,
            routes_verified=verified,
            row_counts=row_counts,
            http_errors=http_errors,
            js_errors=js_errors,
            error_banners=error_banners,
        )
