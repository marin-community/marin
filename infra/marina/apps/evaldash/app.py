# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""EvalDash: a benchmark panel and browsable run log over every Marin eval run.

A Marina Python app. The kernel mounts :func:`create_api` at ``/evaldash/api/`` behind its own
authentication and serves ``web/``'s build from ``dist/`` under ``/evaldash/``; this module is
therefore the JSON API and its serving stores.

Eval runs write one canonical ``record.json`` per run to object storage. That remains the producer
and recovery format; the app's own Postgres schema is the serving catalog. A scheduled job scans
the record roots and commits new catalog generations. Serving processes check the generation at a
bounded cadence and atomically install a newer snapshot. The ``local`` store keeps the direct object
scan used for development and journeys, with no database at all.

``/status`` reports each prefix's durable last-probe health, the active store, and the ingest
cadence. In PostgreSQL mode, ``POST /refresh`` reloads an already committed catalog generation and
queues the ingest job; in local mode it runs one ingest pass immediately, serialised with the loop.

Per-run drill-in endpoints read beyond the record: ``/runs/{id}/jobs`` and ``.../logs`` fetch live
iris job/attempt status and finelog log lines over Direct VPC egress, ``.../samples`` pages the
per-question parquet exports, and ``.../group`` plus ``/history`` serve a run's group siblings and a
model-by-task score-over-time series.

The caller is the kernel's: handlers read it with ``rigging.server_auth.get_verified_identity``.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Protocol

import google.auth
import httpx
from evalrecords.eval_policy import record_policy_violations
from evalrecords.eval_stats import (
    DEFAULT_MIN_COVERAGE,
    Completeness,
    MissingPolicy,
    SelectionRequest,
)
from evalrecords.records import (
    CW_RECORDS_PREFIX,
    LEGACY_CW_RECORDS_PREFIX,
    EvalRunRecord,
    RecordParseFailure,
    RepeatAggregate,
    list_record_paths,
    scan_records,
)
from evalrecords.repeat_aggregates import normalize_repeat_record
from evalrecords.rollout_results import score_curated_record
from fastapi import APIRouter, FastAPI
from google.auth.transport.requests import AuthorizedSession
from marina.apps import RegisteredApi, Services, registered_api
from marina.mcp import OperationRisk, operation_extension
from pydantic import BaseModel, ConfigDict
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.server_auth import get_verified_identity
from sqlalchemy.engine import Connection, Engine
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from . import playground_reports, review, samples
from .catalog import (
    CatalogFacets,
    CatalogFilters,
    CatalogPage,
    LaunchMember,
    LaunchRow,
    LaunchWithMembers,
    ModelCatalogRow,
    RunCatalog,
    RunRow,
)
from .db_migrations import apply_migrations
from .metrics import (
    ALL_COHORTS,
    RUN_FACETS,
    ComparisonModels,
    PanelMetadata,
    ScoredRecords,
    build_comparison,
    build_meta,
    build_model_detail,
    build_panel,
    comparison_models,
    display_status,
    panel_request,
    record_headline,
    run_metric_rows,
)
from .record_reconciliation import VerificationSchedule, inspect_record_paths, step_status_for_record
from .results_db import (
    catalog_generation,
    configure_prefixes,
    fetch_archived_models,
    fetch_snapshot,
    mark_prefix_failed,
    prefix_statuses,
    prune_untracked_records,
    reconcile_prefix,
    set_model_archived,
    source_states,
    verify_schema,
)

logger = logging.getLogger(__name__)

CATALOG_CHECK_INTERVAL = 10.0
DEFAULT_LEGACY_LIST_LIMIT = 200
MAX_RUNS_LIMIT = 1000
DEFAULT_CATALOG_LIMIT = 50
DEFAULT_MODEL_CATALOG_LIMIT = 24
DEFAULT_LOG_TAIL = 200
MAX_LOG_TAIL = 5000
DEFAULT_SAMPLE_LIMIT = 50
MAX_SAMPLE_LIMIT = 500
DEFAULT_REVIEW_SAMPLES = 20
MAX_REVIEW_SAMPLES = 40
# Most models one request may compare head-to-head; mirrors the SPA's picker cap.
MAX_COMPARE_MODELS = 4
REVIEW_FILTERS = ("all", "correct", "incorrect", "ungraded")

DEFAULT_INGEST_INTERVAL = 600.0
DEFAULT_REVALIDATE_AFTER = 86400.0
# The review model is cheap and fast by design; override with EVALDASH_REVIEW_MODEL.
DEFAULT_REVIEW_MODEL = "claude-haiku-4-5-20251001"

DEFAULT_RECORDS_PREFIXES = (CW_RECORDS_PREFIX, LEGACY_CW_RECORDS_PREFIX)
PREFIXES_ENV = "RECORDS_PREFIXES"
REPORT_PREFIXES_ENV = "PLAYGROUND_REPORT_PREFIXES"
STORE_ENV = "EVALDASH_STORE"
INGEST_INTERVAL_ENV = "EVALDASH_INGEST_INTERVAL"
REVALIDATE_AFTER_ENV = "EVALDASH_REVALIDATE_AFTER"
REVIEW_MODEL_ENV = "EVALDASH_REVIEW_MODEL"
INGEST_JOB_ENV = "EVALDASH_INGEST_JOB"
K8S_CRONJOB_ENV = "EVALDASH_K8S_CRONJOB"
K8S_NAMESPACE_ENV = "EVALDASH_K8S_NAMESPACE"
CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
CLOUD_RUN_JOB_PATTERN = re.compile(r"^projects/[a-z][a-z0-9-]+/locations/[a-z0-9-]+/jobs/[a-z][a-z0-9-]+$")
K8S_DNS_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
K8S_CRONJOB_PATTERN = re.compile(rf"^(?:{K8S_DNS_LABEL}/)?{K8S_DNS_LABEL}$")
K8S_SERVICEACCOUNT_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")


class PanelCellResponse(BaseModel):
    value: float
    low: float
    high: float
    interval_kind: str
    metric: str
    metric_kind: str
    repeat_aggregation: RepeatAggregate | None = None
    declared: bool
    n_scored: int
    n_benchmark: int | None
    n_attempted: int | None
    coverage: float | None
    benchmark_rate: float | None
    errors: dict[str, int]
    item_cap: int | None
    flags: list[str]
    num_fewshot: int | None
    run_id: str
    created_at: str
    version: str | None
    git_sha: str
    eval_runtime: str | None


class MissingCellResponse(BaseModel):
    reason: str
    run_id: str
    status: str
    created_at: str


class PanelAggregateResponse(BaseModel):
    value: float
    low: float
    high: float
    interval_kind: str
    covered: int
    total: int
    panel: list[str]
    missing_policy: str
    metrics: list[str]
    runtimes: list[str]


class PanelRowResponse(BaseModel):
    model: str
    archived: bool
    cells: dict[str, PanelCellResponse]
    missing: dict[str, MissingCellResponse]
    aggregate: PanelAggregateResponse | None
    covered: int
    last_updated: str | None


class PanelRequestResponse(BaseModel):
    min_coverage: float
    min_benchmark_coverage: float
    cohort: str
    cohort_version: str | None
    completeness: str
    filters: dict[str, str]
    model_query: str | None
    statuses: list[str]


class PanelFamilyResponse(BaseModel):
    """One leaderboard column: a benchmark, the settings it was run under, and the one to show."""

    family: str
    variants: list[str]
    default: str


class MetricProtocolResponse(BaseModel):
    metric: str
    kind: str


class PolicyRejectionResponse(BaseModel):
    run_id: str
    model: str
    benchmark: str
    reasons: list[str]


class PanelResponse(BaseModel):
    benchmarks: list[str]
    protocols: dict[str, MetricProtocolResponse]
    panel: list[str]
    families: list[PanelFamilyResponse]
    rows: list[PanelRowResponse]
    policy_rejections: list[PolicyRejectionResponse]
    request: PanelRequestResponse


class RunMetricRowResponse(BaseModel):
    """One row of a run's top metrics table: a declared protocol metric or an undeclared raw one."""

    model_config = ConfigDict(from_attributes=True)

    task: str
    metric: str
    value: float
    declared: bool


class RunDetailResponse(EvalRunRecord):
    headline: PanelCellResponse | None
    comparison_model: str
    policy_violations: list[str]
    metric_rows: list[RunMetricRowResponse]


class LogEntryResponse(BaseModel):
    timestamp: dict[str, object] | None = None
    source: str
    data: str
    attempt_id: int
    level: str
    key: str
    seq: str | int


class LogsResponse(BaseModel):
    reachable: bool
    error: str | None
    source: str
    role: str | None
    entries: list[LogEntryResponse]


class HistoryPointResponse(PanelCellResponse):
    status: str


class HistoryResponse(BaseModel):
    model: str
    task: str
    points: list[HistoryPointResponse]


class StoreMode(StrEnum):
    """Which store backs reads."""

    # The deployed service: the kernel's Postgres schema is the serving catalog.
    POSTGRES = "postgres"
    # Development and journeys: everything is served from the record snapshot, no database.
    LOCAL = "local"


@dataclass(frozen=True)
class EvaldashConfig:
    """Everything the environment decides, resolved once when the kernel mounts the app."""

    prefixes: tuple[str, ...]
    report_prefixes: tuple[str, ...]
    store: StoreMode
    ingest_interval: float
    revalidate_after: float
    review_model: str
    ingest_job: str | None
    k8s_cronjob: str | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> EvaldashConfig:
        """Resolve the configuration, failing on an unknown store rather than guessing one."""
        raw_prefixes = environ.get(PREFIXES_ENV) or ",".join(DEFAULT_RECORDS_PREFIXES)
        raw_report_prefixes = environ.get(REPORT_PREFIXES_ENV, ",".join(playground_reports.DEFAULT_REPORT_PREFIXES))
        store = environ.get(STORE_ENV, StoreMode.POSTGRES).strip().lower()
        if store not in tuple(StoreMode):
            raise ValueError(f"unknown {STORE_ENV}={store!r}; expected one of {[mode.value for mode in StoreMode]}")
        ingest_job = (environ.get(INGEST_JOB_ENV) or "").strip() or None
        if ingest_job is not None and not CLOUD_RUN_JOB_PATTERN.fullmatch(ingest_job):
            raise ValueError(f"invalid {INGEST_JOB_ENV}={ingest_job!r}")
        k8s_cronjob = (environ.get(K8S_CRONJOB_ENV) or "").strip() or None
        if k8s_cronjob is not None and not K8S_CRONJOB_PATTERN.fullmatch(k8s_cronjob):
            raise ValueError(f"invalid {K8S_CRONJOB_ENV}={k8s_cronjob!r}")
        if k8s_cronjob is not None and "/" not in k8s_cronjob:
            k8s_namespace = (environ.get(K8S_NAMESPACE_ENV) or "").strip()
            if k8s_namespace:
                k8s_cronjob = f"{k8s_namespace}/{k8s_cronjob}"
        if ingest_job is not None and k8s_cronjob is not None:
            raise ValueError(f"set at most one of {INGEST_JOB_ENV} and {K8S_CRONJOB_ENV}")
        mode = StoreMode(store)
        if mode is StoreMode.POSTGRES and INGEST_INTERVAL_ENV in environ:
            raise ValueError(f"{INGEST_INTERVAL_ENV} is only supported with {StoreMode.LOCAL.value!r} storage")
        return cls(
            prefixes=tuple(part.strip() for part in raw_prefixes.split(",") if part.strip()),
            report_prefixes=tuple(part.strip() for part in raw_report_prefixes.split(",") if part.strip()),
            store=mode,
            ingest_interval=float(environ.get(INGEST_INTERVAL_ENV, DEFAULT_INGEST_INTERVAL)),
            revalidate_after=float(environ.get(REVALIDATE_AFTER_ENV, DEFAULT_REVALIDATE_AFTER)),
            review_model=environ.get(REVIEW_MODEL_ENV, DEFAULT_REVIEW_MODEL),
            ingest_job=ingest_job,
            k8s_cronjob=k8s_cronjob,
        )


def trigger_cloud_run_job(job: str) -> str:
    """Start one Cloud Run job execution and return the long-running operation name."""
    credentials, _project = google.auth.default(scopes=(CLOUD_PLATFORM_SCOPE,))
    with AuthorizedSession(credentials) as session:
        response = session.post(f"https://run.googleapis.com/v2/{job}:run", timeout=30)
        response.raise_for_status()
        operation = response.json()
    name = operation.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("Cloud Run returned an operation without a name")
    return name


def _k8s_cronjob_target(cronjob: str, namespace: str | None) -> tuple[str, str]:
    if "/" in cronjob:
        resolved_ns, cronjob_name = cronjob.split("/", 1)
    else:
        resolved_ns = namespace or (K8S_SERVICEACCOUNT_DIR / "namespace").read_text(encoding="utf-8").strip()
        cronjob_name = cronjob
    if not resolved_ns or not cronjob_name:
        raise ValueError(f"invalid Kubernetes CronJob target {cronjob!r}")
    return resolved_ns, cronjob_name


def _k8s_client_config(
    api_base: str | None, token: str | None, ca_cert: str | bool | None
) -> tuple[str, dict[str, str], str | bool]:
    if api_base is None:
        host = os.environ.get("KUBERNETES_SERVICE_HOST")
        port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
        if not host:
            raise RuntimeError("KUBERNETES_SERVICE_HOST is not set; cannot trigger in-cluster CronJob")
        api_base = f"https://{host}:{port}"
    resolved_token = (
        token if token is not None else (K8S_SERVICEACCOUNT_DIR / "token").read_text(encoding="utf-8").strip()
    )
    verify: str | bool = ca_cert if ca_cert is not None else str(K8S_SERVICEACCOUNT_DIR / "ca.crt")
    headers = {"Authorization": f"Bearer {resolved_token}", "Accept": "application/json"}
    return api_base.rstrip("/"), headers, verify


def _job_manifest_from_cronjob(namespace: str, cronjob_name: str, cj_body: dict[str, object]) -> dict[str, object]:
    spec = cj_body.get("spec")
    job_template = spec.get("jobTemplate") if isinstance(spec, dict) else None
    job_spec = job_template.get("spec") if isinstance(job_template, dict) else None
    if not isinstance(job_spec, dict):
        raise ValueError(f"CronJob {namespace}/{cronjob_name} has no spec.jobTemplate.spec")
    template_meta = job_template.get("metadata") if isinstance(job_template, dict) else None
    raw_annotations = template_meta.get("annotations") if isinstance(template_meta, dict) else None
    raw_labels = template_meta.get("labels") if isinstance(template_meta, dict) else None
    metadata: dict[str, object] = {
        "generateName": f"{cronjob_name}-manual-",
        "namespace": namespace,
        "labels": dict(raw_labels) if isinstance(raw_labels, dict) else {},
        "annotations": {
            **(dict(raw_annotations) if isinstance(raw_annotations, dict) else {}),
            "cronjob.kubernetes.io/instantiate": "manual",
        },
    }
    cj_meta = cj_body.get("metadata")
    uid = cj_meta.get("uid") if isinstance(cj_meta, dict) else None
    if isinstance(uid, str) and uid:
        metadata["ownerReferences"] = [
            {
                "apiVersion": "batch/v1",
                "kind": "CronJob",
                "name": cronjob_name,
                "uid": uid,
                "controller": True,
                "blockOwnerDeletion": True,
            }
        ]
    return {"apiVersion": "batch/v1", "kind": "Job", "metadata": metadata, "spec": job_spec}


def trigger_k8s_cronjob(
    cronjob: str,
    *,
    namespace: str | None = None,
    api_base: str | None = None,
    token: str | None = None,
    ca_cert: str | bool | None = None,
    transport: httpx.BaseTransport | None = None,
) -> str:
    """Instantiate one Kubernetes Job from an existing CronJob and return ``<namespace>/<job_name>``."""
    resolved_ns, cronjob_name = _k8s_cronjob_target(cronjob, namespace)
    base_url, headers, verify = _k8s_client_config(api_base, token, ca_cert)
    with httpx.Client(base_url=base_url, headers=headers, verify=verify, timeout=30.0, transport=transport) as client:
        cj_response = client.get(f"/apis/batch/v1/namespaces/{resolved_ns}/cronjobs/{cronjob_name}")
        cj_response.raise_for_status()
        job_payload = _job_manifest_from_cronjob(resolved_ns, cronjob_name, cj_response.json())
        create_response = client.post(f"/apis/batch/v1/namespaces/{resolved_ns}/jobs", json=job_payload)
        create_response.raise_for_status()
        created = create_response.json()
    job_name = (created.get("metadata") or {}).get("name")
    if not isinstance(job_name, str) or not job_name:
        raise ValueError("Kubernetes returned a Job without metadata.name")
    return f"{resolved_ns}/{job_name}"


# --------------------------------------------------------------------------------------
# Record stores
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StoreInfo:
    """Which store serves reads and, for Postgres, the instance/database behind it."""

    backend: str
    instance: str | None
    database: str | None
    record_count: int
    catalog_generation: int | None
    snapshot_updated_at: str | None
    catalog_error: str | None


def _deduplicate_records(records: list[EvalRunRecord]) -> list[EvalRunRecord]:
    """Keep the first record for each run ID so prefix order defines migration precedence."""
    by_id: dict[str, EvalRunRecord] = {}
    for record in records:
        by_id.setdefault(record.run_id, record)
    return list(by_id.values())


def _group_sibling_row(record: EvalRunRecord) -> dict:
    """One sibling run in a group, for the run-detail group panel."""
    return {
        "run_id": record.run_id,
        "eval_name": record.evaluation.name,
        "model_name": record.model.name,
        "status": display_status(record),
        "created_at": record.created_at,
    }


class _RecordSnapshot:
    def __init__(self, records: list[EvalRunRecord]) -> None:
        self.records = records
        self.by_id = {record.run_id: record for record in records}
        self.catalog = RunCatalog(records)
        self._metadata: PanelMetadata | None = None
        self._metadata_lock = threading.Lock()
        self._scored: ScoredRecords | None = None
        self._scored_without_archived: tuple[frozenset[str], ScoredRecords] | None = None
        self._scored_lock = threading.Lock()

    def meta(self) -> PanelMetadata:
        # Panel metadata scans scores. Build it only for callers of /meta.
        with self._metadata_lock:
            if self._metadata is None:
                self._metadata = build_meta(self.records, scored=self.scored())
            return self._metadata.copy()

    def scored(self, excluded_models: frozenset[str] = frozenset()) -> ScoredRecords:
        with self._scored_lock:
            if self._scored is None:
                self._scored = ScoredRecords(self.records)
            if not excluded_models:
                return self._scored
            filtered = self._scored_without_archived
            if filtered is None or filtered[0] != excluded_models:
                filtered = (excluded_models, self._scored.without_models(excluded_models))
                self._scored_without_archived = filtered
            return filtered[1]


class RecordStore:
    """Expose dashboard query views over one consistent in-memory record snapshot."""

    backend = "memory"

    def __init__(self) -> None:
        self._current = _RecordSnapshot([])
        self._archived: set[str] = set()
        self._lock = threading.Lock()

    def _set_snapshot(self, records: list[EvalRunRecord]) -> None:
        snapshot = _RecordSnapshot(records)
        with self._lock:
            self._current = snapshot

    def _snapshot(self) -> _RecordSnapshot:
        with self._lock:
            return self._current

    def store_info(self) -> StoreInfo:
        return StoreInfo(
            backend=self.backend,
            instance=None,
            database=None,
            record_count=len(self._snapshot().records),
            catalog_generation=None,
            snapshot_updated_at=None,
            catalog_error=None,
        )

    def refresh(self, records: list[EvalRunRecord]) -> None:
        """Replace the direct-scan snapshot used by the local store."""
        records = [normalize_repeat_record(record) for record in _deduplicate_records(records)]
        self._set_snapshot(records)
        logger.info("memory store refreshed: %d records", len(records))

    def archived_models(self) -> set[str]:
        """Model names hidden from the headline panel. In-memory in the base; a table in Postgres."""
        with self._lock:
            return set(self._archived)

    def set_model_archived(self, model_name: str, archived: bool, updated_by: str | None) -> None:
        with self._lock:
            if archived:
                self._archived.add(model_name)
            else:
                self._archived.discard(model_name)

    def get_record(self, run_id: str) -> dict | None:
        record = self._snapshot().by_id.get(run_id)
        return (
            {**record.model_dump(mode="json", by_alias=True), "comparison_model": record.model.name}
            if record is not None
            else None
        )

    def catalog_runs(self, filters: CatalogFilters, offset: int, limit: int) -> CatalogPage[RunRow]:
        return self._snapshot().catalog.run_page(filters, offset, limit)

    def catalog_launches(self, filters: CatalogFilters, offset: int, limit: int) -> CatalogPage[LaunchRow]:
        launches = self._snapshot().catalog.matching_launches(filters)
        rows = [launch.row() for launch in launches[offset : offset + limit]]
        return CatalogPage(rows, len(launches), limit)

    def launches_with_members(self, filters: CatalogFilters, limit: int) -> list[LaunchWithMembers]:
        """Return matching launches newest first, with eval members oldest first and available headline scores."""
        launches = self._snapshot().catalog.matching_launches(filters)
        return [
            {**launch.row(), "evals": [_group_member(run.record) for run in reversed(launch.members)]}
            for launch in launches[:limit]
        ]

    def catalog_facets(self) -> CatalogFacets:
        return {"run_facets": self._snapshot().catalog.facets()}

    def catalog_models(
        self, query: str, cohort: str, *, include_archived: bool, offset: int, limit: int
    ) -> CatalogPage[ModelCatalogRow]:
        return self._snapshot().catalog.model_page(
            query, cohort, self.archived_models(), include_archived=include_archived, offset=offset, limit=limit
        )

    def panel(self, request: SelectionRequest, aggregate: MissingPolicy | None, include_archived: bool) -> dict:
        """The model x benchmark panel the request selects, over the snapshot.

        Archived models are dropped unless requested; when included, their rows carry
        ``archived: true`` so the UI can style them apart.
        """
        snapshot = self._snapshot()
        archived = frozenset(self.archived_models())
        scored = snapshot.scored() if include_archived else snapshot.scored(archived)
        return build_panel(scored.records, request, archived, aggregate, scored=scored)

    def comparison_models(self, request: SelectionRequest) -> ComparisonModels:
        return comparison_models(self._snapshot().scored(), request)

    def comparison(self, request: SelectionRequest, models: tuple[str, ...]) -> dict:
        """Head-to-head difference intervals between named models, over the snapshot.

        Archived models are always in scope: naming a model is an explicit request for it.
        """
        snapshot = self._snapshot()
        return build_comparison(snapshot.records, request, models, scored=snapshot.scored())

    def meta(self) -> PanelMetadata:
        metadata = self._snapshot().meta()
        metadata["archived_models"] = sorted(self.archived_models())
        return metadata

    def history(self, model: str, task: str, request: SelectionRequest) -> list[dict]:
        """Return recorded scores across versions under the selected policy admission rule."""
        return self._snapshot().scored().history(model, task, request)

    def model_detail(self, model: str, request: SelectionRequest) -> dict | None:
        """One model's aggregated detail view: cohorts, per-eval history, and every run.

        ``None`` when the model has no records, so the route can answer 404.
        """
        snapshot = self._snapshot()
        return build_model_detail(snapshot.records, model, request, scored=snapshot.scored())

    def group_siblings(self, group_id: str, exclude_run_id: str) -> list[dict]:
        records = self._snapshot().records
        siblings = [
            _group_sibling_row(record)
            for record in records
            if record.group_id == group_id and record.run_id != exclude_run_id
        ]
        siblings.sort(key=lambda sibling: sibling["created_at"] or "", reverse=True)
        return siblings


class MemoryRecordStore(RecordStore):
    """Serves every view from the object-store record snapshot, with no database.

    Used for local development and offline runs (``EVALDASH_STORE=local``): records listed from
    ``RECORDS_PREFIXES`` fill the snapshot, archive state lives in memory, and there is no Postgres
    index. The base class already implements every read from the snapshot, so this is the base
    behaviour under an explicit, intentional name.
    """

    backend = "memory"


class PgRecordStore(RecordStore):
    """Boots and serves from a committed PostgreSQL catalog generation."""

    backend = "postgres"

    def __init__(self, engine: Engine, now: Callable[[], float] = time.monotonic) -> None:
        super().__init__()
        self._engine = engine
        self._now = now
        self._refresh_lock = threading.Lock()
        self._next_catalog_check = 0.0
        # The kernel owns the connection, so all this store can name is where the engine points:
        # a host and database for a URL engine, nothing for one built on the Cloud SQL connector.
        self._instance = engine.url.host
        self._database = engine.url.database
        snapshot = fetch_snapshot(engine)
        self._catalog_generation = snapshot.generation
        self._snapshot_updated_at = snapshot.updated_at
        self._catalog_error: str | None = None
        self._set_snapshot(snapshot.records)

    def store_info(self) -> StoreInfo:
        self.refresh_if_due()
        with self._lock:
            return StoreInfo(
                backend=self.backend,
                instance=self._instance,
                database=self._database,
                record_count=len(self._current.records),
                catalog_generation=self._catalog_generation,
                snapshot_updated_at=self._snapshot_updated_at.isoformat(),
                catalog_error=self._catalog_error,
            )

    def _load_newer_catalog(self) -> None:
        generation = catalog_generation(self._engine)
        with self._lock:
            current_generation = self._catalog_generation
        if generation <= current_generation:
            return
        snapshot = fetch_snapshot(self._engine)
        current = _RecordSnapshot(snapshot.records)
        with self._lock:
            if snapshot.generation <= self._catalog_generation:
                return
            self._current = current
            self._catalog_generation = snapshot.generation
            self._snapshot_updated_at = snapshot.updated_at
        logger.info("postgres store loaded generation %d with %d records", snapshot.generation, len(snapshot.records))

    def reload_if_changed(self) -> None:
        """Check immediately for a newer committed catalog and install it once."""
        with self._refresh_lock:
            try:
                self._load_newer_catalog()
            except Exception as exc:
                self.set_catalog_error(f"{type(exc).__name__}: {exc}")
                raise
            self.set_catalog_error(None)

    def refresh_if_due(self) -> None:
        """Refresh the cached catalog at most once per check interval, serving stale data on failure."""
        with self._refresh_lock:
            now = self._now()
            if now < self._next_catalog_check:
                return
            self._next_catalog_check = now + CATALOG_CHECK_INTERVAL
            try:
                self._load_newer_catalog()
            except Exception as exc:
                self.set_catalog_error(f"{type(exc).__name__}: {exc}")
                logger.exception("catalog generation check failed; serving the previous snapshot")
                return
            self.set_catalog_error(None)

    def _snapshot(self) -> _RecordSnapshot:
        self.refresh_if_due()
        return super()._snapshot()

    def set_catalog_error(self, error: str | None) -> None:
        with self._lock:
            self._catalog_error = error

    @property
    def engine(self) -> Engine:
        return self._engine

    def archived_models(self) -> set[str]:
        return fetch_archived_models(self._engine)

    def set_model_archived(self, model_name: str, archived: bool, updated_by: str | None) -> None:
        set_model_archived(self._engine, model_name, archived, updated_by)


def create_store(services: Services, config: EvaldashConfig) -> RecordStore:
    """The store this process serves reads from.

    ``postgres`` reads the committed catalog generation in the app's own schema, which must
    already be migrated. ``local`` serves entirely from the object-store record snapshot with
    no database, for development and journeys against a ``RECORDS_PREFIXES`` directory.
    """
    if config.store is StoreMode.LOCAL:
        logger.info("%s=local: serving from the record snapshot, no database", STORE_ENV)
        return MemoryRecordStore()
    engine = services.engine()
    verify_schema(engine)
    store = PgRecordStore(engine)
    logger.info(
        "loaded the eval catalog: generation %s with %d records",
        store.store_info().catalog_generation,
        store.store_info().record_count,
    )
    return store


# --------------------------------------------------------------------------------------
# Record ingest
# --------------------------------------------------------------------------------------


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


async def _run_periodically(
    operation: Callable[[], Awaitable[object]],
    interval: float,
    label: str,
    set_error: Callable[[str | None], None],
) -> None:
    while True:
        try:
            await operation()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            set_error(error)
            logger.exception("%s failed; retrying in %ss", label, interval)
        else:
            set_error(None)
        await asyncio.sleep(interval)


@dataclass
class PrefixProbe:
    """Health of the most recent listing of one records prefix.

    ``error`` is None exactly when the last probe succeeded; ``last_success_time`` and
    ``record_count`` retain their last good values across a subsequent failing probe.
    """

    prefix: str
    last_probe_time: str | None = None
    last_success_time: str | None = None
    record_count: int | None = None
    error: str | None = None
    parse_failures: list[RecordParseFailure] = field(default_factory=list)
    """Records under this prefix that were found but failed to parse on the last successful listing --
    dropped from the snapshot and surfaced here rather than only logged. Empty when all parsed."""


class Ingestor:
    """Runs the periodic ingest and tracks per-prefix probe health.

    Each pass probes every prefix, then refreshes the store from the union of what was found. A
    prefix whose listing fails this pass contributes its last successfully-listed records instead
    of nothing, so a transient outage on one prefix (missing CW keys, a GCS blip) cannot make runs
    from that prefix disappear from the store's in-memory snapshot -- only a failure on the very
    first pass, before any prefix has ever listed successfully, leaves it empty. ``run_once`` holds
    ``_lock`` for the whole pass, so the background loop and a manual ``/api/refresh`` never ingest
    concurrently — whichever arrives second waits for the first to finish, then runs its own pass.
    """

    def __init__(self, store: RecordStore, prefixes: tuple[str, ...], interval: float) -> None:
        """Create an ingestor whose prefixes are ordered from highest to lowest precedence."""
        self._store = store
        self._prefixes = prefixes
        self.interval = interval
        self._lock = asyncio.Lock()
        self._probes = {prefix: PrefixProbe(prefix=prefix) for prefix in prefixes}
        self._last_good: dict[str, list[EvalRunRecord]] = {prefix: [] for prefix in prefixes}
        self._record_cache: dict[str, dict[str, EvalRunRecord]] = {prefix: {} for prefix in prefixes}
        self.last_pass_time: str | None = None
        self.cycle_error: str | None = None

    async def run_once(self) -> tuple[str, ...]:
        """Run one ingest pass and return the prefixes whose listings failed."""
        if not self._prefixes:
            # No roots to scan: leave the (externally populated) store untouched rather than
            # refreshing it to empty.
            return ()
        async with self._lock:
            records: list[EvalRunRecord] = []
            failed_prefixes: list[str] = []
            for prefix in self._prefixes:
                probe = self._probes[prefix]
                probe.last_probe_time = _utcnow_iso()
                try:
                    scan = await asyncio.to_thread(scan_records, prefix, self._record_cache[prefix])
                    found = [
                        score_curated_record(record.model_copy(update={"step_status": step_status_for_record(path)}))
                        for path, record in scan.records_by_path.items()
                    ]
                    failures = list(scan.failures)
                except Exception as exc:
                    # One unreachable store (missing CW keys, transient outage) must not hide the
                    # rest, and must not drop this prefix's previously-ingested runs from the
                    # snapshot -- carry its last-good listing forward instead.
                    probe.error = f"{type(exc).__name__}: {exc}"
                    failed_prefixes.append(prefix)
                    logger.exception("ingest: listing %s failed; keeping last-good records this pass", prefix)
                    records.extend(self._last_good[prefix])
                    continue
                probe.last_success_time = probe.last_probe_time
                probe.record_count = len(found)
                probe.parse_failures = failures
                probe.error = None
                logger.info("ingest: %d records (%d unparseable) from %s", len(found), len(failures), prefix)
                self._last_good[prefix] = found
                self._record_cache[prefix] = scan.records_by_path
                records.extend(found)
            await asyncio.to_thread(self._store.refresh, records)
            self.last_pass_time = _utcnow_iso()
            return tuple(failed_prefixes)

    async def run_loop(self) -> None:
        if not self._prefixes:
            return  # ingestion disabled; nothing to poll
        await _run_periodically(self.run_once, self.interval, "ingest cycle", self._set_cycle_error)

    def _set_cycle_error(self, error: str | None) -> None:
        self.cycle_error = error

    def status(self) -> dict:
        """Serialisable ingest health: cadence, last full pass, and each prefix's probe."""
        return {
            "interval_seconds": self.interval,
            "revalidate_after_seconds": None,
            "last_pass_time": self.last_pass_time,
            "cycle_error": self.cycle_error,
            "prefixes": [asdict(self._probes[prefix]) for prefix in self._prefixes],
        }


class PostgresIngestor:
    """Reconcile object membership and versions into PostgreSQL in one job or manual pass."""

    def __init__(
        self,
        engine: Engine,
        prefixes: tuple[str, ...],
        interval: float,
        revalidate_after: float,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._engine = engine
        self._prefixes = prefixes
        self.interval = interval
        self.revalidate_after = revalidate_after
        self._now = now

    async def run_once(self) -> tuple[str, ...]:
        """Run one reconciliation pass and return the prefixes whose listings failed."""
        if not self._prefixes:
            return ()
        await asyncio.to_thread(configure_prefixes, self._engine, self._prefixes)
        failed_prefixes: list[str] = []
        for prefix in self._prefixes:
            probe_at = self._now()
            try:
                paths = await asyncio.to_thread(list_record_paths, prefix)
                states = await asyncio.to_thread(source_states, self._engine, prefix)
                observations = await asyncio.to_thread(
                    inspect_record_paths,
                    paths,
                    states,
                    VerificationSchedule(
                        checked_at=probe_at,
                        retry_after=self.interval,
                        revalidate_after=self.revalidate_after,
                    ),
                )
                await asyncio.to_thread(
                    reconcile_prefix,
                    self._engine,
                    prefix,
                    paths,
                    observations,
                    probe_at,
                    self.interval,
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                logger.exception("reconcile: %s failed; keeping its committed catalog rows", prefix)
                await asyncio.to_thread(mark_prefix_failed, self._engine, prefix, probe_at, error)
                failed_prefixes.append(prefix)
                continue
            logger.info(
                "reconcile: %d candidates, %d checked from %s",
                len(paths),
                len(observations),
                prefix,
            )
        await asyncio.to_thread(prune_untracked_records, self._engine, self._prefixes)
        return tuple(failed_prefixes)

    def status(self) -> dict:
        probes = []
        rows = {row.prefix: row for row in prefix_statuses(self._engine)}
        for prefix in self._prefixes:
            row = rows.get(prefix)
            probe = PrefixProbe(prefix=prefix)
            if row is not None:
                probe.last_probe_time = row.last_probe_at.isoformat() if row.last_probe_at else None
                probe.last_success_time = row.last_success_at.isoformat() if row.last_success_at else None
                probe.record_count = row.record_count
                probe.error = row.error
            probe.parse_failures = [
                RecordParseFailure(path=path, error=state.error)
                for path, state in sorted(source_states(self._engine, prefix).items())
                if state.error is not None
            ]
            probes.append(probe)
        last_pass_time = max((probe.last_probe_time for probe in probes if probe.last_probe_time), default=None)
        return {
            "interval_seconds": self.interval,
            "revalidate_after_seconds": self.revalidate_after,
            "last_pass_time": last_pass_time,
            "cycle_error": None,
            "prefixes": [asdict(probe) for probe in probes],
        }


class ApiWithBackgroundLoops:
    """Start local-store ingestion once before serving the first HTTP request."""

    def __init__(self, app: ASGIApp, loops: tuple[Callable[[], Awaitable[None]], ...]) -> None:
        self._app = app
        self._loops = loops
        self._tasks: list[asyncio.Task] = []

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and not self._tasks:
            self._tasks = [asyncio.create_task(loop()) for loop in self._loops]
        await self._app(scope, receive, send)


# --------------------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------------------


def _current_user() -> str | None:
    """The caller the kernel authenticated: an email address, ``anonymous`` on loopback, or None
    when the API is exercised outside the kernel's mount."""
    identity = get_verified_identity()
    return identity.user_id if identity is not None else None


class BadRequest(ValueError):
    """A query parameter the server will not guess at, surfaced to the caller as a 400."""


def _catalog_limit(raw: str | None, default: int) -> int:
    return _parse_int(raw, default=default, low=1, high=MAX_RUNS_LIMIT)


def _parse_int(raw: str | None, *, default: int, low: int, high: int) -> int:
    """Parse a query-param int, clamped to ``[low, high]``; ``default`` on absent/unparseable."""
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(low, min(value, high))


def _parse_flag(raw: str | None) -> bool:
    return raw in ("1", "true")


def _parse_names(raw: str | None) -> tuple[str, ...] | None:
    """A comma-separated benchmark selection, or None for "every benchmark present"."""
    if not raw:
        return None
    names = tuple(part.strip() for part in raw.split(",") if part.strip())
    return names or None


def _parse_coverage(raw: str | None, name: str = "min_coverage") -> float:
    """The coverage floor a result must clear to be displayed."""
    if not raw:
        return DEFAULT_MIN_COVERAGE
    try:
        value = float(raw)
    except ValueError as exc:
        raise BadRequest(f"{name} must be a number in [0, 1], got {raw!r}") from exc
    if not 0.0 <= value <= 1.0:
        raise BadRequest(f"{name} must be in [0, 1], got {value}")
    return value


def _parse_aggregate(raw: str | None) -> MissingPolicy | None:
    """The cross-benchmark aggregation policy, or None for no aggregate at all.

    Absent by default: a mean across benchmarks has no interpretation without a declared panel and
    missing-data policy, so a caller has to ask for one and say which policy it wants. An unrecognized
    policy is an error rather than "no aggregate": the two answer different questions, and silently
    substituting one for the other hides the typo.
    """
    if not raw:
        return None
    try:
        return MissingPolicy(raw)
    except ValueError as exc:
        policies = ", ".join(policy.value for policy in MissingPolicy)
        raise BadRequest(f"unknown aggregate policy {raw!r}; expected one of: {policies}") from exc


def _parse_review_n(raw: object) -> int:
    """Clamp the review sample count to ``[1, MAX_REVIEW_SAMPLES]``; the default on absent/unparseable."""
    if raw is None:
        return DEFAULT_REVIEW_SAMPLES
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_REVIEW_SAMPLES
    return max(1, min(value, MAX_REVIEW_SAMPLES))


def _collect_job_status(gateway: ClusterGatewayLike, jobs: dict[str, str]) -> list[dict]:
    """Live iris job status for each pipeline role in a record's ``jobs`` map, order preserved."""
    return [{"role": role, "job_path": path, **gateway.job_status(path)} for role, path in jobs.items()]


class IngestorLike(Protocol):
    interval: float

    async def run_once(self) -> tuple[str, ...]: ...

    def status(self) -> dict: ...


def _status_payload(store: RecordStore, ingestor: IngestorLike) -> dict:
    """The ``/api/status`` body: which store serves reads plus ingest/probe health."""
    return {"store": asdict(store.store_info()), "ingest": ingestor.status()}


def _run_headline(record: EvalRunRecord) -> dict | None:
    """Return an admitted run's primary grade, or None when it scored nothing or violates policy."""
    if record_policy_violations(record):
        return None
    return record_headline(record)


def _group_member(record: EvalRunRecord) -> LaunchMember:
    """One eval within a launch: its identity, status, and headline score for the expanded group row."""
    return {
        "run_id": record.run_id,
        "eval_name": record.evaluation.name,
        "status": display_status(record),
        "step_status": record.step_status,
        "created_at": record.created_at,
        "headline": _run_headline(record),
    }


class ClusterGatewayLike(Protocol):
    """The live-status surface the run-detail endpoints call: real Iris/finelog, or a local no-op."""

    def job_status(self, job_path: str) -> dict: ...

    def fetch_logs(self, job_path: str, *, max_lines: int, substring: str | None) -> dict: ...


class NullClusterGateway:
    """Local-mode gateway: every live query degrades to unreachable, exactly as the real gateway does
    off-VPC, without any GCE discovery or RPC. Keeps run-detail working with no cluster access."""

    def job_status(self, job_path: str) -> dict:
        return {"reachable": False, "error": "local mode: cluster unavailable", "job": None, "tasks": []}

    def fetch_logs(self, job_path: str, *, max_lines: int, substring: str | None) -> dict:
        return {"reachable": False, "error": "local mode: cluster unavailable", "source": "", "entries": []}


def _ingestor_and_loop(
    store: RecordStore, config: EvaldashConfig
) -> tuple[IngestorLike, Callable[[], Awaitable[None]] | None]:
    ingestor: IngestorLike
    if isinstance(store, PgRecordStore):
        ingestor = PostgresIngestor(store.engine, config.prefixes, config.ingest_interval, config.revalidate_after)
        return ingestor, None
    local_ingestor = Ingestor(store, config.prefixes, config.ingest_interval)
    return local_ingestor, local_ingestor.run_loop


def _catalog_router(store: RecordStore) -> APIRouter:
    router = APIRouter()

    @router.get("/catalog")
    async def api_catalog(request: Request) -> JSONResponse:
        params = request.query_params
        view = params.get("view", "launches")
        if view == "launches":
            query = store.catalog_launches
        elif view == "runs":
            query = store.catalog_runs
        else:
            return JSONResponse({"error": "view must be launches or runs"}, status_code=400)
        offset = _parse_int(params.get("offset"), default=0, low=0, high=sys.maxsize)
        limit = _catalog_limit(params.get("limit"), DEFAULT_CATALOG_LIMIT)
        page = await asyncio.to_thread(query, CatalogFilters.from_query(params), offset, limit)
        return JSONResponse(asdict(page))

    @router.get("/catalog/facets")
    async def api_catalog_facets() -> JSONResponse:
        return JSONResponse(await asyncio.to_thread(store.catalog_facets))

    @router.get("/catalog/models")
    async def api_catalog_models(request: Request) -> JSONResponse:
        params = request.query_params
        offset = _parse_int(params.get("offset"), default=0, low=0, high=sys.maxsize)
        limit = _catalog_limit(params.get("limit"), DEFAULT_MODEL_CATALOG_LIMIT)
        page = await asyncio.to_thread(
            store.catalog_models,
            params.get("q", "").strip().casefold(),
            params.get("cohort") or ALL_COHORTS,
            include_archived=_parse_flag(params.get("include_archived")),
            offset=offset,
            limit=limit,
        )
        return JSONResponse(asdict(page))

    return router


def _run_router(store: RecordStore, gateway: ClusterGatewayLike, config: EvaldashConfig) -> APIRouter:
    router = APIRouter()

    @router.get("/runs")
    async def api_runs(request: Request) -> JSONResponse:
        params = request.query_params
        filters = replace(CatalogFilters.from_query(params), query="")
        limit = _catalog_limit(params.get("limit"), DEFAULT_LEGACY_LIST_LIMIT)
        page = await asyncio.to_thread(store.catalog_runs, filters, 0, limit)
        return JSONResponse(page.rows)

    @router.get(
        "/runs/{run_id}",
        operation_id="read_run",
        summary="Read an evaluation run",
        description="Read one evaluation record together with its rolled-up headline result.",
        response_model=RunDetailResponse,
        openapi_extra=operation_extension(OperationRisk.READ),
    )
    async def api_run_detail(run_id: str) -> RunDetailResponse | JSONResponse:
        record = await asyncio.to_thread(store.get_record, run_id)
        if record is None:
            return JSONResponse({"error": "unknown run_id"}, status_code=404)
        parsed = EvalRunRecord.model_validate(record)
        return RunDetailResponse.model_validate(
            {
                **record,
                "headline": _run_headline(parsed),
                "policy_violations": list(record_policy_violations(parsed)),
                "metric_rows": run_metric_rows(parsed),
            }
        )

    @router.get("/runs/{run_id}/jobs")
    async def api_run_jobs(request: Request) -> JSONResponse:
        record = await asyncio.to_thread(store.get_record, request.path_params["run_id"])
        if record is None:
            return JSONResponse({"error": "unknown run_id"}, status_code=404)
        roles = await asyncio.to_thread(_collect_job_status, gateway, record.get("jobs") or {})
        return JSONResponse({"roles": roles})

    @router.get(
        "/runs/{run_id}/logs",
        operation_id="read_logs",
        summary="Read run logs",
        description="Read a bounded tail of Finelog entries for one role in an evaluation run.",
        response_model=LogsResponse,
        openapi_extra=operation_extension(OperationRisk.READ),
    )
    async def api_run_logs(
        run_id: str,
        role: str,
        tail: str | None = None,
        substring: str | None = None,
    ) -> LogsResponse | JSONResponse:
        record = await asyncio.to_thread(store.get_record, run_id)
        if record is None:
            return JSONResponse({"error": "unknown run_id"}, status_code=404)
        jobs = record.get("jobs") or {}
        if role not in jobs:
            return JSONResponse({"error": f"run has no {role!r} job"}, status_code=404)
        max_lines = _parse_int(tail, default=DEFAULT_LOG_TAIL, low=1, high=MAX_LOG_TAIL)
        payload = await asyncio.to_thread(
            gateway.fetch_logs, jobs[role], max_lines=max_lines, substring=substring or None
        )
        payload["role"] = role
        return LogsResponse.model_validate(payload)

    @router.get("/runs/{run_id}/samples/tasks")
    async def api_run_samples_tasks(request: Request) -> JSONResponse:
        record = await asyncio.to_thread(store.get_record, request.path_params["run_id"])
        if record is None:
            return JSONResponse({"error": "unknown run_id"}, status_code=404)
        payload = await asyncio.to_thread(samples.list_sample_tasks, record.get("results_path"))
        return JSONResponse(payload.model_dump(mode="json"))

    @router.get(
        "/runs/{run_id}/samples",
        operation_id="read_samples",
        summary="Read evaluation samples",
        description="Read one bounded page of samples and grading results for a task in an evaluation run.",
        response_model=samples.SamplesResponse,
        openapi_extra=operation_extension(OperationRisk.READ),
    )
    async def api_run_samples(
        run_id: str,
        task: str,
        offset: str | None = None,
        limit: str | None = None,
        correct: str | None = None,
        extraction_filter: str | None = None,
    ) -> samples.SamplesResponse | JSONResponse:
        record = await asyncio.to_thread(store.get_record, run_id)
        if record is None:
            return JSONResponse({"error": "unknown run_id"}, status_code=404)
        if not task:
            return JSONResponse({"error": "task is required"}, status_code=400)
        typed_record = EvalRunRecord.model_validate(record)
        metric = samples.sample_metric(typed_record, task)
        payload = await asyncio.to_thread(
            samples.fetch_samples,
            record.get("results_path"),
            task,
            offset=_parse_int(offset, default=0, low=0, high=10_000_000),
            limit=_parse_int(limit, default=DEFAULT_SAMPLE_LIMIT, low=1, high=MAX_SAMPLE_LIMIT),
            correct=correct or "all",
            extraction_filter=extraction_filter or None,
            primary_metric_name=metric.source_name if metric is not None else None,
            primary_metric_kind=metric.kind if metric is not None else None,
        )
        return payload

    @router.get("/runs/{run_id}/samples/artifact")
    async def api_run_samples_artifact(request: Request) -> JSONResponse:
        params = request.query_params
        record = await asyncio.to_thread(store.get_record, request.path_params["run_id"])
        if record is None:
            return JSONResponse({"error": "unknown run_id"}, status_code=404)
        uri = params.get("uri")
        if not uri:
            return JSONResponse({"error": "uri is required"}, status_code=400)
        payload = await asyncio.to_thread(samples.fetch_artifact, record.get("results_path"), uri)
        return JSONResponse(payload.model_dump(mode="json"))

    @router.post("/runs/{run_id}/samples/review")
    async def api_run_samples_review(request: Request) -> JSONResponse:
        record = await asyncio.to_thread(store.get_record, request.path_params["run_id"])
        if record is None:
            return JSONResponse({"error": "unknown run_id"}, status_code=404)
        body = await request.json()
        task = body.get("task")
        if not task:
            return JSONResponse({"error": "task is required"}, status_code=400)
        sample_filter = body.get("filter", "all")
        if sample_filter not in REVIEW_FILTERS:
            return JSONResponse({"error": f"filter must be one of {REVIEW_FILTERS}"}, status_code=400)
        payload = await asyncio.to_thread(
            review.review_run_samples,
            record.get("results_path"),
            (record.get("model") or {}).get("name"),
            task,
            sample_filter,
            _parse_review_n(body.get("n")),
            config.review_model,
        )
        return JSONResponse(payload.model_dump(mode="json"))

    @router.get("/runs/{run_id}/group")
    async def api_run_group(request: Request) -> JSONResponse:
        run_id = request.path_params["run_id"]
        record = await asyncio.to_thread(store.get_record, run_id)
        if record is None:
            return JSONResponse({"error": "unknown run_id"}, status_code=404)
        group_id = record.get("group_id")
        siblings = await asyncio.to_thread(store.group_siblings, group_id, run_id) if group_id else []
        return JSONResponse({"group_id": group_id, "siblings": siblings})

    @router.get("/groups")
    async def api_groups(request: Request) -> JSONResponse:
        params = request.query_params
        filters = replace(CatalogFilters.from_query(params), query="", group=None)
        limit = _catalog_limit(params.get("limit"), DEFAULT_LEGACY_LIST_LIMIT)
        groups = await asyncio.to_thread(store.launches_with_members, filters, limit)
        return JSONResponse(groups)

    return router


def _selection(params: Mapping[str, str]) -> SelectionRequest:
    """Return the panel selection requested by panel or comparison query parameters."""
    return panel_request(
        benchmarks=_parse_names(params.get("benchmarks")),
        cohort=params.get("cohort") or ALL_COHORTS,
        completeness=Completeness.COMPLETE_PANEL if _parse_flag(params.get("complete")) else Completeness.ANY,
        min_coverage=_parse_coverage(params.get("min_coverage")),
        min_benchmark_coverage=_parse_coverage(params.get("min_benchmark_coverage"), "min_benchmark_coverage"),
        filters={facet: value for facet in RUN_FACETS if (value := params.get(facet))},
        model_query=params.get("model") or None,
        include_flagged=_parse_flag(params.get("include_flagged")),
    )


def _analysis_router(store: RecordStore) -> APIRouter:
    router = APIRouter()

    @router.get("/models/{model_name}")
    async def api_model_detail(request: Request) -> JSONResponse:
        selection = panel_request(cohort=request.query_params.get("cohort") or ALL_COHORTS)
        detail = await asyncio.to_thread(store.model_detail, request.path_params["model_name"], selection)
        if detail is None:
            return JSONResponse({"error": "unknown model"}, status_code=404)
        return JSONResponse(detail)

    @router.get(
        "/panel",
        operation_id="read_panel",
        summary="Read the evaluation panel",
        description=(
            "Read benchmark results for the selected cohort, filters, coverage threshold, and aggregation policy."
        ),
        response_model=PanelResponse,
        openapi_extra=operation_extension(OperationRisk.READ),
    )
    async def api_panel(
        benchmarks: str | None = None,
        cohort: str | None = None,
        complete: str | None = None,
        min_coverage: str | None = None,
        min_benchmark_coverage: str | None = None,
        accelerator: str | None = None,
        platform: str | None = None,
        backend: str | None = None,
        mechanism: str | None = None,
        user: str | None = None,
        model: str | None = None,
        include_flagged: str | None = None,
        aggregate: str | None = None,
        include_archived: str | None = None,
    ) -> PanelResponse | JSONResponse:
        params = {
            name: value
            for name, value in {
                "benchmarks": benchmarks,
                "cohort": cohort,
                "complete": complete,
                "min_coverage": min_coverage,
                "min_benchmark_coverage": min_benchmark_coverage,
                "accelerator": accelerator,
                "platform": platform,
                "backend": backend,
                "mechanism": mechanism,
                "user": user,
                "model": model,
                "include_flagged": include_flagged,
                "aggregate": aggregate,
                "include_archived": include_archived,
            }.items()
            if value is not None
        }
        try:
            selection = _selection(params)
            aggregate_policy = _parse_aggregate(params.get("aggregate"))
        except BadRequest as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        payload = await asyncio.to_thread(
            store.panel, selection, aggregate_policy, _parse_flag(params.get("include_archived"))
        )
        return PanelResponse.model_validate(payload)

    @router.get("/comparison-models")
    async def api_comparison_models(request: Request) -> JSONResponse:
        try:
            selection = _selection(request.query_params)
        except BadRequest as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(await asyncio.to_thread(store.comparison_models, selection))

    @router.get("/compare")
    async def api_compare(request: Request) -> JSONResponse:
        params = request.query_params
        models = _parse_names(params.get("models"))
        if models is None or len(models) < 2:
            return JSONResponse({"error": "compare needs at least two models"}, status_code=400)
        if len(models) > MAX_COMPARE_MODELS:
            return JSONResponse({"error": f"compare takes at most {MAX_COMPARE_MODELS} models"}, status_code=400)
        try:
            selection = _selection(params)
        except BadRequest as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        payload = await asyncio.to_thread(store.comparison, selection, models)
        return JSONResponse(payload)

    @router.get(
        "/history",
        operation_id="read_history",
        summary="Read evaluation history",
        description="Read the score history for one model and evaluation task.",
        response_model=HistoryResponse,
        openapi_extra=operation_extension(OperationRisk.READ),
    )
    async def api_history(model: str, task: str, cohort: str = ALL_COHORTS) -> HistoryResponse | JSONResponse:
        if not model or not task:
            return JSONResponse({"error": "model and task are required"}, status_code=400)
        points = await asyncio.to_thread(store.history, model, task, panel_request(cohort=cohort or ALL_COHORTS))
        return HistoryResponse(model=model, task=task, points=points)

    @router.get("/meta")
    async def api_meta() -> JSONResponse:
        meta = await asyncio.to_thread(store.meta)
        meta["current_user"] = _current_user()
        meta["store"] = store.backend
        return JSONResponse(meta)

    return router


def _control_router(
    store: RecordStore,
    ingestor: IngestorLike,
    trigger_ingest: Callable[[], str] | None,
) -> APIRouter:
    router = APIRouter()

    @router.post("/models/{model_name}/archive")
    async def api_model_archive(request: Request) -> JSONResponse:
        model_name = request.path_params["model_name"]
        body = await request.json()
        archived = bool(body.get("archived", True))
        await asyncio.to_thread(store.set_model_archived, model_name, archived, _current_user())
        return JSONResponse({"model_name": model_name, "archived": archived})

    @router.get("/status")
    async def api_status() -> JSONResponse:
        return JSONResponse(_status_payload(store, ingestor))

    @router.post("/refresh")
    async def api_refresh() -> JSONResponse:
        if isinstance(store, PgRecordStore):
            await asyncio.to_thread(store.reload_if_changed)
            if trigger_ingest is None:
                return JSONResponse({"detail": "scheduled ingest job is not configured"}, status_code=503)
            operation = await asyncio.to_thread(trigger_ingest)
            return JSONResponse({"operation": operation, **_status_payload(store, ingestor)}, status_code=202)
        await ingestor.run_once()
        return JSONResponse(_status_payload(store, ingestor))

    return router


def _reports_router(engine: Engine | None) -> APIRouter:
    """Playground report list and detail; the local store has no database to serve them from."""
    router = APIRouter()
    unavailable = JSONResponse({"detail": "playground reports require the postgres store"}, status_code=503)

    @router.get("/playground-reports")
    async def api_reports() -> JSONResponse:
        if engine is None:
            return unavailable
        return JSONResponse(await asyncio.to_thread(playground_reports.fetch_report_summaries, engine))

    @router.get("/playground-reports/{report_id}")
    async def api_report(report_id: str) -> JSONResponse:
        if engine is None:
            return unavailable
        report = await asyncio.to_thread(playground_reports.fetch_report, engine, report_id)
        if report is None:
            return JSONResponse({"detail": "unknown report_id"}, status_code=404)
        return JSONResponse(report)

    return router


def build_api(
    store: RecordStore,
    gateway: ClusterGatewayLike,
    config: EvaldashConfig,
    trigger_ingest: Callable[[], str] | None = None,
) -> RegisteredApi:
    """Build the JSON API over a store, the cluster gateway, and the resolved configuration.

    ``config.prefixes`` are the record roots local ingest or the PostgreSQL job scans. An empty tuple
    disables ingestion entirely for a store populated out of band, as some tests do.
    """
    ingestor, local_loop = _ingestor_and_loop(store, config)
    api = FastAPI(title="evaldash", docs_url=None, redoc_url=None, openapi_url=None)
    api.include_router(_catalog_router(store))
    api.include_router(_run_router(store, gateway, config))
    api.include_router(_analysis_router(store))
    api.include_router(_control_router(store, ingestor, trigger_ingest))
    api.include_router(_reports_router(store.engine if isinstance(store, PgRecordStore) else None))
    mounted_api: ASGIApp = api if local_loop is None else ApiWithBackgroundLoops(api, (local_loop,))
    return registered_api(api, mounted_app=mounted_api)


def create_api(services: Services) -> RegisteredApi:
    """The kernel's entry point for the JSON API mounted at ``/evaldash/api/``.

    Configuration is resolved from the environment once, here. Nothing in this path writes to the
    database: package release has already applied the schema before selecting this revision.
    """
    config = EvaldashConfig.from_env(os.environ)
    gateway: ClusterGatewayLike
    if config.store is StoreMode.LOCAL:
        # Local mode reads records straight from RECORDS_PREFIXES and never reaches the cluster or
        # the CoreWeave object store, so skip the CW S3 credential setup and the live gateway.
        gateway = NullClusterGateway()
    else:
        # Production only: the live gateway pulls in the iris/finelog connect clients, which local
        # mode neither has nor needs. Import it lazily so local dev runs without those deps.
        from .cluster import ClusterGateway  # noqa: PLC0415

        configure_coreweave_s3()
        gateway = ClusterGateway.from_env()
    trigger_ingest: Callable[[], str] | None = None
    if config.k8s_cronjob:
        trigger_ingest = functools.partial(trigger_k8s_cronjob, config.k8s_cronjob)
    elif config.ingest_job:
        trigger_ingest = functools.partial(trigger_cloud_run_job, config.ingest_job)
    return build_api(create_store(services, config), gateway, config, trigger_ingest)


def migrate(connection: Connection) -> None:
    """Apply schema changes within the locked package release transaction."""
    apply_migrations(connection)
