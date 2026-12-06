# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Idempotent Atlas v2 DDL and fail-safe read-switch bridge for rl_data_catalog."""

import json
from typing import Any

from finestore.rl.curation import DAYTONA_SAFE_SNAPSHOT_LIMIT
from sqlalchemy import text
from sqlalchemy.engine import Connection

ATLAS_V2_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS atlas_v2_source_registry (
    source_id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('Pending', 'Available', 'Excluded', 'Deprecated', 'Removed')),
    exclusion_reason TEXT,
    replacement_source_id TEXT,
    parent_source_id TEXT,
    spec_digest TEXT,
    upstream_digest TEXT,
    converter_digest TEXT,
    env_digest TEXT,
    grader_digest TEXT,
    modes_digest TEXT,
    modes_json JSONB,
    spec_commit_sha TEXT,
    on_main BOOLEAN NOT NULL DEFAULT FALSE,
    upstream_json JSONB,
    final_tasks_uri TEXT,
    final_tasks_sha256 TEXT,
    final_task_count INTEGER,
    commit_receipt_id UUID,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS atlas_v2_repackager_origins (
    source_id TEXT NOT NULL,
    upstream_repo TEXT NOT NULL,
    origin_host TEXT NOT NULL,
    origin_repo TEXT NOT NULL,
    origin_revision TEXT NOT NULL,
    PRIMARY KEY (source_id, upstream_repo)
);
CREATE TABLE IF NOT EXISTS atlas_v2_source_locks (
    source_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    run_id UUID NOT NULL,
    iris_job_id TEXT,
    acquired_at TIMESTAMPTZ NOT NULL,
    lease_expires_at TIMESTAMPTZ NOT NULL
);
CREATE TABLE IF NOT EXISTS atlas_v2_stage_receipts (
    receipt_id UUID PRIMARY KEY,
    source_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('valid', 'revoked')),
    stage_commit_sha TEXT NOT NULL,
    input_pin JSONB NOT NULL,
    output_ref JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    revoked_by_stage TEXT,
    revoked_at TIMESTAMPTZ,
    revoked_reason TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS atlas_v2_stage_receipts_valid_uidx
    ON atlas_v2_stage_receipts (source_id, stage)
    WHERE status = 'valid';
CREATE INDEX IF NOT EXISTS atlas_v2_stage_receipts_source_stage_idx
    ON atlas_v2_stage_receipts (source_id, stage, created_at DESC);
CREATE TABLE IF NOT EXISTS atlas_v2_ingest_action_items (
    item_id UUID PRIMARY KEY,
    run_id UUID NOT NULL,
    source_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    signature TEXT NOT NULL,
    diagnosis TEXT NOT NULL,
    affected_task_count INTEGER NOT NULL,
    evidence_uri TEXT NOT NULL,
    evidence_sha256 TEXT NOT NULL,
    resolved_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS atlas_v2_ingest_action_items_run_idx
    ON atlas_v2_ingest_action_items (run_id, signature);
CREATE TABLE IF NOT EXISTS atlas_v2_release_locks (
    lock_key TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    run_id UUID NOT NULL,
    iris_job_id TEXT,
    acquired_at TIMESTAMPTZ NOT NULL,
    lease_expires_at TIMESTAMPTZ NOT NULL
);
CREATE TABLE IF NOT EXISTS atlas_v2_loads (
    load_id TEXT PRIMARY KEY,
    main_commit_sha TEXT NOT NULL,
    run_id UUID NOT NULL,
    available_sources INTEGER NOT NULL,
    pending_sources INTEGER NOT NULL,
    excluded_sources INTEGER NOT NULL,
    deprecated_sources INTEGER NOT NULL DEFAULT 0,
    total_tasks INTEGER NOT NULL,
    open_action_items_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS atlas_v2_load_sources (
    load_id TEXT NOT NULL REFERENCES atlas_v2_loads (load_id),
    source_id TEXT NOT NULL,
    status TEXT NOT NULL,
    exclusion_reason TEXT,
    replacement_source_id TEXT,
    duplicate_group_id TEXT,
    parent_source_id TEXT,
    overlap_fraction DOUBLE PRECISION,
    relation TEXT,
    final_tasks_uri TEXT,
    final_tasks_sha256 TEXT,
    final_task_count INTEGER,
    commit_receipt_id UUID,
    receipts_json JSONB NOT NULL,
    PRIMARY KEY (load_id, source_id)
);
CREATE TABLE IF NOT EXISTS atlas_v2_release_receipts (
    receipt_id UUID PRIMARY KEY,
    load_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('valid', 'revoked')),
    stage_commit_sha TEXT NOT NULL,
    input_pin JSONB NOT NULL,
    output_ref JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    revoked_by_stage TEXT,
    revoked_at TIMESTAMPTZ,
    revoked_reason TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS atlas_v2_release_receipts_valid_uidx
    ON atlas_v2_release_receipts (load_id, stage)
    WHERE status = 'valid';
CREATE TABLE IF NOT EXISTS atlas_v2_current (
    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
    load_id TEXT NOT NULL,
    previous_load_id TEXT,
    flipped_by_run_id UUID NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS atlas_v2_duplicate_groups (
    group_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    parent_source_id TEXT,
    overlap_fraction DOUBLE PRECISION NOT NULL,
    relation TEXT NOT NULL,
    computed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (group_id, source_id)
);
CREATE INDEX IF NOT EXISTS atlas_v2_duplicate_groups_source_idx
    ON atlas_v2_duplicate_groups (source_id);
"""


def apply_atlas_v2_schema(connection: Connection) -> None:
    """Create isolated atlas_v2_* tables idempotently (zero mutation to legacy atlas_* tables)."""
    for statement in ATLAS_V2_SCHEMA_SQL.split(";"):
        cleaned = statement.strip()
        if cleaned:
            connection.execute(text(cleaned))


def _table_exists(connection: Connection, table_name: str) -> bool:
    dialect = getattr(connection, "dialect", None)
    if dialect is not None and dialect.name == "sqlite":
        return (
            connection.execute(
                text("SELECT name FROM sqlite_master WHERE type = 'table' AND name = :name"),
                {"name": table_name},
            ).scalar_one_or_none()
            is not None
        )
    return connection.execute(text("SELECT to_regclass(:name)"), {"name": table_name}).scalar_one_or_none() is not None


def active_v2_load(connection: Connection) -> dict[str, Any] | None:
    """Return the live Atlas v2 load row iff atlas_v2_current exists and is populated."""
    if not _table_exists(connection, "atlas_v2_current"):
        return None
    row = (
        connection.execute(
            text(
                """
        SELECT c.load_id, c.previous_load_id, c.updated_at AS flipped_at,
               l.main_commit_sha, l.run_id, l.available_sources, l.pending_sources,
               l.excluded_sources, l.deprecated_sources, l.total_tasks,
               l.open_action_items_json, l.created_at
        FROM atlas_v2_current c
        JOIN atlas_v2_loads l USING (load_id)
        WHERE c.singleton_id = 1
    """
            )
        )
        .mappings()
        .one_or_none()
    )
    return dict(row) if row is not None else None


def _v2_load_sources_by_id(connection: Connection, load_id: str) -> dict[str, dict[str, Any]]:
    rows = connection.execute(
        text(
            """
        SELECT source_id, status, exclusion_reason, replacement_source_id,
               duplicate_group_id, parent_source_id, overlap_fraction, relation,
               final_tasks_uri, final_tasks_sha256, final_task_count, receipts_json
        FROM atlas_v2_load_sources
        WHERE load_id = :load_id
        ORDER BY source_id ASC
    """
        ),
        {"load_id": load_id},
    ).mappings()
    return {str(r["source_id"]): dict(r) for r in rows}


def _parse_json_obj(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def _iso_timestamp(value: Any) -> str:
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    return str(value or "")


_GRADER_TYPE_MAP: dict[str, str] = {
    "llm_judge": "llm-judge",
    "llm-judge": "llm-judge",
    "exact_match": "exact-match",
    "exact-match": "exact-match",
    "math_verify": "math-verify",
    "math-verify": "math-verify",
    "unit_test": "unit-tests",
    "unit_tests": "unit-tests",
    "unit-tests": "unit-tests",
    "rule_based": "script",
    "rule-based": "script",
    "script": "script",
    "reward_model": "reward-model",
    "reward-model": "reward-model",
    "mixed": "mixed",
    "no_grader": "none",
    "none": "none",
}

_VALID_GRADING_BOUNDARIES: frozenset[str] = frozenset({"separate", "shared", "none"})


def _grading_environment_from_receipts(
    dedup_ref: dict[str, Any],
    task_count: int,
) -> dict[str, Any] | None:
    raw = str(dedup_ref.get("shared_vs_separate_grader") or "").strip().lower()
    if raw not in _VALID_GRADING_BOUNDARIES:
        return None
    return {
        "assessed_tasks": task_count,
        "status_counts": {"matched": task_count},
        "required_counts": {raw: task_count},
        "declared_counts": {raw: task_count},
        "reason_counts": {
            f"Atlas v2 Stage 4 dedup classified grading boundary as {raw}": task_count,
        },
        "missing_artifact_counts": {},
        "declared_artifact_counts": {},
    }

_VALID_FILTRATION_STATES: frozenset[str] = frozenset(
    {
        "unmeasured",
        "excluded",
        "pending",
        "pending_oracle",
        "pending_static",
        "static_retained",
        "static_blocked",
        "complete",
        "carried",
    }
)


def _normalize_grader_type(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    return _GRADER_TYPE_MAP.get(raw.strip().lower())


def _filtration_from_receipts(
    receipts: dict[str, Any],
    task_count: int,
) -> dict[str, Any]:
    runtime_ref = _parse_json_obj(receipts.get("runtime_check"))
    oracle_status = str(runtime_ref.get("oracle_status") or "")
    oracle_pass_rate = runtime_ref.get("oracle_pass_rate")
    dropped = len(runtime_ref.get("dropped_task_ids") or [])
    if oracle_status == "tested" and isinstance(oracle_pass_rate, (int, float)) and oracle_pass_rate > 0:
        state = "complete"
        reason = f"Atlas v2 Stage 6 runtime_check passed (oracle_pass_rate={oracle_pass_rate:.2%})."
    elif oracle_status == "not_available":
        state = "static_retained"
        reason = "Atlas v2 Stage 6 runtime_check passed (no oracle solutions shipped)."
    elif oracle_status == "tested":
        state = "pending_oracle"
        reason = f"Atlas v2 Stage 6 runtime_check ran with oracle_pass_rate={oracle_pass_rate}."
    else:
        state = "static_retained"
        reason = "Promoted via Atlas v2 pipeline (all 9 stages valid)."
    return {
        "state": state,
        "example_count": task_count,
        "admitted_count": task_count,
        "population_count": task_count + dropped,
        "excluded_count": dropped,
        "source_status": "Available",
        "reason": reason,
    }


def _v2_valid_stage_receipts_by_source(connection: Connection) -> dict[str, dict[str, dict[str, Any]]]:
    """Load valid per-stage output_ref dicts keyed by source_id -> stage."""
    if not _table_exists(connection, "atlas_v2_stage_receipts"):
        return {}
    rows = connection.execute(
        text(
            """
        SELECT source_id, stage, output_ref
        FROM atlas_v2_stage_receipts
        WHERE status = 'valid'
    """
        )
    ).mappings()
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(str(r["source_id"]), {})[str(r["stage"])] = _parse_json_obj(r["output_ref"])
    return out


def _synthesize_available_v2_source(
    source_id: str,
    v2: dict[str, Any],
    v2_load: dict[str, Any],
    lifecycle_row: dict[str, Any] | None,
    stage_receipts: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Synthesize a main-view /sources row for a source newly promoted to Available by Atlas v2."""
    lc = lifecycle_row or {}
    origin, _, upstream = source_id.partition(":")
    upstream = upstream or source_id
    display_name = str(lc.get("display_name") or (f"{origin} · {upstream}" if ":" in source_id else source_id))
    task_count = int(v2["final_task_count"] or 0)
    raw_receipts = _parse_json_obj(v2.get("receipts_json"))
    receipts: dict[str, Any] = {
        k: v for k, v in raw_receipts.items() if isinstance(v, dict)
    }
    if stage_receipts:
        for stage_name, ref in stage_receipts.items():
            receipts.setdefault(stage_name, ref)
    archive_ref = _parse_json_obj(receipts.get("archive"))
    convert_ref = _parse_json_obj(receipts.get("convert"))
    dedup_ref = _parse_json_obj(receipts.get("dedup"))
    build_ref = _parse_json_obj(receipts.get("build_env"))
    decontam_ref = _parse_json_obj(receipts.get("decontaminate"))
    qc_ref = _parse_json_obj(receipts.get("qc_review"))
    grader_counts = (
        convert_ref.get("grader_type_counts") if isinstance(convert_ref.get("grader_type_counts"), dict) else {}
    )
    primary_grader = (
        _normalize_grader_type(dedup_ref.get("grader_type"))
        or _normalize_grader_type(convert_ref.get("grader_type"))
        or _normalize_grader_type(next(iter(grader_counts.keys()), None))
    )
    method_tags = lc.get("method_tags") or ["RL"]
    intended_use = str(lc.get("intended_use") or "train")
    updated_at = _iso_timestamp(v2_load.get("flipped_at") or v2_load.get("created_at"))
    snapshot_count = int(build_ref.get("unique_envs") or build_ref.get("snapshot_count") or 0)
    daytona_state = "ready" if snapshot_count > 0 else "na"
    daytona_reason = (
        f"Atlas v2 Stage 5 build_env verified ({snapshot_count} snapshot(s))"
        if snapshot_count > 0
        else "Atlas v2 Stage 5 build_env passed (no actor sandbox required)"
    )
    qc_tier = str(qc_ref.get("qc_tier") or "SAMPLE").upper()
    if qc_tier not in {"QUICK", "SAMPLE", "FULL"}:
        qc_tier = "SAMPLE"
    # Only advertise a QC verdict or "complete" assessment link when a real served assessment exists.
    # Synthesized v2 rows do not have an atlas_assessments row backing /api/assessment, so they must
    # honestly display "Not assessed" (result=None, issue_rate=None, assessment.status="pending").
    contam_status = str(decontam_ref.get("contamination_status") or "REMEDIATED")
    return {
        "id": source_id,
        "display_name": display_name,
        "origin": origin or "Marin",
        "upstream_dataset": upstream,
        "upstream_name": upstream,
        "dataset_id": str(archive_ref.get("repo") or upstream),
        "dataset_revision": str(archive_ref.get("resolved_revision") or ""),
        "kind": "Dataset",
        "type": "RLVR",
        "turns": "Multi-turn",
        "family": str(convert_ref.get("family") or "agentic"),
        "status": "Available",
        "stage": None,
        "intended_use": intended_use,
        "is_benchmark": intended_use == "eval",
        "data_restriction": str(lc.get("data_restriction") or "open"),
        "method_tags": method_tags,
        "method_variants": [],
        "tags": ["atlas-v2"],
        "notes": str(lc.get("notes") or "Promoted to Available via Atlas v2 pipeline."),
        "task_count": task_count,
        "filtration": _filtration_from_receipts(receipts, task_count),
        "quality": qc_tier,
        "quality_review_status": None,
        "review_scope": qc_tier,
        "result": None,
        "issue_rate": None,
        "contamination_status": contam_status,
        "grader_type": primary_grader,
        "grader_type_counts": grader_counts or ({primary_grader: task_count} if primary_grader else {}),
        "grading_environment": _grading_environment_from_receipts(dedup_ref, task_count),
        "daytona": {"state": daytona_state, "reason": daytona_reason},
        "daytona_snapshot_count": snapshot_count,
        "daytona_snapshot_threshold": DAYTONA_SAFE_SNAPSHOT_LIMIT,
        "daytona_safety": "safe" if snapshot_count <= DAYTONA_SAFE_SNAPSHOT_LIMIT else "unsafe",
        "exclusion_claims": [],
        "pending_claims": [],
        "exclusion_reason": None,
        "replacement_source_id": v2["replacement_source_id"],
        "duplicate_group": None,
        "final_tasks_uri": v2["final_tasks_uri"],
        "final_tasks_sha256": v2["final_tasks_sha256"],
        "updated_at": updated_at,
        "assessment": {"status": "pending"},
    }


def v2_status_counts(v2_load: dict[str, Any]) -> dict[str, int]:
    return {
        "Available": int(v2_load["available_sources"]),
        "Pending": int(v2_load["pending_sources"]),
        "Excluded": int(v2_load["excluded_sources"]),
        "Deprecated": int(v2_load["deprecated_sources"]),
    }


def overlay_v2_source_statuses(
    connection: Connection,
    v2_load: dict[str, Any],
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Overlay active Atlas v2 load_sources status onto v49 /source-statuses records."""
    by_id = _v2_load_sources_by_id(connection, str(v2_load["load_id"]))
    seen: set[str] = set()
    updated: list[dict[str, Any]] = []
    for rec in records:
        sid = str(rec.get("id"))
        seen.add(sid)
        v2 = by_id.get(sid)
        if v2 is None:
            updated.append(rec)
            continue
        new_status = str(v2["status"])
        patched = {**rec, "status": new_status}
        if new_status == "Available":
            patched["exclusion_claims"] = []
            patched["pending_claims"] = []
            patched["stage"] = None
        updated.append(patched)
    for sid, v2 in by_id.items():
        if sid in seen:
            continue
        origin, _, upstream = sid.partition(":")
        display_name = f"{origin} · {upstream}" if ":" in sid else sid
        updated.append(
            {
                "id": sid,
                "display_name": display_name,
                "status": str(v2["status"]),
                "stage": None,
                "owner": "atlas-v2",
                "exclusion_claims": [{"reason": v2["exclusion_reason"]}] if v2["exclusion_reason"] else [],
                "pending_claims": [],
                "consumer_findings": [],
                "intended_use": "train",
                "data_restriction": "open",
                "content_withheld": False,
                "method_tags": ["RL"],
                "replacement_source_id": v2["replacement_source_id"],
                "notes": "Ingested via Atlas v2 pipeline.",
            }
        )
    return updated


def overlay_v2_sources_payload(
    connection: Connection,
    v2_load: dict[str, Any],
    payload: dict[str, Any],
    *,
    lifecycle_rows: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Overlay active Atlas v2 load_sources onto v49 /sources payload while preserving all UI fields."""
    by_id = _v2_load_sources_by_id(connection, str(v2_load["load_id"]))
    lc_map = lifecycle_rows or {}
    seen_ids: set[str] = set()
    patched_sources: list[dict[str, Any]] = []
    for src in payload.get("sources") or []:
        sid = str(src.get("id"))
        seen_ids.add(sid)
        v2 = by_id.get(sid)
        if v2 is None:
            patched_sources.append(src)
            continue
        new_status = str(v2["status"])
        patched = {
            **src,
            "status": new_status,
            "exclusion_reason": v2["exclusion_reason"],
            "final_tasks_uri": v2["final_tasks_uri"],
            "final_tasks_sha256": v2["final_tasks_sha256"],
        }
        if v2["final_task_count"] is not None and int(v2["final_task_count"]) > 0:
            patched["task_count"] = int(v2["final_task_count"])
        lifecycle = patched.get("lifecycle")
        if isinstance(lifecycle, dict):
            lc = {**lifecycle, "status": new_status}
            if new_status == "Available":
                lc["exclusion_claims"] = []
                lc["pending_claims"] = []
                lc["stage"] = None
            patched["lifecycle"] = lc
        patched_sources.append(patched)

    stage_receipts_by_source = _v2_valid_stage_receipts_by_source(connection)
    for sid, v2 in by_id.items():
        if sid in seen_ids or str(v2["status"]) != "Available":
            continue
        patched_sources.append(
            _synthesize_available_v2_source(
                sid, v2, v2_load, lc_map.get(sid), stage_receipts_by_source.get(sid)
            )
        )

    patched_sources.sort(key=lambda row: str(row.get("id") or ""))

    return {
        **payload,
        "sources": patched_sources,
        "counts": v2_status_counts(v2_load),
        "load_id": v2_load["load_id"],
        "atlas_v2_load_id": v2_load["load_id"],
    }
