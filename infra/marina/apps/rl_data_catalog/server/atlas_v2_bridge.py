# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Idempotent Atlas v2 DDL and fail-safe read-switch bridge for rl_data_catalog."""

import json
from dataclasses import dataclass
from typing import Any

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from ._finestore_compat.curation import DAYTONA_SAFE_SNAPSHOT_LIMIT, SourceUse
from ._finestore_compat.status_taxonomy import USABLE_SOURCE_STATUSES, SourceStatus
from ._qc_contract_compat import (
    AssessmentJudgeSpec,
    qc_record_findings,
    require_complete_qc_record,
    require_qc_judge_spec,
)
from .quality import SAMPLE_MAX_MISSING_FRACTION
from .sft_ledger import ADMITTED_REASON, EXCLUDED_REASON, PENDING_REASON, sft_source_response, sft_source_row

_SFT_REASON_BY_STATUS = {"Available": ADMITTED_REASON, "Excluded": EXCLUDED_REASON, "Pending": PENDING_REASON}

ATLAS_V2_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS atlas_v2_source_registry (
    source_id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (
        status IN ('Pending', 'Available', 'Drifted', 'Excluded', 'Deprecated', 'Removed')
    ),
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
    drift_json JSONB,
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
    drifted_sources INTEGER NOT NULL DEFAULT 0,
    total_tasks INTEGER NOT NULL,
    open_action_items_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    sft_inventory_sha256 TEXT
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
    drift_json JSONB,
    intended_use TEXT,
    declared_tags_json JSONB,
    declaration JSONB,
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
               l.excluded_sources, l.deprecated_sources, l.drifted_sources, l.total_tasks,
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
               final_tasks_uri, final_tasks_sha256, final_task_count, receipts_json, drift_json,
               intended_use, declared_tags_json, declaration
        FROM atlas_v2_load_sources
        WHERE load_id = :load_id
        ORDER BY source_id ASC
    """
        ),
        {"load_id": load_id},
    ).mappings()
    return {str(r["source_id"]): dict(r) for r in rows}


def _v2_source_parents(connection: Connection) -> dict[str, str | None]:
    """The top-level/subset hierarchy from the Atlas v2 source registry.

    The registry is the ground truth the Curriculum and Status views use: an
    Available source is top-level when ``parent_source_id`` is null. The load
    rows keep their own snapshot-time parent link, which can disagree, so every
    served source carries the registry's answer.
    """
    if not _table_exists(connection, "atlas_v2_source_registry"):
        return {}
    rows = connection.execute(text("SELECT source_id, parent_source_id FROM atlas_v2_source_registry")).mappings()
    return {str(row["source_id"]): str(row["parent_source_id"]) if row["parent_source_id"] else None for row in rows}


def _parse_upstream_pin(raw: Any) -> tuple[str, str] | None:
    """Extract a ``(repo, revision)`` pair from ``atlas_v2_source_registry.upstream_json``."""
    obj = _parse_json_obj(raw)
    if not obj:
        return None
    repo = str(obj.get("repo") or "").strip()
    revision = str(obj.get("revision") or "").strip()
    prefix = "https://huggingface.co/datasets/"
    if repo.startswith(prefix) and "/tree/" in repo:
        rest = repo[len(prefix) :]
        repo_part, _, rev_part = rest.partition("/tree/")
        repo = repo_part.strip("/")
        revision = revision or rev_part.strip("/")
    if not repo or not revision:
        return None
    return repo, revision


def _v2_source_pins(connection: Connection) -> dict[str, tuple[str, str]]:
    """Committed ``(repo, revision)`` pins from ``atlas_v2_source_registry``."""
    if not _table_exists(connection, "atlas_v2_source_registry"):
        return {}
    rows = connection.execute(text("SELECT source_id, upstream_json FROM atlas_v2_source_registry")).mappings()
    pins: dict[str, tuple[str, str]] = {}
    for row in rows:
        pin = _parse_upstream_pin(row.get("upstream_json"))
        if pin is not None:
            pins[str(row["source_id"])] = pin
    return pins


_USABLE_STATUS_VALUES: frozenset[str] = frozenset(status.value for status in USABLE_SOURCE_STATUSES)

ATLAS_V2_TAG = "atlas-v2"
"""The provenance tag Atlas v2 derives for every source it publishes."""

_DECLARED_USE_VALUES: frozenset[str] = frozenset({SourceUse.TRAIN.value, SourceUse.EVAL.value})
"""The uses a catalog declaration can state; the bridge serves no other value."""


def _drift_metadata(v2: dict[str, Any]) -> dict[str, Any] | None:
    """Typed drift metadata for /api/source-statuses: enums, digests, and commit only."""
    drift = _parse_json_obj(v2.get("drift_json"))
    if not drift:
        return None
    return {
        "entry_stage": str(drift.get("entry_stage") or ""),
        "changed_components": [str(component) for component in drift.get("changed_components") or []],
        "old_digests": drift.get("old_digests"),
        "new_digests": drift.get("new_digests"),
        "spec_commit_sha": str(drift.get("spec_commit_sha") or ""),
        "detected_at": str(drift.get("detected_at") or ""),
    }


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


def _declaration_object(raw: Any) -> dict[str, Any] | None:
    """The served declaration a frozen load row carries, when it carries one."""
    parsed = _parse_json_obj(raw)
    return parsed or None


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
    source_status: str,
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
        "source_status": source_status,
        "reason": reason,
    }


def _v2_frozen_stage_receipts_by_source(
    connection: Connection,
    by_id: dict[str, dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Load per-stage output_ref dicts pinned by exact receipt_id in atlas_v2_load_sources.receipts_json.

    Never filters by status='valid' so revoking a source during a later re-ingest cannot mutate a live release.
    """
    if not _table_exists(connection, "atlas_v2_stage_receipts"):
        return {}
    wanted: dict[str, tuple[str, str]] = {}
    for sid, v2 in by_id.items():
        rmap = _parse_json_obj(v2.get("receipts_json"))
        for stage_name, val in rmap.items():
            if isinstance(val, str) and val.strip():
                wanted[val.strip()] = (sid, stage_name)
    if not wanted:
        return {}
    rows = connection.execute(
        text(
            """
        SELECT receipt_id, source_id, stage, output_ref
        FROM atlas_v2_stage_receipts
        WHERE receipt_id IN :receipt_ids
    """
        ).bindparams(bindparam("receipt_ids", expanding=True)),
        {"receipt_ids": sorted(wanted.keys())},
    ).mappings()
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        rid = str(r["receipt_id"])
        sid, stage_name = wanted.get(rid, (str(r["source_id"]), str(r["stage"])))
        out.setdefault(sid, {})[stage_name] = _parse_json_obj(r["output_ref"])
    return out


def duplicate_group_counts(connection: Connection) -> dict[str, int]:
    """Count the sources the catalog folds and the groups that hold them."""
    if not _table_exists(connection, "atlas_v2_duplicate_groups"):
        return {"collapsed_sources": 0, "duplicate_groups": 0}
    row = (
        connection.execute(
            text(
                """
        SELECT SUM(CASE WHEN parent_source_id IS NOT NULL THEN 1 ELSE 0 END) AS collapsed,
               COUNT(DISTINCT group_id) AS groups
        FROM atlas_v2_duplicate_groups
    """
            )
        )
        .mappings()
        .one()
    )
    return {"collapsed_sources": int(row["collapsed"] or 0), "duplicate_groups": int(row["groups"] or 0)}


def _v2_duplicate_groups(connection: Connection) -> dict[str, dict[str, Any]]:
    """Build UI-compatible duplicate_group objects from atlas_v2_duplicate_groups."""
    if not _table_exists(connection, "atlas_v2_duplicate_groups"):
        return {}
    rows = connection.execute(
        text(
            """
        SELECT group_id, source_id, parent_source_id, overlap_fraction, relation
        FROM atlas_v2_duplicate_groups
        ORDER BY group_id ASC, source_id ASC
    """
        )
    ).mappings()
    by_group: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_group.setdefault(str(r["group_id"]), []).append(dict(r))
    out: dict[str, dict[str, Any]] = {}
    for gid, members in by_group.items():
        if len(members) < 2:
            continue
        canonical = next(
            (str(m["parent_source_id"]) for m in members if m.get("parent_source_id")),
            str(members[0]["source_id"]),
        )
        ui_members = [
            {
                "source_id": str(m["source_id"]),
                "overlap_with_canonical": float(m["overlap_fraction"] or 0.0),
                "relation": str(m["relation"] or "duplicate"),
            }
            for m in members
        ]
        group_obj = {
            "group_id": gid,
            "canonical_source_id": canonical,
            "members": ui_members,
        }
        for m in members:
            out[str(m["source_id"])] = group_obj
    return out


def _canonical_qc_verdict_and_rate(
    qc_ref: dict[str, Any],
) -> tuple[str | None, float | None, dict[str, int]]:
    """Compute canonical SourceQualityResult verdict & issue_rate from sample_rows or receipt scalars.

    Matches finestore.rl.curation.SourceQualityResult:
      - BAD: 2 * issues >= reviewed (>= 50%)
      - GOOD: 10 * issues <= reviewed (<= 10%)
      - SOME_ISSUES: 10% < issue_rate < 50%
    """
    counts = {"good": 0, "some_issues": 0, "bad": 0, "unknown": 0}
    sample_rows = qc_ref.get("sample_rows")
    if isinstance(sample_rows, list) and sample_rows:
        for row in sample_rows:
            if not isinstance(row, dict):
                continue
            v = str(row.get("verdict") or "unknown").lower()
            if v in counts:
                counts[v] += 1
            else:
                counts["unknown"] += 1
        conclusive = counts["good"] + counts["some_issues"] + counts["bad"]
        if conclusive <= 0:
            return "UNKNOWN", None, counts
        issues = counts["some_issues"] + counts["bad"]
        issue_rate = issues / conclusive
        if 2 * issues >= conclusive:
            verdict = "BAD"
        elif 10 * issues <= conclusive:
            verdict = "GOOD"
        else:
            verdict = "SOME_ISSUES"
        return verdict, issue_rate, counts

    raw_verdict = qc_ref.get("qc_result") or qc_ref.get("verdict")
    raw_rate = qc_ref.get("issue_rate")
    verdict: str | None = None
    if isinstance(raw_verdict, str) and raw_verdict.strip():
        cand = raw_verdict.strip().upper()
        if cand in {"GOOD", "SOME_ISSUES", "BAD", "UNKNOWN"}:
            verdict = cand
    issue_rate: float | None = None
    if isinstance(raw_rate, (int, float)) and not isinstance(raw_rate, bool):
        issue_rate = float(raw_rate)
    elif isinstance(raw_rate, str):
        try:
            issue_rate = float(raw_rate)
        except ValueError:
            issue_rate = None
    raw_counts = qc_ref.get("verdict_counts")
    if isinstance(raw_counts, dict):
        for k in counts:
            val = raw_counts.get(k)
            if isinstance(val, int) and not isinstance(val, bool):
                counts[k] = val
    elif isinstance(qc_ref.get("defect_counts"), dict):
        dc = qc_ref["defect_counts"]
        for k in ("some_issues", "bad"):
            val = dc.get(k)
            if isinstance(val, int) and not isinstance(val, bool):
                counts[k] = val
        reviewed_n = qc_ref.get("reviewed")
        if isinstance(reviewed_n, int) and reviewed_n >= counts["some_issues"] + counts["bad"]:
            counts["good"] = reviewed_n - counts["some_issues"] - counts["bad"]
    if verdict is None and issue_rate is not None:
        if issue_rate >= 0.5:
            verdict = "BAD"
        elif issue_rate <= 0.1:
            verdict = "GOOD"
        else:
            verdict = "SOME_ISSUES"
    return verdict, issue_rate, counts


@dataclass(frozen=True)
class QcSummary:
    """Canonical QC scalars and coverage one qc_review receipt serves as evidence."""

    verdict: str | None
    issue_rate: float | None
    verdict_counts: dict[str, int]
    tier: str
    reviewed: int
    panel_size: int
    unavailable_count: int
    uncertain_count: int

    @property
    def issue_count(self) -> int:
        return self.verdict_counts["some_issues"] + self.verdict_counts["bad"]

    @property
    def sample_count(self) -> int:
        return self.reviewed + self.unavailable_count + self.uncertain_count

    @property
    def required(self) -> int:
        return max(self.panel_size, self.sample_count)

    @property
    def coverage_complete(self) -> bool:
        return self.reviewed >= self.required

    @property
    def provisional(self) -> bool:
        """Whether the panel is short of its required reviews beyond the SAMPLE tolerance."""
        missing = self.required - self.reviewed
        if missing <= 0:
            return False
        if self.tier != "SAMPLE":
            return True
        return missing > SAMPLE_MAX_MISSING_FRACTION * self.required


def _int_or_zero(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _receipt_reviewed(qc_ref: dict[str, Any], sample_rows: list[Any]) -> int:
    if sample_rows:
        return sum(1 for row in sample_rows if isinstance(row, dict) and row.get("status") == "reviewed")
    if _int_or_zero(qc_ref.get("reviewed")):
        return int(qc_ref["reviewed"])
    status_counts = qc_ref.get("status_counts")
    if isinstance(status_counts, dict) and _int_or_zero(status_counts.get("reviewed")):
        return int(status_counts["reviewed"])
    return 0


def _qc_summary(qc_ref: dict[str, Any]) -> QcSummary:
    """Project receipt scalars, and inline sample_rows when present, onto one QC summary."""
    verdict, receipt_issue_rate, verdict_counts = _canonical_qc_verdict_and_rate(qc_ref)
    tier = str(qc_ref.get("qc_tier") or "SAMPLE").upper()
    if tier not in {"QUICK", "SAMPLE", "FULL"}:
        tier = "SAMPLE"
    raw_rows = qc_ref.get("sample_rows")
    sample_rows = raw_rows if isinstance(raw_rows, list) else []
    panel_size = _int_or_zero(qc_ref.get("panel_size")) or _int_or_zero(qc_ref.get("sample_size")) or len(sample_rows)
    reviewed = _receipt_reviewed(qc_ref, sample_rows)
    if reviewed <= 0:
        reviewed = verdict_counts["good"] + verdict_counts["some_issues"] + verdict_counts["bad"]
    if reviewed <= 0:
        reviewed = panel_size
    conclusive = verdict_counts["good"] + verdict_counts["some_issues"] + verdict_counts["bad"]
    issue_rate = receipt_issue_rate
    if conclusive > 0 and reviewed > 0:
        # SourceQualityResult derives its rate from conclusive issue counts; keep that identity.
        issue_rate = (verdict_counts["some_issues"] + verdict_counts["bad"]) / reviewed
    return QcSummary(
        verdict=verdict,
        issue_rate=issue_rate,
        verdict_counts=verdict_counts,
        tier=tier,
        reviewed=reviewed,
        panel_size=panel_size,
        unavailable_count=_int_or_zero(qc_ref.get("unavailable_count")),
        uncertain_count=_int_or_zero(qc_ref.get("uncertain_count")),
    )


def _qc_method(summary: QcSummary, judge: AssessmentJudgeSpec) -> str:
    counts = summary.verdict_counts
    rate = "n/a" if summary.issue_rate is None else f"{summary.issue_rate:.3f}"
    return (
        f"Atlas v2 qc_review ({judge.name}, {judge.spec.model}, {summary.tier}): "
        f"{counts['good']} good, {counts['some_issues']} some_issues, {counts['bad']} bad, "
        f"{counts['unknown']} unknown (issue_rate={rate})."
    )


def _qc_projection(qc_ref: dict[str, Any], *, source_id: str) -> dict[str, Any] | None:
    """Serve every QC field the Atlas UI reads from one frozen qc_review receipt.

    The receipt's panel may be summarized only by scalars and ``panel_uri`` with no
    inline ``sample_rows``; those scalars are the same evidence the stage recorded. The
    record must carry its per-task findings and a reviewer JudgeSpec this codebase
    defines: an incomplete record stops the projection instead of serving counts alone.
    """
    summary = _qc_summary(qc_ref)
    if summary.verdict is None:
        return None
    require_complete_qc_record(qc_ref, source_id=source_id)
    judge = require_qc_judge_spec(qc_ref.get("judge_spec"), source_id=source_id)
    panel_uri = str(qc_ref.get("panel_uri") or "")
    reviewer = judge.reviewer()
    independent_qc = {
        "verdict": summary.verdict.lower(),
        "method": _qc_method(summary, judge),
        "reviewed": summary.reviewed,
        "evidence_url": panel_uri,
        "panel_currency": "current-pin",
        "reviewer": reviewer,
    }
    return {
        "quality": summary.tier,
        "review_scope": summary.tier,
        "result": summary.verdict,
        "issue_rate": summary.issue_rate,
        "quality_result": {
            "reviewed": summary.reviewed,
            "issue_count": summary.issue_count,
            "issues": qc_record_findings(qc_ref),
            "repair_recommendation": "See the sampled assessment evidence",
            "unavailable_count": summary.unavailable_count,
            "uncertain_count": summary.uncertain_count,
            "sample_count": summary.sample_count,
            "issue_rate": summary.issue_rate,
            "verdict": summary.verdict.lower(),
        },
        "review_coverage": {
            "reviewed": summary.reviewed,
            "required": summary.required,
            "coverage_complete": summary.coverage_complete,
            "provisional": summary.provisional,
            "uncertain": summary.uncertain_count,
            "unavailable": summary.unavailable_count,
            "finalization": None,
            "waiver": None,
        },
        "review_completeness": {
            "reviewed": summary.reviewed,
            "required": summary.required,
            "coverage_complete": summary.coverage_complete,
            "provisional": summary.provisional,
        },
        "result_provisional": summary.provisional,
        "independent_qc": independent_qc,
        "assessment": {"status": "complete"},
    }


QC_RECEIPT_FIELDS: tuple[str, ...] = (
    "quality",
    "review_scope",
    "result",
    "issue_rate",
    "quality_result",
    "review_coverage",
    "review_completeness",
    "result_provisional",
    "independent_qc",
)
"""The QC fields one frozen ``qc_review`` receipt owns on a served source row."""


def overlay_qc_fields(row: dict[str, Any], qc_ref: dict[str, Any], *, source_id: str) -> None:
    """Serve a source row's QC fields from its frozen ``qc_review`` receipt.

    The receipt is the source's current review evidence, so it replaces what a legacy
    catalog row recorded before the receipt existed: a stale verdict, a counts-only
    summary or a reviewer label with no spec never outranks the frozen record. Keys the
    row owns outside QC, and a legacy ``assessment`` payload, are preserved.
    """
    projection = _qc_projection(qc_ref, source_id=source_id)
    if projection is None:
        return
    for key in QC_RECEIPT_FIELDS:
        row[key] = projection[key]
    assessment = row.get("assessment")
    row["assessment"] = {**(assessment if isinstance(assessment, dict) else {}), "status": "complete"}


def v2_assessment_response(
    connection: Connection,
    v2_load: dict[str, Any],
    source_id: str,
    *,
    limit: int = 100,
    offset: int = 0,
    verdict: str | None = None,
    search: str | None = None,
) -> dict[str, Any] | None:
    """Serve /api/assessment for an Atlas v2 source whose frozen qc_review receipt has real sample_rows."""
    by_id = _v2_load_sources_by_id(connection, str(v2_load["load_id"]))
    v2 = by_id.get(source_id)
    if v2 is None:
        return None
    receipts_by_src = _v2_frozen_stage_receipts_by_source(connection, {source_id: v2})
    qc_ref = receipts_by_src.get(source_id, {}).get("qc_review") or {}
    raw_sample_rows = qc_ref.get("sample_rows")
    sample_rows = raw_sample_rows if isinstance(raw_sample_rows, list) else []
    summary = _qc_summary(qc_ref)
    if summary.verdict is None:
        return None
    if not sample_rows and not qc_ref.get("panel_uri"):
        return None
    require_complete_qc_record(qc_ref, source_id=source_id)
    judge = require_qc_judge_spec(qc_ref.get("judge_spec"), source_id=source_id)
    task_count = int(v2.get("final_task_count") or 0)
    origin, _, upstream = source_id.partition(":")
    display_name = f"{origin} · {upstream}" if ":" in source_id else source_id
    qc_tier = summary.tier
    panel_size = summary.required
    reviewed = summary.reviewed
    raw_defect_counts = qc_ref.get("defect_counts")
    defect_counts = (
        {
            str(key): value
            for key, value in raw_defect_counts.items()
            if isinstance(value, int) and not isinstance(value, bool)
        }
        if isinstance(raw_defect_counts, dict)
        else {}
    )
    verdict_counts = summary.verdict_counts
    confidence_counts = {"high": 0, "medium": 0, "low": 0, "unrecorded": 0}
    for row in sample_rows:
        if isinstance(row, dict):
            c = str(row.get("confidence") or "unrecorded").lower()
            confidence_counts[c if c in confidence_counts else "unrecorded"] += 1
    conclusive = verdict_counts["good"] + verdict_counts["some_issues"] + verdict_counts["bad"]
    good_fraction = (verdict_counts["good"] / conclusive) if conclusive > 0 else None

    filtered_items = []
    for row in sample_rows:
        if not isinstance(row, dict):
            continue
        item_verdict = str(row.get("verdict") or "unknown").lower()
        if verdict and item_verdict != verdict.lower():
            continue
        if search:
            hay = f"{row.get('task_id', '')} {row.get('explanation', '')}".lower()
            if search.lower() not in hay:
                continue
        filtered_items.append(
            {
                "task_id": str(row.get("task_id") or ""),
                "cohort": str(row.get("cohort") or "admitted"),
                "verdict": item_verdict,
                "status": str(row.get("status") or "reviewed"),
                "confidence": str(row.get("confidence") or "medium"),
                "reference_status": "not_checked",
                "defects": list(row.get("coercions") or []),
                "explanation": str(row.get("explanation") or ""),
                "evidence_ids": list(row.get("evidence_ids") or []),
            }
        )
    page_items = filtered_items[offset : offset + limit]
    examples = [
        {
            "task_id": it["task_id"],
            "verdict": it["verdict"],
            "explanation": it["explanation"],
        }
        for it in filtered_items[:10]
    ]
    return {
        "source": display_name,
        "scope": qc_tier,
        "review_completeness": {
            "required": panel_size,
            "reviewed": reviewed,
            "provisional": summary.provisional,
            "coverage_complete": summary.coverage_complete,
        },
        "review_input": {
            "panel": {
                "source_id": source_id,
                "panel_path": str(qc_ref.get("panel_uri") or ""),
                "sample_size": panel_size,
            }
        },
        "result": summary.verdict,
        "issue_rate": summary.issue_rate,
        "waiver": None,
        "finalization": None,
        "report": {
            "pipeline_key": f"atlas-v2-qc:{v2_load['load_id'][:16]}",
            "source_id": source_id,
            "scope": qc_tier.lower(),
            "model": {"model": judge.spec.model, "revision": judge.revision},
            "reviewer": judge.reviewer(),
            "rubric": judge.spec.system_prompt,
            "curation": {
                "mode": qc_tier.lower(),
                "status": "complete",
                "processed_rows": panel_size,
                "admission_counts": {"admitted": task_count, "excluded": 0},
                "verification": None,
            },
            "curation_uri": str(qc_ref.get("panel_json_uri") or qc_ref.get("panel_uri") or ""),
            "traces": [],
            "assessment": {
                "admitted": {
                    "grade": (summary.verdict or "unknown").lower(),
                    "reviewed": reviewed,
                    "sample_count": panel_size,
                    "population": task_count,
                    "verdict_counts": verdict_counts,
                    "defect_counts": defect_counts,
                    "confidence_counts": confidence_counts,
                    "good_fraction": good_fraction,
                    "grade_reason": f"Atlas v2 Stage 7 QC via {judge.name} ({judge.spec.model})",
                    "missing_evidence": summary.unavailable_count,
                    "packets_with_omissions": 0,
                    "examples": examples,
                },
                "excluded": {
                    "grade": "unknown",
                    "reviewed": 0,
                    "sample_count": 0,
                    "population": 0,
                    "verdict_counts": {"good": 0, "some_issues": 0, "bad": 0, "unknown": 0},
                    "defect_counts": {},
                    "confidence_counts": {"high": 0, "medium": 0, "low": 0, "unrecorded": 0},
                    "good_fraction": None,
                    "grade_reason": "No excluded cohort sampled",
                    "missing_evidence": 0,
                    "packets_with_omissions": 0,
                    "examples": [],
                },
            },
            "counts": {
                "item_count": len(filtered_items),
                "population": task_count,
                "reviewed": reviewed,
                "verdict_counts": verdict_counts,
                "confidence_counts": confidence_counts,
                "defect_counts": defect_counts,
            },
            "evidence": {
                "total": len(filtered_items),
                "offset": offset,
                "limit": limit,
                "items": page_items,
            },
        },
    }


def v2_source_response(
    connection: Connection,
    v2_load: dict[str, Any],
    source_id: str,
) -> dict[str, Any] | None:
    """Serve /api/source for an Atlas v2 source (used by assessment.html and source detail pages)."""
    by_id = _v2_load_sources_by_id(connection, str(v2_load["load_id"]))
    v2 = by_id.get(source_id)
    if v2 is None:
        return None
    declaration = _declaration_object(v2.get("declaration"))
    if declaration is not None:
        status = str(v2["status"])
        return sft_source_response(
            declaration,
            v2_load,
            reason=_SFT_REASON_BY_STATUS.get(status, EXCLUDED_REASON),
        )
    receipts_by_src = _v2_frozen_stage_receipts_by_source(connection, {source_id: v2})
    dup_groups = _v2_duplicate_groups(connection)
    synth = _synthesize_usable_v2_source(
        source_id,
        v2,
        v2_load,
        None,
        stage_receipts=receipts_by_src.get(source_id),
    )
    qc_ref = receipts_by_src.get(source_id, {}).get("qc_review") or {}
    sample_rows = qc_ref.get("sample_rows") if isinstance(qc_ref.get("sample_rows"), list) else []
    assessment = None
    if sample_rows:
        judge = require_qc_judge_spec(qc_ref.get("judge_spec"), source_id=source_id)
        assessment = {
            "pipeline_key": f"atlas-v2-qc:{v2_load['load_id'][:16]}",
            "scope": str(qc_ref.get("qc_tier") or "SAMPLE").lower(),
            "model": {"model": judge.spec.model, "revision": judge.revision},
            "reviewer": judge.reviewer(),
            "rubric": judge.spec.system_prompt,
            "curation_uri": str(qc_ref.get("panel_json_uri") or qc_ref.get("panel_uri") or ""),
            "traces": [],
            "sample_items": len(sample_rows),
        }
    return {
        "source_id": source_id,
        "display_name": synth["display_name"],
        "declaration": {
            "id": source_id,
            "display_name": synth["display_name"],
            "data_restriction": "open",
            "content_withheld": False,
            "intended_use": synth.get("intended_use"),
            "quality_result": synth.get("quality_result"),
            "independent_qc": synth.get("independent_qc"),
        },
        "curation": {
            "status": str(v2.get("status") or "Available"),
            "task_count": int(v2.get("final_task_count") or 0),
            "final_tasks_uri": v2.get("final_tasks_uri"),
        },
        "assessment": assessment,
        "quality": synth.get("quality"),
        "review_scope": synth.get("review_scope"),
        "review_coverage": synth.get("review_coverage"),
        "review_completeness": synth.get("review_completeness"),
        "result_provisional": synth.get("result_provisional"),
        "result": synth.get("result"),
        "issue_rate": synth.get("issue_rate"),
        "cohort_summaries": {},
        "reviews": [],
        "full_reviews": [],
        "duplicate_group": dup_groups.get(source_id),
        "duplicate_overlaps": [],
        "capabilities": None,
        "coverage": None,
        "difficulty": None,
        "counts": {
            "total": int(v2.get("final_task_count") or 0),
            "admitted": int(v2.get("final_task_count") or 0),
        },
    }


def _declared_tags(v2: dict[str, Any], lc: dict[str, Any]) -> list[str]:
    """The tags the source declaration states, plus the derived ``atlas-v2`` provenance tag.

    The frozen load row is the declaration the release promoted; a load written
    before it carried tags falls back to the catalog row it came from.
    """
    raw = v2.get("declared_tags_json")
    if isinstance(raw, str) and raw.strip():
        raw = json.loads(raw)
    tags = [str(tag) for tag in raw if tag] if isinstance(raw, list) else []
    if not tags and isinstance(lc.get("tags"), list):
        tags = [str(tag) for tag in lc["tags"] if tag]
    return sorted({*tags, ATLAS_V2_TAG})


def _served_use(v2: dict[str, Any], lc: dict[str, Any]) -> str:
    """The frozen load row's declared use, else the catalog row it was promoted from.

    The catalog has two uses, so a source that declares neither training nor
    evaluation is served as Eval: the landing page's tiles, charts, history and
    table then split one task total into Train and Eval with no third category.
    """
    for candidate in (v2.get("intended_use"), lc.get("intended_use")):
        if candidate in _DECLARED_USE_VALUES:
            return str(candidate)
    return SourceUse.EVAL.value


def _synthesize_usable_v2_source(
    source_id: str,
    v2: dict[str, Any],
    v2_load: dict[str, Any],
    lifecycle_row: dict[str, Any] | None,
    stage_receipts: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Synthesize a main-view /sources row for a usable Atlas v2 source the legacy catalog lacks.

    ``Available`` rows are served in full; a ``Drifted`` row keeps the task
    release it last committed and reports its own status and caveat.
    """
    lc = lifecycle_row or {}
    origin, _, upstream = source_id.partition(":")
    upstream = upstream or source_id
    display_name = str(lc.get("display_name") or (f"{origin} · {upstream}" if ":" in source_id else source_id))
    task_count = int(v2["final_task_count"] or 0)
    raw_receipts = _parse_json_obj(v2.get("receipts_json"))
    receipts: dict[str, Any] = {k: v for k, v in raw_receipts.items() if isinstance(v, dict)}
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
    intended_use = _served_use(v2, lc)
    tags = _declared_tags(v2, lc)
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
    qc = _qc_projection(qc_ref, source_id=source_id) if qc_ref else None

    contam_status = str(decontam_ref.get("contamination_status") or "REMEDIATED")
    lexical_contamination = None
    if decontam_ref and contam_status != "NOT MEASURED":
        contaminated_tasks = int(decontam_ref.get("contaminated_tasks") or 0)
        measured_tasks = int(decontam_ref.get("input_tasks") or task_count)
        per_bench = decontam_ref.get("per_benchmark_counts")
        matched_evals = sorted(k for k, v in per_bench.items() if v) if isinstance(per_bench, dict) else []
        lexical_contamination = {
            "contaminated_tasks": contaminated_tasks,
            "measured_tasks": measured_tasks,
            "ngram_length": int(decontam_ref.get("ngram_size") or 8),
            "matched_evals": matched_evals,
        }
    source_status = str(v2.get("status") or "Available")
    source_type = _canonical_source_type(
        raw_type=str(lc.get("type") or ""),
        intended_use=intended_use,
        family=str(convert_ref.get("family") or "agentic"),
    )
    return {
        "id": source_id,
        "display_name": display_name,
        "origin": origin or "Marin",
        "upstream_dataset": upstream,
        "upstream_name": upstream,
        "dataset_id": str(archive_ref.get("repo") or upstream),
        "dataset_revision": str(archive_ref.get("resolved_revision") or ""),
        "kind": "Dataset",
        "type": source_type,
        "turns": "Multi-turn",
        "family": str(convert_ref.get("family") or "agentic"),
        "status": source_status,
        "stage": None,
        "intended_use": intended_use,
        "is_benchmark": "benchmark" in tags,
        "data_restriction": str(lc.get("data_restriction") or "open"),
        "method_tags": method_tags,
        "method_variants": [],
        "tags": tags,
        "notes": str(lc.get("notes") or "Promoted to Available via Atlas v2 pipeline."),
        "task_count": task_count,
        "filtration": _filtration_from_receipts(receipts, task_count, source_status),
        "quality": (qc or {}).get("quality", qc_tier),
        "quality_review_status": None,
        "review_scope": (qc or {}).get("review_scope", qc_tier),
        "result": (qc or {}).get("result"),
        "issue_rate": (qc or {}).get("issue_rate"),
        "quality_result": (qc or {}).get("quality_result"),
        "review_coverage": (qc or {}).get("review_coverage"),
        "review_completeness": (qc or {}).get("review_completeness"),
        "result_provisional": (qc or {}).get("result_provisional"),
        "independent_qc": (qc or {}).get("independent_qc"),
        "contamination_status": contam_status,
        "lexical_contamination": lexical_contamination,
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
        "assessment": (qc or {}).get("assessment") or {"status": "pending"},
    }


def overlay_v2_taxonomy(connection: Connection, tables: dict[str, Any]) -> dict[str, Any]:
    """Ensure every Atlas v2 stage label and blocker/exclusion reason is typed in /api/taxonomy."""
    stages = dict(tables.get("stage") or {})
    stages.setdefault(
        "Blocked on infra fixes",
        {
            "label": "Blocked on infra fixes",
            "meaning": (
                "Stage 6 runtime checks hit an infrastructure or harness failure "
                "(UnresolvableSourceInfraBlock); Stages 1-5 receipts remain intact."
            ),
            "clears": "Fix the underlying runner/sandbox/grader infra block and re-run Stage 6.",
        },
    )
    for stage_key, stage_label in (
        ("license_check", "License check"),
        ("archive", "Archive"),
        ("convert", "Convert"),
        ("dedup", "Dedup"),
        ("build_env", "Build env"),
        ("runtime_check", "Runtime check"),
        ("qc_review", "QC review"),
        ("decontaminate", "Decontaminate"),
        ("commit_db", "Commit DB"),
    ):
        stages.setdefault(
            stage_key,
            {
                "label": stage_label,
                "meaning": f"Atlas v2 pipeline stage ({stage_key}).",
                "clears": f"Complete {stage_label} and downstream stages through commit.",
            },
        )
    reasons = dict(tables.get("reason") or {})
    pending_reasons = dict(tables.get("pending-reason") or {})
    v2_defaults = {
        "infra-block": (
            "Infra block",
            "Stage 6 runtime execution failed due to an infrastructure or harness integration error.",
            "Resolve the infra block and re-run Stage 6.",
        ),
        "measurements-pending": (
            "Measurements pending",
            "Source is awaiting Stage 6 runtime verification receipts.",
            "Complete Stage 6 runtime checks.",
        ),
        "converter-format-mismatch": (
            "Converter format mismatch",
            "Raw archive files did not match the expected converter format.",
            "Fix or add the matching converter and re-run Stage 3.",
        ),
        "empty-source": (
            "Empty source",
            "The raw archive contained zero convertible task files for the configured format.",
            "Verify the upstream dataset format/converter and re-run Stage 3.",
        ),
        "archive-integrity-failed": (
            "Archive integrity failed",
            "Upstream raw archive failed SHA-256 or archive integrity verification.",
            "Re-archive from a valid upstream revision.",
        ),
    }
    for key, (label, meaning, clears) in v2_defaults.items():
        entry_val = {"label": label, "meaning": meaning, "clears": clears, "owner": "atlas-v2", "pipeline_order": 50}
        reasons.setdefault(key, entry_val)
        pending_reasons.setdefault(key, entry_val)
    if _table_exists(connection, "atlas_v2_ingest_action_items"):
        sigs = connection.execute(
            text("SELECT DISTINCT signature FROM atlas_v2_ingest_action_items WHERE resolved_at IS NULL")
        ).scalars()
        for sig in sigs:
            sig_str = str(sig or "").strip()
            if sig_str:
                sig_entry = {
                    "label": sig_str.replace("_", " ").replace(":", " · "),
                    "meaning": f"Atlas v2 unresolved infra action item ({sig_str}).",
                    "clears": "Resolve the infra block and re-run Stage 6.",
                    "owner": "atlas-v2",
                    "pipeline_order": 60,
                }
                reasons.setdefault(sig_str, sig_entry)
                pending_reasons.setdefault(sig_str, sig_entry)
    if _table_exists(connection, "atlas_v2_load_sources"):
        excs = connection.execute(
            text("SELECT DISTINCT exclusion_reason FROM atlas_v2_load_sources WHERE exclusion_reason IS NOT NULL")
        ).scalars()
        for exc in excs:
            exc_str = str(exc or "").strip()
            if exc_str and exc_str not in reasons:
                reasons[exc_str] = {
                    "label": exc_str.replace("-", " ").replace("_", " ").capitalize(),
                    "meaning": f"Atlas v2 deterministic exclusion ({exc_str}).",
                    "clears": "Resolve the underlying stage blocker and re-ingest.",
                    "owner": "atlas-v2",
                    "pipeline_order": 50,
                }
    return {**tables, "stage": stages, "reason": reasons, "pending-reason": pending_reasons}


_LOAD_COUNT_COLUMNS: dict[SourceStatus, str] = {
    SourceStatus.AVAILABLE: "available_sources",
    SourceStatus.DRIFTED: "drifted_sources",
    SourceStatus.PENDING: "pending_sources",
    SourceStatus.EXCLUDED: "excluded_sources",
    SourceStatus.DEPRECATED: "deprecated_sources",
    SourceStatus.REMOVED: "removed_sources",
}
"""The load-row counter behind each taxonomy status; every SourceStatus maps to one."""


def v2_status_counts(v2_load: dict[str, Any]) -> dict[str, int]:
    """Count every taxonomy status from one load row, counting a status the row omits as zero.

    The status page renders one chip per ``SourceStatus`` and refuses a chip
    without an integer count, so a load written before a status existed still
    reports it as 0 instead of dropping the key.
    """
    return {status.value: int(v2_load.get(column) or 0) for status, column in _LOAD_COUNT_COLUMNS.items()}


def _v2_open_action_items_by_source(connection: Connection) -> dict[str, list[dict[str, Any]]]:
    """Load unresolved Atlas v2 ingest action items keyed by source_id (newest first)."""
    if not _table_exists(connection, "atlas_v2_ingest_action_items"):
        return {}
    rows = connection.execute(
        text(
            """
        SELECT source_id, stage, signature, diagnosis, affected_task_count, evidence_uri, evidence_sha256
        FROM atlas_v2_ingest_action_items
        WHERE resolved_at IS NULL
        ORDER BY created_at DESC
    """
        )
    ).mappings()
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(str(r["source_id"]), []).append(dict(r))
    return out


def _pending_claims_from_action_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        sig = str(item.get("signature") or "infra-block")
        diag = str(item.get("diagnosis") or "").strip()
        key = (sig, diag)
        if key in seen:
            continue
        seen.add(key)
        claims.append(
            {
                "reason": sig,
                "evidence": {
                    "uri": str(item.get("evidence_uri") or "") or None,
                    "kind": "check-output",
                    "sha256": str(item.get("evidence_sha256") or "") or None,
                    "expected": None,
                    "message": (
                        f"Blocked on infra fixes ({item.get('stage') or 'runtime_check'}): {diag}"
                        if diag
                        else f"Blocked on infra fixes ({item.get('stage') or 'runtime_check'})."
                    ),
                },
            }
        )
    return claims


def overlay_v2_source_statuses(
    connection: Connection,
    v2_load: dict[str, Any],
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Overlay active Atlas v2 load_sources status onto v49 /source-statuses records."""
    by_id = _v2_load_sources_by_id(connection, str(v2_load["load_id"]))
    parents = _v2_source_parents(connection)
    action_items_by_source = _v2_open_action_items_by_source(connection)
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
        patched = {**rec, "status": new_status, "parent_source_id": parents.get(sid)}
        if new_status in _USABLE_STATUS_VALUES:
            patched["exclusion_claims"] = []
            patched["pending_claims"] = []
            patched["stage"] = None
            if new_status == "Drifted":
                patched["drift"] = _drift_metadata(v2)
        elif new_status == "Pending":
            items = action_items_by_source.get(sid) or []
            if items:
                patched["stage"] = "Blocked on infra fixes"
                patched["pending_claims"] = _pending_claims_from_action_items(items)
            elif not patched.get("stage"):
                patched["stage"] = "Blocked on infra fixes"
        updated.append(patched)
    for sid, v2 in by_id.items():
        if sid in seen:
            continue
        origin, _, upstream = sid.partition(":")
        display_name = f"{origin} · {upstream}" if ":" in sid else sid
        new_status = str(v2["status"])
        items = action_items_by_source.get(sid) or []
        stage = (
            "Blocked on infra fixes"
            if (new_status == "Pending" and items)
            else ("Blocked on infra fixes" if new_status == "Pending" else None)
        )
        pending_claims = _pending_claims_from_action_items(items) if new_status == "Pending" else []
        updated.append(
            {
                "id": sid,
                "display_name": display_name,
                "status": new_status,
                "parent_source_id": parents.get(sid),
                "stage": stage,
                "owner": "atlas-v2",
                "exclusion_claims": [{"reason": v2["exclusion_reason"]}] if v2["exclusion_reason"] else [],
                "pending_claims": pending_claims,
                "consumer_findings": [],
                "intended_use": _served_use(v2, {}),
                "tags": _declared_tags(v2, {}),
                "data_restriction": "open",
                "content_withheld": False,
                "method_tags": ["RL"],
                "replacement_source_id": v2["replacement_source_id"],
                "notes": "Ingested via Atlas v2 pipeline.",
                "drift": _drift_metadata(v2) if new_status == "Drifted" else None,
            }
        )
    return updated


_CANONICAL_SOURCE_TYPES: frozenset[str] = frozenset({"RLVR", "SFT", "EVAL", "RLHF"})


def _canonical_source_type(
    *,
    raw_type: str | None,
    intended_use: str | None,
    family: str | None = None,
) -> str:
    """Resolve every served source to one of RLVR, SFT, EVAL, or RLHF; never blank."""
    cleaned = str(raw_type or "").strip()
    lowered = cleaned.lower()
    use = str(intended_use or "").strip().lower()
    if lowered == "sft" or str(family or "").strip().lower() == "sft":
        return "SFT"
    if lowered == "eval" or use == "eval":
        return "EVAL"
    if lowered in {"alignment", "rlhf"}:
        return "RLHF"
    if lowered in {"rlvr", "agentic", ""}:
        return "RLVR"
    if cleaned in _CANONICAL_SOURCE_TYPES:
        return cleaned
    raise ValueError(f"Unrecognized source type {raw_type!r} (intended_use={intended_use!r})")


def _reconcile_filtration_count(filtration: Any, final_task_count: int) -> Any:
    """Align legacy v1 filtration counts to the current v2 committed final_task_count."""
    if not isinstance(filtration, dict):
        return filtration
    updated = {**filtration, "example_count": final_task_count}
    if updated.get("admitted_count") is not None:
        updated["admitted_count"] = final_task_count
    pop = updated.get("population_count")
    if isinstance(pop, int) and pop < final_task_count:
        updated["population_count"] = final_task_count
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
    v2_pins = _v2_source_pins(connection)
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
            final_count = int(v2["final_task_count"])
            patched["task_count"] = final_count
            patched["filtration"] = _reconcile_filtration_count(patched.get("filtration"), final_count)
        v2_pin = v2_pins.get(sid)
        if v2_pin is not None:
            repo, revision = v2_pin
            patched["dataset_id"] = repo
            patched["dataset_revision"] = revision
            patched["current_release"] = {
                "repo": repo,
                "revision": revision,
                "url": f"https://huggingface.co/datasets/{repo}/tree/{revision}",
            }
        lifecycle = patched.get("lifecycle")
        if isinstance(lifecycle, dict):
            lc = {**lifecycle, "status": new_status}
            if new_status in _USABLE_STATUS_VALUES:
                lc["exclusion_claims"] = []
                lc["pending_claims"] = []
                lc["stage"] = None
            patched["lifecycle"] = lc
        patched_sources.append(patched)

    stage_receipts_by_source = _v2_frozen_stage_receipts_by_source(connection, by_id)
    dup_groups = _v2_duplicate_groups(connection)
    for sid, v2 in by_id.items():
        if sid in seen_ids:
            continue
        declaration = _declaration_object(v2.get("declaration"))
        if declaration is not None:
            # A frozen SFT decision has no catalog row, so the load row carries its
            # declaration and the projection serves it at any status: an excluded
            # candidate is a served source with its typed claims.
            row = sft_source_row(declaration, v2_load)
        elif str(v2["status"]) in _USABLE_STATUS_VALUES:
            row = _synthesize_usable_v2_source(sid, v2, v2_load, lc_map.get(sid), stage_receipts_by_source.get(sid))
        else:
            continue
        if sid in dup_groups:
            row["duplicate_group"] = dup_groups[sid]
        patched_sources.append(row)

    for row in patched_sources:
        sid = str(row.get("id") or "")
        if row.get("duplicate_group") is None and sid in dup_groups:
            row["duplicate_group"] = dup_groups[sid]
        sr = stage_receipts_by_source.get(sid) or {}
        if row.get("lexical_contamination") is None and sr.get("decontaminate"):
            dref = _parse_json_obj(sr.get("decontaminate"))
            dstatus = str(dref.get("contamination_status") or row.get("contamination_status") or "NO ISSUES")
            if dstatus != "NOT MEASURED":
                per_bench = dref.get("per_benchmark_counts")
                matched_evals = sorted(k for k, v in per_bench.items() if v) if isinstance(per_bench, dict) else []
                row["contamination_status"] = dstatus
                row["lexical_contamination"] = {
                    "contaminated_tasks": int(dref.get("contaminated_tasks") or 0),
                    "measured_tasks": int(dref.get("input_tasks") or row.get("task_count") or 0),
                    "ngram_length": int(dref.get("ngram_size") or 8),
                    "matched_evals": matched_evals,
                }
        qref = _parse_json_obj(sr.get("qc_review"))
        if qref:
            overlay_qc_fields(row, qref, source_id=sid)
        row["type"] = _canonical_source_type(
            raw_type=row.get("type"),
            intended_use=row.get("intended_use"),
            family=row.get("family"),
        )

    patched_sources.sort(key=lambda row: str(row.get("id") or ""))
    parents = _v2_source_parents(connection)
    for row in patched_sources:
        sid = str(row.get("id") or "")
        if sid in parents:
            row["parent_source_id"] = parents[sid]

    return {
        **payload,
        "sources": patched_sources,
        "counts": v2_status_counts(v2_load),
        "load_id": v2_load["load_id"],
        "atlas_v2_load_id": v2_load["load_id"],
    }
